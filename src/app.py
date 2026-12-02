"""FreshGuard Streamlit Web App: Fruit Health Inspection, Lot Decision & Anti-Flicker Video."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logic import (
    CLASS_NAMES,
    Detection,
    HysteresisAlert,
    SlidingCountSmoother,
    evaluate_lot,
)

MODEL_PATH = ROOT / "models" / "final.pt"
CONF_PATH = ROOT / "models" / "conf.txt"
DOCS_DIR = ROOT / "docs"
TEST_IMG_DIR = ROOT / "dataset" / "images" / "test"

STATUS_BADGE = {
    "EMPTY": ("KHÔNG CÓ MẪU", "info"),
    "PASS": ("ĐẠT CHUẨN (PASS)", "success"),
    "SORT_REQUIRED": ("CẦN PHÂN LOẠI (SORT)", "warning"),
    "REJECT_LOT": ("TỪ CHỐI LÔ (REJECT)", "error"),
}


@st.cache_resource
def load_detector(path_str: str) -> YOLO:
    return YOLO(path_str)


def read_default_conf() -> float:
    if CONF_PATH.exists():
        try:
            return float(CONF_PATH.read_text(encoding="utf-8").strip().splitlines()[0])
        except Exception:
            pass
    return 0.35


def run_yolo_on_pil(model: YOLO, image: Image.Image, min_conf: float = 0.15) -> list[Detection]:
    res = model.predict(image, conf=min_conf, iou=0.5, verbose=False)[0]
    dets: list[Detection] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            cls_id = int(box.cls.item())
            label = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"cls_{cls_id}"
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            dets.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))
    return dets


def render_annotated_image(
    image: Image.Image,
    detections: list[Detection],
    conf_threshold: float,
    contamination_pairs: tuple[tuple[int, int], ...],
) -> Image.Image:
    vis = image.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    font = ImageFont.load_default()
    accepted = [d for d in detections if d.label in CLASS_NAMES and d.confidence >= conf_threshold]

    for det in accepted:
        x1, y1, x2, y2 = det.bbox
        color = (34, 197, 94) if det.label == "fresh_fruit" else (239, 68, 68)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = f"{det.label} {det.confidence:.2f}"
        draw.rectangle([x1, max(0, y1 - 16), x1 + len(tag) * 7 + 8, max(16, y1)], fill=color)
        draw.text((x1 + 4, max(2, y1 - 14)), tag, fill=(255, 255, 255), font=font)

    # Highlight cross-contamination risk links between adjacent rotten & fresh fruit
    for ri, fi in contamination_pairs:
        if ri < len(accepted) and fi < len(accepted):
            rb, fb = accepted[ri].bbox, accepted[fi].bbox
            rc = ((rb[0] + rb[2]) * 0.5, (rb[1] + rb[3]) * 0.5)
            fc = ((fb[0] + fb[2]) * 0.5, (fb[1] + fb[3]) * 0.5)
            draw.line([rc, fc], fill=(250, 204, 21), width=3)
    return vis


def main() -> None:
    st.set_page_config(page_title="FreshGuard · Giám sát Chất lượng Trái cây", layout="wide")
    st.title("FreshGuard — Kiểm tra & Cảnh báo Hư hỏng Nông sản")
    st.caption("App thị giác phát hiện quả tươi/hỏng, đếm số lượng, cảnh báo lây mốc chéo & ổn định cảnh báo video.")

    if not MODEL_PATH.exists():
        st.error(f"Chưa tìm thấy trọng số tại `{MODEL_PATH}`. Hãy chạy `src/train.py` trước.")
        return

    model = load_detector(str(MODEL_PATH))
    default_conf = read_default_conf()

    with st.sidebar:
        st.header("Cấu hình vận hành")
        conf_thresh = st.slider("Ngưỡng tin cậy (conf)", 0.10, 0.85, float(default_conf), 0.01)
        st.caption(f"Ngưỡng đề xuất từ val (`models/conf.txt`): **{default_conf:.2f}**")
        reject_pct = st.slider("Tỷ lệ hỏng từ chối lô (%)", 5, 60, 20, 5)
        min_reject_cnt = st.number_input("Số quả hỏng tối thiểu để từ chối lô", 1, 10, 2, 1)
        proximity_ratio = st.slider("Độ nhạy cảnh báo lây mốc chéo", 0.40, 1.50, 0.85, 0.05)
        st.divider()
        st.subheader("Chống nhấp nháy Video")
        on_frames = st.slider("Bật cảnh báo sau N frame", 1, 8, 3)
        off_frames = st.slider("Tắt cảnh báo sau M frame", 1, 10, 5)
        smooth_win = st.slider("Cửa sổ trung vị đếm (frame)", 1, 15, 7)

    tab_img, tab_vid, tab_report = st.tabs(["Kiểm tra Ảnh", "Video & Chống nhấp nháy", "Log & Phân tích Lỗi"])

    with tab_img:
        col_in, col_out = st.columns([1, 1])
        with col_in:
            uploaded = st.file_uploader("Tải lên ảnh khay / rổ trái cây", type=["jpg", "jpeg", "png"])
            sample_files = sorted(TEST_IMG_DIR.glob("*.jpg")) if TEST_IMG_DIR.exists() else []
            sample_names = ["(Không chọn — dùng ảnh tải lên)"] + [p.name for p in sample_files[:30]]
            chosen_sample = st.selectbox("Hoặc chọn nhanh ảnh mẫu từ tập test:", sample_names)

            pil_img: Image.Image | None = None
            source_name = ""
            if uploaded is not None:
                pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
                source_name = uploaded.name
            elif chosen_sample != sample_names[0]:
                sample_path = TEST_IMG_DIR / chosen_sample
                pil_img = ImageOps.exif_transpose(Image.open(sample_path)).convert("RGB")
                source_name = chosen_sample

            if pil_img is not None:
                st.image(pil_img, caption=f"Ảnh gốc: {source_name}")

        with col_out:
            if pil_img is None:
                st.info("Hãy tải lên một ảnh hoặc chọn ảnh mẫu bên trái để chạy phân tích.")
            else:
                dets = run_yolo_on_pil(model, pil_img, min_conf=max(0.05, conf_thresh - 0.12))
                decision = evaluate_lot(
                    dets,
                    conf_threshold=conf_thresh,
                    reject_rate=reject_pct / 100.0,
                    min_reject_count=int(min_reject_cnt),
                    proximity_ratio=proximity_ratio,
                )
                vis_img = render_annotated_image(
                    pil_img, dets, conf_thresh, decision.cross_contamination_pairs
                )
                st.image(vis_img, caption="Kết quả phát hiện & liên kết lây nhiễm chéo (vàng)")

                badge_text, badge_kind = STATUS_BADGE[decision.status]
                getattr(st, badge_kind)(f"**{badge_text}** — {decision.message}\n\nKhuyến nghị: {decision.action}")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Quả tươi", decision.fresh_count)
                m2.metric("Quả hỏng", decision.rotten_count)
                m3.metric("Tỷ lệ hỏng", f"{decision.spoilage_rate * 100:.1f}%")
                m4.metric("Cận ngưỡng", decision.uncertain_count)

                payload = {
                    "image": source_name,
                    "conf_threshold": conf_thresh,
                    "status": decision.status,
                    "fresh_count": decision.fresh_count,
                    "rotten_count": decision.rotten_count,
                    "spoilage_rate": round(decision.spoilage_rate, 4),
                    "cross_contamination_pairs": len(decision.cross_contamination_pairs),
                }
                st.download_button(
                    "Tải kết quả JSON",
                    data=json.dumps(payload, indent=2, ensure_ascii=False),
                    file_name=f"{Path(source_name).stem}_inspection.json",
                    mime="application/json",
                )

    with tab_vid:
        st.write(
            "Xử lý từng frame video và áp dụng bộ lọc trễ **N/M frame** (`HysteresisAlert`) + "
            "**trung vị trượt** (`SlidingCountSmoother`) để tránh cảnh báo chớp tắt."
        )
        vid_file = st.file_uploader("Tải lên video (.mp4 / .mov / .avi)", type=["mp4", "mov", "avi"])
        use_sim = st.button("Chạy mô phỏng luồng băng chuyền từ ảnh test")

        frames: list[Image.Image] = []
        if vid_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid_file.name).suffix) as tmp:
                tmp.write(vid_file.read())
                tmp_path = tmp.name
            cap = cv2.VideoCapture(tmp_path)
            step = max(1, int(cap.get(cv2.CAP_PROP_FPS) or 15) // 4)
            idx = 0
            while len(frames) < 40:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                idx += 1
            cap.release()
            Path(tmp_path).unlink(missing_ok=True)
        elif use_sim and TEST_IMG_DIR.exists():
            sample_pool = sorted(TEST_IMG_DIR.glob("*.jpg"))[:15]
            frames = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in sample_pool]

        if frames:
            hyst = HysteresisAlert(on_frames=on_frames, off_frames=off_frames)
            smoother = SlidingCountSmoother(window_size=smooth_win)
            rows = []
            preview_imgs = []
            for fi, frm in enumerate(frames):
                dets = run_yolo_on_pil(model, frm, min_conf=conf_thresh)
                dec = evaluate_lot(
                    dets,
                    conf_threshold=conf_thresh,
                    reject_rate=reject_pct / 100.0,
                    min_reject_count=int(min_reject_cnt),
                    proximity_ratio=proximity_ratio,
                )
                raw_alert = dec.status in ("SORT_REQUIRED", "REJECT_LOT")
                stable_alert = hyst.update(raw_alert)
                s_fresh, s_rotten = smoother.update(dec.fresh_count, dec.rotten_count)
                rows.append(
                    {
                        "frame": fi + 1,
                        "raw_rotten": dec.rotten_count,
                        "smooth_rotten": s_rotten,
                        "smooth_fresh": s_fresh,
                        "raw_alert": int(raw_alert),
                        "stable_alert": int(stable_alert),
                    }
                )
                if fi in (0, len(frames) // 2, len(frames) - 1):
                    preview_imgs.append(
                        (fi + 1, stable_alert, render_annotated_image(frm, dets, conf_thresh, dec.cross_contamination_pairs))
                    )

            df_vid = pd.DataFrame(rows)
            st.line_chart(df_vid.set_index("frame")[["raw_alert", "stable_alert", "raw_rotten", "smooth_rotten"]])
            st.dataframe(df_vid, hide_index=True)
            cols = st.columns(len(preview_imgs))
            for col, (fno, st_al, pim) in zip(cols, preview_imgs):
                col.image(pim, caption=f"Frame {fno} | Stable Alert: {'ON' if st_al else 'OFF'}")

    with tab_report:
        tm_path = DOCS_DIR / "test-metrics.txt"
        if tm_path.exists():
            st.subheader("Kết quả đo Test trung thực")
            st.code(tm_path.read_text(encoding="utf-8"), language="text")
        exp_path = DOCS_DIR / "val-experiments.csv"
        if exp_path.exists():
            st.subheader("Bảng so sánh thử nghiệm trên Val")
            st.dataframe(pd.read_csv(exp_path), hide_index=True)
        err_imgs = sorted((DOCS_DIR / "errors").glob("*.jpg")) if (DOCS_DIR / "errors").exists() else []
        if err_imgs:
            st.subheader("Ảnh lỗi thật trên tập Test (GT trái · Pred phải)")
            for ep in err_imgs[:4]:
                st.image(str(ep), caption=ep.name)


if __name__ == "__main__":
    main()
