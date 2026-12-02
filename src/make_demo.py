"""Generate docs/demo.gif without ffmpeg: Problem -> Good cases -> Hard case -> Real test error."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app import read_default_conf, render_annotated_image, run_yolo_on_pil
from src.logic import evaluate_lot

DOCS_DIR = ROOT / "docs"
TEST_DIR = ROOT / "dataset" / "images" / "test"
ERRORS_DIR = DOCS_DIR / "errors"
MODEL_PATH = ROOT / "models" / "final.pt"

W, H = 760, 460


def make_slide(
    title: str,
    subtitle: str,
    image: Image.Image | None,
    badge: str,
    badge_color: tuple[int, int, int],
    footer: str,
) -> Image.Image:
    slide = Image.new("RGB", (W, H), (20, 24, 31))
    draw = ImageDraw.Draw(slide)
    font = ImageFont.load_default()

    # Header bar
    draw.rectangle([0, 0, W, 64], fill=(30, 36, 46))
    draw.text((18, 12), title, fill=(248, 250, 252), font=font)
    draw.text((18, 36), subtitle, fill=(148, 163, 184), font=font)

    # Status pill
    pill_w = min(280, max(120, len(badge) * 7 + 20))
    draw.rectangle([W - pill_w - 16, 14, W - 16, 48], fill=badge_color)
    draw.text((W - pill_w - 6, 24), badge, fill=(255, 255, 255), font=font)

    if image is not None:
        im = image.copy()
        im.thumbnail((W - 40, H - 125))
        ix = (W - im.size[0]) // 2
        iy = 76 + ((H - 125) - im.size[1]) // 2
        slide.paste(im, (ix, iy))
    else:
        draw.rectangle([36, 92, W - 36, H - 64], outline=(71, 85, 105), width=2)
        draw.text((64, 130), "FreshGuard - Day 18 Vision App", fill=(56, 189, 248), font=font)
        draw.text((64, 165), "Task: Detect fresh_fruit vs rotten_fruit", fill=(226, 232, 240), font=font)
        draw.text((64, 195), "Rules: Count, spoilage %, cross-contamination, PASS/SORT/REJECT", fill=(226, 232, 240), font=font)
        draw.text((64, 225), "Video: N/M anti-flicker hysteresis + sliding median count", fill=(226, 232, 240), font=font)

    # Footer bar
    draw.rectangle([0, H - 38, W, H], fill=(15, 18, 24))
    draw.text((18, H - 26), footer[:105], fill=(203, 213, 225), font=font)
    return slide


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not MODEL_PATH.exists():
        print(f"ERROR: missing {MODEL_PATH}")
        return 1

    model = YOLO(str(MODEL_PATH))
    conf = read_default_conf()
    test_imgs = sorted(TEST_DIR.glob("*.jpg"))
    if not test_imgs:
        print("ERROR: no test images found")
        return 1

    pass_example = None
    reject_or_sort_example = None
    crowded_example = None

    for p in test_imgs:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        dets = run_yolo_on_pil(model, img, min_conf=conf)
        dec = evaluate_lot(dets, conf_threshold=conf)
        vis = render_annotated_image(img, dets, conf, dec.cross_contamination_pairs)
        if dec.status == "PASS" and dec.fresh_count >= 1 and pass_example is None:
            pass_example = (p.name, vis, dec)
        elif dec.status in ("REJECT_LOT", "SORT_REQUIRED") and reject_or_sort_example is None:
            reject_or_sort_example = (p.name, vis, dec)
        if dec.total_count >= 2 and crowded_example is None:
            crowded_example = (p.name, vis, dec)
        if pass_example and reject_or_sort_example and crowded_example:
            break

    frames: list[Image.Image] = []
    durations: list[int] = []

    # 1. Problem slide
    frames.append(
        make_slide(
            "1. VAN DE: Kiem soat hu hong nong san",
            "Phat hien qua tuoi/hong, dem so luong & canh bao lay moc cheo",
            None,
            f"conf={conf:.2f}",
            (37, 99, 235),
            "Pipeline: Wikimedia CC0/CC-BY + train synthetic trays -> YOLO -> Streamlit App",
        )
    )
    durations.append(2500)

    # 2. Good PASS case
    if pass_example:
        name, vis, dec = pass_example
        frames.append(
            make_slide(
                f"2. CA DUNG (PASS): {name[:32]}",
                f"Fresh={dec.fresh_count} | Rotten={dec.rotten_count} | Spoilage={dec.spoilage_rate*100:.1f}%",
                vis,
                "PASS",
                (22, 163, 74),
                "Action: Dat chuan dong goi (0% hu hong).",
            )
        )
        durations.append(3000)

    # 3. Good REJECT/SORT case
    if reject_or_sort_example:
        name, vis, dec = reject_or_sort_example
        bcol = (220, 38, 38) if dec.status == "REJECT_LOT" else (217, 119, 6)
        frames.append(
            make_slide(
                f"3. CA CANH BAO ({dec.status}): {name[:28]}",
                f"Fresh={dec.fresh_count} | Rotten={dec.rotten_count} | Pairs={len(dec.cross_contamination_pairs)}",
                vis,
                dec.status,
                bcol,
                dec.action[:95],
            )
        )
        durations.append(3500)

    # 4. Hard multi-object case
    if crowded_example:
        name, vis, dec = crowded_example
        frames.append(
            make_slide(
                f"4. CA KHO (NHIEU VAT THE): {name[:26]}",
                f"Total={dec.total_count} | Fresh={dec.fresh_count} | Rotten={dec.rotten_count}",
                vis,
                dec.status,
                (14, 116, 144),
                "Xu ly nhieu qua sat nhau trong cung mot khung hinh.",
            )
        )
        durations.append(3000)

    # 5. Real error case from test
    err_summary = ERRORS_DIR / "summary.json"
    if err_summary.exists():
        errs = json.loads(err_summary.read_text(encoding="utf-8"))
        for err in errs[:2]:
            ep = ROOT / err["file"]
            if ep.exists():
                eimg = Image.open(ep).convert("RGB")
                frames.append(
                    make_slide(
                        f"5. CA SAI TREN TEST: {err['stem'][:30]}",
                        f"FP={err['fp_reasons']} | FN={err['fn_classes']}",
                        eimg,
                        "TEST ERROR",
                        (185, 28, 28),
                        "So sanh Ground Truth (trai) vs Model Prediction (phai) de phan tich loi.",
                    )
                )
                durations.append(3500)

    out_gif = DOCS_DIR / "demo.gif"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(f"Saved demo GIF -> {out_gif} ({len(frames)} slides, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
