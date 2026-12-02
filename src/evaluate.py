"""Select confidence threshold on val, compare zero-shot baseline fairly, evaluate once on test,
and export real test error visualizations into docs/errors/.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logic import CLASS_NAMES, compute_iou

DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
ERRORS_DIR = DOCS_DIR / "errors"
WEIGHTS_DIR = ROOT / "weights"


def load_gt_boxes(label_path: Path, w: int, h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    if not label_path.exists():
        return []
    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = [float(x) for x in parts[1:]]
        x1 = (cx - bw * 0.5) * w
        y1 = (cy - bh * 0.5) * h
        x2 = (cx + bw * 0.5) * w
        y2 = (cy + bh * 0.5) * h
        boxes.append((cls_id, (x1, y1, x2, y2)))
    return boxes


def predict_split(
    model,
    split: str,
    min_conf: float = 0.05,
    class_remap: dict[int, int] | None = None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run prediction once per image at low conf so thresholds can be swept cleanly."""
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpg"))
    cache: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()

    for img_path in img_paths:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        res = model.predict(str(img_path), conf=min_conf, iou=0.5, verbose=False)[0]
        preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls.item())
                if class_remap is not None:
                    if cls_id not in class_remap:
                        continue
                    cls_id = class_remap[cls_id]
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                preds.append((cls_id, conf, (x1, y1, x2, y2)))
        cache[img_path.stem] = {
            "path": img_path,
            "size": (w, h),
            "gt": gt,
            "preds": preds,
        }
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(img_paths))
    return cache, elapsed_ms


def match_predictions(
    cache: dict[str, dict[str, Any]],
    conf_thresh: float,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Greedy IoU matching at conf_thresh -> overall & per-class metrics + per-image errors."""
    tp = fp = fn = 0
    cls_stats = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
    error_cases: list[dict[str, Any]] = []

    for stem, entry in cache.items():
        gt = entry["gt"]
        preds = sorted(
            [p for p in entry["preds"] if p[1] >= conf_thresh],
            key=lambda x: x[1],
            reverse=True,
        )
        matched_gt: set[int] = set()
        img_fp: list[tuple[int, float, tuple[float, float, float, float], str]] = []
        img_tp = 0

        for p_cls, p_conf, p_box in preds:
            best_iou = 0.0
            best_gi = -1
            for gi, (g_cls, g_box) in enumerate(gt):
                if gi in matched_gt or g_cls != p_cls:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            if best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
                img_tp += 1
                cls_stats[p_cls]["tp"] += 1
            else:
                # Check whether this FP is a class confusion on a real GT object
                reason = "false_positive"
                for gi, (g_cls, g_box) in enumerate(gt):
                    if gi not in matched_gt and compute_iou(p_box, g_box) >= iou_thresh and g_cls != p_cls:
                        reason = f"misclassified_as_{CLASS_NAMES[p_cls]}"
                        break
                fp += 1
                cls_stats[p_cls]["fp"] += 1
                img_fp.append((p_cls, p_conf, p_box, reason))

        img_fn = [gt[gi] for gi in range(len(gt)) if gi not in matched_gt]
        for g_cls, _ in img_fn:
            fn += 1
            cls_stats[g_cls]["fn"] += 1

        if img_fp or img_fn:
            error_cases.append(
                {
                    "stem": stem,
                    "path": entry["path"],
                    "gt": gt,
                    "preds": preds,
                    "fp_list": img_fp,
                    "fn_list": img_fn,
                    "severity": len(img_fp) + len(img_fn),
                }
            )

    def calc_prf(c_tp: int, c_fp: int, c_fn: int) -> tuple[float, float, float]:
        p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return p, r, f1

    p_all, r_all, f1_all = calc_prf(tp, fp, fn)
    per_class = {}
    for cid, cname in enumerate(CLASS_NAMES):
        cp, cr, cf1 = calc_prf(cls_stats[cid]["tp"], cls_stats[cid]["fp"], cls_stats[cid]["fn"])
        per_class[cname] = {
            **cls_stats[cid],
            "precision": cp,
            "recall": cr,
            "f1": cf1,
        }

    # Weighted score slightly emphasizing recall for rotten fruit safety (beta = 1.2 on rotten recall)
    rotten_r = per_class["rotten_fruit"]["recall"]
    selection_score = 0.65 * f1_all + 0.35 * rotten_r

    return {
        "conf": conf_thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": p_all,
        "recall": r_all,
        "f1": f1_all,
        "selection_score": selection_score,
        "per_class": per_class,
        "error_cases": sorted(error_cases, key=lambda e: e["severity"], reverse=True),
    }


def save_error_visualizations(error_cases: list[dict[str, Any]], max_save: int = 8) -> list[dict[str, Any]]:
    if ERRORS_DIR.exists():
        shutil.rmtree(ERRORS_DIR)
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    saved_meta: list[dict[str, Any]] = []

    for idx, case in enumerate(error_cases[:max_save], start=1):
        img = Image.open(case["path"]).convert("RGB")
        w, h = img.size
        gt_img = img.copy()
        pr_img = img.copy()
        d_gt = ImageDraw.Draw(gt_img)
        d_pr = ImageDraw.Draw(pr_img)

        for g_cls, (x1, y1, x2, y2) in case["gt"]:
            col = (34, 197, 94) if g_cls == 0 else (239, 68, 68)
            d_gt.rectangle([x1, y1, x2, y2], outline=col, width=3)
            d_gt.text((x1 + 3, max(2, y1 - 12)), f"GT:{CLASS_NAMES[g_cls]}", fill=col, font=font)

        for p_cls, p_conf, (x1, y1, x2, y2) in case["preds"]:
            col = (34, 197, 94) if p_cls == 0 else (239, 68, 68)
            d_pr.rectangle([x1, y1, x2, y2], outline=col, width=3)
            d_pr.text((x1 + 3, max(2, y1 - 12)), f"{CLASS_NAMES[p_cls]} {p_conf:.2f}", fill=col, font=font)

        canvas = Image.new("RGB", (w * 2 + 12, h + 32), (24, 24, 27))
        canvas.paste(gt_img, (0, 32))
        canvas.paste(pr_img, (w + 12, 32))
        d_c = ImageDraw.Draw(canvas)
        reasons = ", ".join(sorted({f[3] for f in case["fp_list"]} | ({"missed_gt"} if case["fn_list"] else set())))
        d_c.text((8, 8), f"GROUND TRUTH | {case['stem'][:36]}", fill=(228, 228, 231), font=font)
        d_c.text((w + 20, 8), f"MODEL PRED | Err: {reasons}", fill=(250, 204, 21), font=font)

        out_name = f"error_{idx:02d}_{case['stem'][:28]}.jpg"
        out_path = ERRORS_DIR / out_name
        canvas.save(out_path, quality=90)
        saved_meta.append(
            {
                "file": f"docs/errors/{out_name}",
                "stem": case["stem"],
                "gt_count": len(case["gt"]),
                "pred_count": len(case["preds"]),
                "fp_reasons": [f[3] for f in case["fp_list"]],
                "fn_classes": [CLASS_NAMES[g[0]] for g in case["fn_list"]],
            }
        )

    (ERRORS_DIR / "summary.json").write_text(json.dumps(saved_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return saved_meta


def load_zeroshot_baseline():
    """Load YOLO-World zero-shot model as baseline comparison."""
    world_path = WEIGHTS_DIR / "yolov8s-worldv2.pt"
    try:
        from ultralytics import YOLOWorld

        zs = YOLOWorld(str(world_path) if world_path.exists() else "yolov8s-worldv2.pt")
        zs.set_classes(["fresh healthy apple orange banana tomato fruit", "rotten moldy spoiled fruit"])
        return zs, {0: 0, 1: 1}, "YOLO-World zero-shot"
    except Exception as exc:
        print(f"INFO: Zero-shot baseline unavailable ({exc}).")
        return None, None, "unavailable"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Tune threshold on val, then run 1 final test evaluation.")
    parser.add_argument("--weights", default=str(MODELS_DIR / "final.pt"))
    parser.add_argument("--data", default=str(DATASET_DIR / "data.yaml"))
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)

    print("[1/4] Sweeping confidence thresholds on val...")
    val_cache, val_ms = predict_split(model, "val", min_conf=0.10)
    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    sweep_rows = [match_predictions(val_cache, t) for t in thresholds]
    best_val = max(sweep_rows, key=lambda r: (r["selection_score"], r["f1"]))
    chosen_conf = float(best_val["conf"])
    (MODELS_DIR / "conf.txt").write_text(f"{chosen_conf:.2f}\n", encoding="utf-8")

    with (DOCS_DIR / "val-threshold-sweep.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["conf", "tp", "fp", "fn", "precision", "recall", "f1", "rotten_recall", "selection_score"]
        w_csv = csv.DictWriter(f, fieldnames=fields)
        w_csv.writeheader()
        for row in sweep_rows:
            w_csv.writerow(
                {
                    "conf": row["conf"],
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                    "precision": round(row["precision"], 4),
                    "recall": round(row["recall"], 4),
                    "f1": round(row["f1"], 4),
                    "rotten_recall": round(row["per_class"]["rotten_fruit"]["recall"], 4),
                    "selection_score": round(row["selection_score"], 4),
                }
            )
    print(f"Chosen val threshold -> conf={chosen_conf:.2f} (val F1={best_val['f1']:.3f}, val_ms={val_ms:.1f}ms)")

    print("[2/4] Freezing zero-shot baseline threshold on val...")
    zs_model, zs_remap, zs_name = load_zeroshot_baseline()
    zs_best_val = None
    if zs_model is not None:
        zs_val_cache, _ = predict_split(zs_model, "val", min_conf=0.05, class_remap=zs_remap)
        zs_sweep = [match_predictions(zs_val_cache, t) for t in (0.08, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40)]
        zs_best_val = max(zs_sweep, key=lambda r: (r["selection_score"], r["f1"]))

    print("[3/4] Running single held-out evaluation on test...")
    test_map = model.val(data=str(Path(args.data).resolve()), split="test", workers=0, plots=False)
    test_cache, test_ms = predict_split(model, "test", min_conf=0.10)
    test_op = match_predictions(test_cache, chosen_conf)

    zs_test_op = None
    zs_test_ms = 0.0
    if zs_model is not None and zs_best_val is not None:
        zs_test_cache, zs_test_ms = predict_split(zs_model, "test", min_conf=0.05, class_remap=zs_remap)
        zs_test_op = match_predictions(zs_test_cache, float(zs_best_val["conf"]))

    print("[4/4] Saving error visualizations and test-metrics.txt...")
    saved_errors = save_error_visualizations(test_op["error_cases"], max_save=8)

    lines = [
        "=== FreshGuard Held-Out Test Evaluation ===",
        f"Weights: {Path(args.weights).resolve().relative_to(ROOT)}",
        f"Test images: {len(test_cache)}",
        f"Frozen val confidence threshold: {chosen_conf:.2f}",
        f"Avg inference latency: {test_ms:.1f} ms/image (device={'cuda' if torch.cuda.is_available() else 'cpu'})",
        "",
        f"Kết quả test: mAP50 = {float(test_map.box.map50):.3f}, mAP50-95 = {float(test_map.box.map):.3f}, "
        f"Precision = {test_op['precision']:.3f}, Recall = {test_op['recall']:.3f}, F1 = {test_op['f1']:.3f}",
        "",
        f"Operating point counts @ conf={chosen_conf:.2f}: TP={test_op['tp']}, FP={test_op['fp']}, FN={test_op['fn']}",
    ]
    for cname in CLASS_NAMES:
        cs = test_op["per_class"][cname]
        lines.append(
            f"  - {cname:12s}: TP={cs['tp']} FP={cs['fp']} FN={cs['fn']} | "
            f"P={cs['precision']:.3f} R={cs['recall']:.3f} F1={cs['f1']:.3f}"
        )

    if zs_test_op is not None and zs_best_val is not None:
        lines.extend(
            [
                "",
                f"=== Zero-Shot Baseline Comparison ({zs_name}) ===",
                f"Baseline frozen val conf={zs_best_val['conf']:.2f} | test latency={zs_test_ms:.1f} ms/image",
                f"Zero-shot test @ conf={zs_best_val['conf']:.2f}: "
                f"Precision = {zs_test_op['precision']:.3f}, Recall = {zs_test_op['recall']:.3f}, F1 = {zs_test_op['f1']:.3f}",
            ]
        )

    lines.extend(["", f"Test images with errors: {len(test_op['error_cases'])} (saved top {len(saved_errors)} to docs/errors/)"])
    for err in saved_errors:
        lines.append(f"  - {err['file']} | fp={err['fp_reasons']} | fn={err['fn_classes']}")

    report_txt = "\n".join(lines) + "\n"
    (DOCS_DIR / "test-metrics.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
