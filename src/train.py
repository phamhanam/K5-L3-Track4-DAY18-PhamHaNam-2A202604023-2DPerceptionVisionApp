"""Train & compare FreshGuard YOLO models strictly using train and val (never test)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import sys

import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
RUNS_DIR = ROOT / "runs" / "train"


def run_experiment(
    name: str,
    data_yaml: Path,
    base_model: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str | int,
    seed: int,
) -> dict[str, object]:
    print(f"\n=== Training experiment: {name} | data={data_yaml.name} | device={device} ===")
    model = YOLO(base_model)
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        seed=seed,
        project=str(RUNS_DIR.resolve()),
        name=name,
        exist_ok=True,
        verbose=True,
    )
    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    log_csv = save_dir / "results.csv"

    # Evaluate on val split cleanly for model selection
    best_model = YOLO(str(best_pt))
    val_metrics = best_model.val(data=str(data_yaml.resolve()), split="val", workers=0, plots=False)

    df = pd.read_csv(log_csv)
    df.columns = [c.strip() for c in df.columns]
    val_map50 = float(val_metrics.box.map50)
    val_map50_95 = float(val_metrics.box.map)
    val_p = float(val_metrics.box.mp)
    val_r = float(val_metrics.box.mr)

    return {
        "tag": name,
        "data_yaml": data_yaml.name,
        "epochs": epochs,
        "imgsz": imgsz,
        "val_map50": round(val_map50, 4),
        "val_map50_95": round(val_map50_95, 4),
        "val_precision": round(val_p, 4),
        "val_recall": round(val_r, 4),
        "best_pt": str(best_pt),
        "log_csv": str(log_csv),
        "last_epoch": len(df),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    has_cuda = torch.cuda.is_available()
    default_device: str | int = 0 if has_cuda else "cpu"
    default_epochs = 30 if has_cuda else 15
    default_imgsz = 416 if has_cuda else 320
    default_batch = 16 if has_cuda else 8

    parser = argparse.ArgumentParser(description="Train FreshGuard detector with val-based model selection.")
    parser.add_argument("--mode", choices=("compare", "single"), default="compare")
    parser.add_argument("--base-model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--imgsz", type=int, default=default_imgsz)
    parser.add_argument("--batch", type=int, default=default_batch)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    experiments: list[dict[str, object]] = []
    if args.mode == "compare":
        experiments.append(
            run_experiment(
                "baseline_real_only",
                DATASET_DIR / "data_real_only.yaml",
                args.base_model,
                args.epochs,
                args.imgsz,
                args.batch,
                default_device,
                args.seed,
            )
        )
    experiments.append(
        run_experiment(
            "final_real_plus_synth",
            DATASET_DIR / "data.yaml",
            args.base_model,
            args.epochs,
            args.imgsz,
            args.batch,
            default_device,
            args.seed,
        )
    )

    # Select best run strictly by validation mAP50 (tie-break by mAP50-95)
    winner = max(experiments, key=lambda e: (float(e["val_map50"]), float(e["val_map50_95"])))
    final_pt = MODELS_DIR / "final.pt"
    shutil.copy2(Path(str(winner["best_pt"])), final_pt)
    shutil.copy2(Path(str(winner["log_csv"])), DOCS_DIR / "train-log.csv")

    exp_csv = DOCS_DIR / "val-experiments.csv"
    with exp_csv.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "tag", "data_yaml", "epochs", "imgsz", "val_map50", "val_map50_95",
            "val_precision", "val_recall", "selected",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in experiments:
            writer.writerow(
                {
                    **{k: e[k] for k in fields if k != "selected"},
                    "selected": "yes" if e["tag"] == winner["tag"] else "no",
                }
            )

    size_mb = final_pt.stat().st_size / (1024 * 1024)
    print(f"\nSelected best checkpoint on val: {winner['tag']} (val_mAP50={winner['val_map50']})")
    print(f"Saved weights -> {final_pt} ({size_mb:.2f} MB)")
    print(f"Saved logs    -> {DOCS_DIR / 'train-log.csv'} & {exp_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
