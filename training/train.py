"""
Standalone Custom YOLO11 Training Script.
Fine-tunes a pretrained YOLO11 model (transfer learning) on the custom 6-class dataset,
records training & validation metrics in SQLite, plots training loss/mAP curves,
and saves the best weights to models/best.pt.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from database import db_session, init_db, utc_now

MODELS_DIR = BASE_DIR / "models"
TRAINING_DIR = BASE_DIR / "training"
RUNS_DIR = BASE_DIR / "outputs" / "training_runs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def plot_training_curves(results_csv: Path, out_png: Path) -> None:
    if not results_csv.exists():
        return
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")

    if "train/box_loss" in df.columns:
        axes[0].plot(df["epoch"], df["train/box_loss"], label="Train Box Loss", color="#3b82f6")
    if "val/box_loss" in df.columns:
        axes[0].plot(df["epoch"], df["val/box_loss"], label="Val Box Loss", color="#f59e0b")
    axes[0].set_title("Training & Validation Loss", color="#f8fafc")
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].legend()

    if "metrics/mAP50(B)" in df.columns:
        axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@50", color="#10b981")
    if "metrics/mAP50-95(B)" in df.columns:
        axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@50-95", color="#8b5cf6")
    axes[1].set_title("Validation mAP Progression", color="#f8fafc")
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom YOLO11 model")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO11 weights")
    parser.add_argument("--data", default=str(TRAINING_DIR / "dataset.yaml"), help="Path to dataset.yaml")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--name", default=None, help="Run name")
    args = parser.parse_args()

    init_db()
    device = "0" if torch.cuda.is_available() else "cpu"
    run_name = args.name or f"yolo11_cli_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"[Train] Starting YOLO11 training: model={args.model}, epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz}, device={device}")

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs
            (run_name, base_model, dataset_yaml, epochs, batch_size, imgsz, device, status, started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
            """,
            (run_name, args.model, args.data, args.epochs, args.batch, args.imgsz, device, utc_now()),
        )
        run_id = int(cur.lastrowid)

    try:
        model = YOLO(args.model)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=device,
            project=str(RUNS_DIR),
            name=run_name,
            exist_ok=True,
            mosaic=1.0,
            fliplr=0.5,
            degrees=10.0,
            hsv_v=0.4,
        )

        save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (RUNS_DIR / run_name)
        best_weights = save_dir / "weights" / "best.pt"
        target_best = MODELS_DIR / "best.pt"
        if best_weights.exists():
            shutil.copy2(best_weights, target_best)
            print(f"[Train] Saved best model to {target_best}")

        csv_path = save_dir / "results.csv"
        plot_training_curves(csv_path, save_dir / "training_curves.png")

        metrics_history = []
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df.columns = [c.strip() for c in df.columns]
            for _, row in df.iterrows():
                metrics_history.append(
                    {
                        "epoch": int(row.get("epoch", 0)),
                        "train_box_loss": float(row.get("train/box_loss", 0.0)),
                        "train_cls_loss": float(row.get("train/cls_loss", 0.0)),
                        "val_box_loss": float(row.get("val/box_loss", 0.0)),
                        "precision": float(row.get("metrics/precision(B)", 0.0)),
                        "recall": float(row.get("metrics/recall(B)", 0.0)),
                        "map50": float(row.get("metrics/mAP50(B)", 0.0)),
                        "map50_95": float(row.get("metrics/mAP50-95(B)", 0.0)),
                    }
                )

        best_map50 = max((m["map50"] for m in metrics_history), default=0.0)
        best_map50_95 = max((m["map50_95"] for m in metrics_history), default=0.0)
        best_prec = max((m["precision"] for m in metrics_history), default=0.0)
        best_rec = max((m["recall"] for m in metrics_history), default=0.0)

        with db_session() as conn:
            conn.execute(
                """
                UPDATE training_runs
                SET status='completed', current_epoch=?, best_map50=?, best_map50_95=?,
                    best_precision=?, best_recall=?, best_model_path=?, results_dir=?,
                    metrics_json=?, completed_at=?
                WHERE id=?
                """,
                (
                    len(metrics_history),
                    round(best_map50, 4),
                    round(best_map50_95, 4),
                    round(best_prec, 4),
                    round(best_rec, 4),
                    str(target_best if target_best.exists() else best_weights),
                    str(save_dir),
                    json.dumps(metrics_history),
                    utc_now(),
                    run_id,
                ),
            )
        print(f"[Train] Completed! Best mAP@50={best_map50:.4f}, mAP@50-95={best_map50_95:.4f}")
    except Exception as exc:
        with db_session() as conn:
            conn.execute(
                "UPDATE training_runs SET status='failed', error_message=?, completed_at=? WHERE id=?",
                (str(exc), utc_now(), run_id),
            )
        raise


if __name__ == "__main__":
    main()
