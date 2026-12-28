"""
Custom YOLO11 Model Training Manager for Backend API.
Launches real YOLO11 training jobs, monitors results.csv for live epoch metrics,
saves best.pt to models/best.pt, and persists training runs in SQLite.
"""

import csv
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from ultralytics import YOLO

from database import db_session, utc_now

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TRAINING_DIR = BASE_DIR / "training"
RUNS_DIR = BASE_DIR / "outputs" / "training_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _parse_results_csv(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            cleaned = {k.strip(): v.strip() for k, v in r.items() if k}
            epoch = int(float(cleaned.get("epoch", len(rows) + 1)))
            rows.append(
                {
                    "epoch": epoch,
                    "train_box_loss": float(cleaned.get("train/box_loss", 0.0)),
                    "train_cls_loss": float(cleaned.get("train/cls_loss", 0.0)),
                    "train_dfl_loss": float(cleaned.get("train/dfl_loss", 0.0)),
                    "val_box_loss": float(cleaned.get("val/box_loss", 0.0)),
                    "val_cls_loss": float(cleaned.get("val/cls_loss", 0.0)),
                    "precision": float(cleaned.get("metrics/precision(B)", 0.0)),
                    "recall": float(cleaned.get("metrics/recall(B)", 0.0)),
                    "map50": float(cleaned.get("metrics/mAP50(B)", 0.0)),
                    "map50_95": float(cleaned.get("metrics/mAP50-95(B)", 0.0)),
                }
            )
    return rows


def start_training_job(
    base_model: str = "yolo11n.pt",
    dataset_yaml: Optional[str] = None,
    epochs: int = 10,
    batch_size: int = 8,
    imgsz: int = 640,
    run_name: Optional[str] = None,
) -> int:
    yaml_path = Path(dataset_yaml) if dataset_yaml else (TRAINING_DIR / "dataset.yaml")
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found at {yaml_path}. Prepare the dataset first.")

    device = "0" if torch.cuda.is_available() else "cpu"
    name = run_name or f"yolo11_custom_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs
            (run_name, base_model, dataset_yaml, epochs, batch_size, imgsz, device, status, started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
            """,
            (name, base_model, str(yaml_path), epochs, batch_size, imgsz, device, utc_now()),
        )
        run_id = int(cur.lastrowid)

    t = threading.Thread(
        target=_execute_training,
        args=(run_id, name, base_model, yaml_path, epochs, batch_size, imgsz, device),
        daemon=True,
    )
    t.start()
    return run_id


def _execute_training(
    run_id: int,
    run_name: str,
    base_model: str,
    yaml_path: Path,
    epochs: int,
    batch_size: int,
    imgsz: int,
    device: str,
) -> None:
    import json

    try:
        model = YOLO(base_model)
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=str(RUNS_DIR),
            name=run_name,
            exist_ok=True,
            mosaic=1.0,
            fliplr=0.5,
            degrees=10.0,
            hsv_v=0.4,
            verbose=True,
        )

        save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (RUNS_DIR / run_name)
        best_weights = save_dir / "weights" / "best.pt"
        target_best = MODELS_DIR / "best.pt"
        if best_weights.exists():
            shutil.copy2(best_weights, target_best)

        metrics_history = _parse_results_csv(save_dir / "results.csv")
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
                    str(target_best) if target_best.exists() else str(best_weights),
                    str(save_dir),
                    json.dumps(metrics_history),
                    utc_now(),
                    run_id,
                ),
            )
    except Exception as exc:
        with db_session() as conn:
            conn.execute(
                "UPDATE training_runs SET status='failed', error_message=?, completed_at=? WHERE id=?",
                (str(exc), utc_now(), run_id),
            )


def get_training_runs() -> List[Dict[str, Any]]:
    import json

    with db_session() as conn:
        rows = conn.execute("SELECT * FROM training_runs ORDER BY id DESC").fetchall()
    result = []
    for r in rows:
        item = dict(r)
        try:
            item["metrics"] = json.loads(item.get("metrics_json") or "[]")
        except json.JSONDecodeError:
            item["metrics"] = []
        # If still running, live-poll results.csv if directory exists
        if item["status"] == "running":
            live_csv = RUNS_DIR / item["run_name"] / "results.csv"
            if live_csv.exists():
                live_metrics = _parse_results_csv(live_csv)
                if live_metrics:
                    item["metrics"] = live_metrics
                    item["current_epoch"] = len(live_metrics)
        result.append(item)
    return result
