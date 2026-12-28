"""
Real YOLO11 Model Evaluation Engine.
Runs Ultralytics validation on actual test/val splits and records mAP50, mAP50-95,
precision, recall, F1, per-class AP, confusion matrix, and PR curve paths.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from ultralytics import YOLO

from database import db_session, utc_now

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TRAINING_DIR = BASE_DIR / "training"
EVAL_DIR = BASE_DIR / "outputs" / "evaluations"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def run_evaluation(
    model_path: Optional[str] = None,
    dataset_yaml: Optional[str] = None,
    split: str = "test",
    imgsz: int = 640,
) -> Dict[str, Any]:
    custom_best = MODELS_DIR / "best.pt"
    resolved_model = Path(model_path) if model_path else (custom_best if custom_best.exists() else Path("yolo11n.pt"))
    resolved_yaml = Path(dataset_yaml) if dataset_yaml else (TRAINING_DIR / "dataset.yaml")

    if not resolved_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found at {resolved_yaml}.")

    device = "0" if torch.cuda.is_available() else "cpu"
    eval_name = f"eval_{split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    model = YOLO(str(resolved_model))
    metrics = model.val(
        data=str(resolved_yaml),
        split=split,
        imgsz=imgsz,
        device=device,
        project=str(EVAL_DIR),
        name=eval_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    save_dir = Path(metrics.save_dir) if hasattr(metrics, "save_dir") else (EVAL_DIR / eval_name)

    box = metrics.box
    map50 = float(getattr(box, "map50", 0.0))
    map50_95 = float(getattr(box, "map", 0.0))
    precision = float(getattr(box, "mp", 0.0))
    recall = float(getattr(box, "mr", 0.0))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    inference_ms = float(metrics.speed.get("inference", 0.0)) if hasattr(metrics, "speed") else 0.0

    per_class: List[Dict[str, Any]] = []
    names = getattr(metrics, "names", {}) or getattr(model, "names", {})
    ap50_list = getattr(box, "ap50", [])
    ap_list = getattr(box, "ap", [])
    p_list = getattr(box, "p", [])
    r_list = getattr(box, "r", [])

    for idx, cls_idx in enumerate(getattr(box, "ap_class_index", [])):
        cls_name = str(names.get(int(cls_idx), f"Class_{cls_idx}"))
        per_class.append(
            {
                "class_id": int(cls_idx),
                "class_name": cls_name,
                "precision": round(float(p_list[idx]), 4) if idx < len(p_list) else 0.0,
                "recall": round(float(r_list[idx]), 4) if idx < len(r_list) else 0.0,
                "map50": round(float(ap50_list[idx]), 4) if idx < len(ap50_list) else 0.0,
                "map50_95": round(float(ap_list[idx]), 4) if idx < len(ap_list) else 0.0,
            }
        )

    cm_path = None
    for candidate in (
        "confusion_matrix_normalized.svg",
        "confusion_matrix_normalized.png",
        "confusion_matrix.svg",
        "confusion_matrix.png",
    ):
        p = save_dir / candidate
        if p.exists():
            cm_path = f"{eval_name}/{candidate}"
            break

    pr_path = None
    for candidate in ("BoxPR_curve.svg", "BoxPR_curve.png", "PR_curve.svg", "PR_curve.png"):
        p = save_dir / candidate
        if p.exists():
            pr_path = f"{eval_name}/{candidate}"
            break

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO evaluation_metrics
            (model_path, dataset_yaml, split, map50, map50_95, precision, recall, f1_score,
             inference_ms, per_class_json, confusion_matrix_path, pr_curve_path, evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(resolved_model),
                str(resolved_yaml),
                split,
                round(map50, 4),
                round(map50_95, 4),
                round(precision, 4),
                round(recall, 4),
                round(f1, 4),
                round(inference_ms, 2),
                json.dumps(per_class),
                cm_path,
                pr_path,
                utc_now(),
            ),
        )
        eval_id = int(cur.lastrowid)

    return get_evaluation_by_id(eval_id)


def get_evaluation_by_id(eval_id: int) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM evaluation_metrics WHERE id = ?", (eval_id,)).fetchone()
    if not row:
        return {}
    item = dict(row)
    item["per_class"] = json.loads(item.get("per_class_json") or "[]")
    return item


def get_all_evaluations() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM evaluation_metrics ORDER BY id DESC").fetchall()
    result = []
    for r in rows:
        item = dict(r)
        try:
            item["per_class"] = json.loads(item.get("per_class_json") or "[]")
        except json.JSONDecodeError:
            item["per_class"] = []
        result.append(item)
    return result
