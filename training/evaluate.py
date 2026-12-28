"""
Standalone Custom YOLO11 Evaluation Script.
Evaluates the trained best.pt model on the test/validation split, prints real metrics
(mAP50, mAP50-95, precision, recall, F1), generates confusion matrix & PR curve,
and stores results in SQLite.
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from database import init_db
from evaluation import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom YOLO11 model")
    parser.add_argument("--model", default=None, help="Path to model .pt file (defaults to models/best.pt)")
    parser.add_argument("--data", default=str(BASE_DIR / "training" / "dataset.yaml"), help="Path to dataset.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    args = parser.parse_args()

    init_db()
    result = run_evaluation(model_path=args.model, dataset_yaml=args.data, split=args.split, imgsz=args.imgsz)
    print("[Evaluate] Real Evaluation Results:")
    print(f"  Model:      {result.get('model_path')}")
    print(f"  Split:      {result.get('split')}")
    print(f"  mAP@50:     {result.get('map50')}")
    print(f"  mAP@50-95:  {result.get('map50_95')}")
    print(f"  Precision:  {result.get('precision')}")
    print(f"  Recall:     {result.get('recall')}")
    print(f"  F1 Score:   {result.get('f1_score')}")
    print(f"  Confusion:  {result.get('confusion_matrix_path')}")
    print(f"  PR Curve:   {result.get('pr_curve_path')}")


if __name__ == "__main__":
    main()
