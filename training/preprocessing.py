"""
Data Preprocessing & Sample Visualization.
- Image resizing & normalization utilities.
- Generates class distribution chart and annotated bounding-box sample grids
  before training, saved to outputs/dataset_samples/.
"""

import json
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUTS_DIR = BASE_DIR / "outputs"
SAMPLES_DIR = OUTPUTS_DIR / "dataset_samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["Person", "Car", "Motorcycle", "Bus", "Truck", "Bicycle"]
CLASS_COLORS = [
    (16, 185, 129),
    (59, 130, 246),
    (236, 72, 153),
    (245, 158, 11),
    (139, 92, 246),
    (6, 182, 212),
]


def resize_and_normalize(image: np.ndarray, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """Letterbox/resize image to target_size and normalize pixel values to [0.0, 1.0]."""
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def visualize_samples(split: str = "train", max_samples: int = 8) -> None:
    img_dir = DATASETS_DIR / "images" / split
    lbl_dir = DATASETS_DIR / "labels" / split
    if not img_dir.exists():
        print(f"[Preprocessing] Split directory {img_dir} not found.")
        return

    images = sorted(img_dir.glob("*.jpg"))[:max_samples]
    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)
                    color = CLASS_COLORS[cid % len(CLASS_COLORS)][::-1]  # RGB -> BGR
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img,
                        TARGET_CLASSES[cid],
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

        out_path = SAMPLES_DIR / f"sample_{split}_{idx + 1}.jpg"
        cv2.imwrite(str(out_path), img)

    # Also plot class distribution chart
    stats_path = OUTPUTS_DIR / "dataset_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        dist = stats.get("class_distribution", {})
        if dist:
            fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0f172a")
            ax.set_facecolor("#1e293b")
            classes = list(dist.keys())
            values = list(dist.values())
            bars = ax.bar(classes, values, color=["#10b981", "#3b82f6", "#ec4899", "#f59e0b", "#8b5cf6", "#06b6d4"])
            ax.set_title("Custom Dataset Class Distribution", color="#f8fafc", fontsize=13, pad=12)
            ax.set_ylabel("Annotation Count", color="#cbd5e1")
            ax.tick_params(colors="#cbd5e1")
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1, str(val), ha="center", color="#f8fafc", fontsize=10)
            plt.tight_layout()
            plt.savefig(SAMPLES_DIR / "class_distribution.png", dpi=150)
            plt.close(fig)

    print(f"[Preprocessing] Saved {len(images)} sample visualizations and class distribution chart to {SAMPLES_DIR}")


if __name__ == "__main__":
    visualize_samples("train", max_samples=8)
