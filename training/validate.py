"""
Dataset Validation, Deduplication, Consistency Checking & 70/20/10 Splitting.
- Removes duplicate images using SHA-256 content hashing.
- Removes corrupt/unreadable images.
- Validates YOLO bounding box coordinates (0 <= x,y,w,h <= 1, valid class ID 0..5).
- Splits dataset into 70% train, 20% val, 10% test.
- Generates dataset.yaml and records actual dataset statistics to outputs/dataset_stats.json.
"""

import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
TRAINING_DIR = BASE_DIR / "training"
OUTPUTS_DIR = BASE_DIR / "outputs"
TARGET_CLASSES = ["Person", "Car", "Motorcycle", "Bus", "Truck", "Bicycle"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_yolo_label(label_path: Path, num_classes: int = 6) -> Tuple[bool, List[str]]:
    if not label_path.exists():
        return False, []
    valid_lines = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
                xc, yc, w, h = [float(x) for x in parts[1:5]]
            except ValueError:
                continue
            if not (0 <= cid < num_classes):
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                continue
            valid_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return len(valid_lines) > 0, valid_lines


def prepare_and_split_dataset(
    staged_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict:
    img_dir = staged_dir / "images"
    lbl_dir = staged_dir / "labels"

    seen_hashes = set()
    duplicates_removed = 0
    invalid_removed = 0
    valid_pairs: List[Tuple[Path, List[str]]] = []

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in VALID_EXTS:
            continue

        # Check image readability
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            invalid_removed += 1
            continue

        # Deduplicate by content hash
        digest = file_sha256(img_path)
        if digest in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(digest)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        ok, cleaned_lines = validate_yolo_label(lbl_path, len(TARGET_CLASSES))
        if not ok:
            invalid_removed += 1
            continue

        valid_pairs.append((img_path, cleaned_lines))

    random.seed(seed)
    random.shuffle(valid_pairs)

    n_total = len(valid_pairs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    splits_data = {
        "train": valid_pairs[:n_train],
        "val": valid_pairs[n_train : n_train + n_val],
        "test": valid_pairs[n_train + n_val :],
    }

    # Clear previous split folders cleanly
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = DATASETS_DIR / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    class_distribution = {c: 0 for c in TARGET_CLASSES}
    split_stats = {}

    for split_name, items in splits_data.items():
        split_cls_counts = {c: 0 for c in TARGET_CLASSES}
        box_count = 0
        for img_path, lines in items:
            shutil.copy2(img_path, DATASETS_DIR / "images" / split_name / img_path.name)
            with open(DATASETS_DIR / "labels" / split_name / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            for ln in lines:
                cid = int(ln.split()[0])
                cname = TARGET_CLASSES[cid]
                class_distribution[cname] += 1
                split_cls_counts[cname] += 1
                box_count += 1

        split_stats[split_name] = {
            "images": len(items),
            "annotations": box_count,
            "class_counts": split_cls_counts,
        }

    # Write dataset.yaml with absolute path for reliable Ultralytics resolution
    yaml_cfg = {
        "path": str(DATASETS_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(TARGET_CLASSES),
        "names": {i: c for i, c in enumerate(TARGET_CLASSES)},
    }
    yaml_path = TRAINING_DIR / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    stats = {
        "dataset_ready": n_total > 0,
        "total_valid_images": n_total,
        "duplicates_removed": duplicates_removed,
        "invalid_removed": invalid_removed,
        "splits": split_stats,
        "class_distribution": class_distribution,
        "total_annotations": sum(class_distribution.values()),
        "dataset_yaml": str(yaml_path),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[Validate] Dataset prepared: {n_total} images (Train={len(splits_data['train'])}, Val={len(splits_data['val'])}, Test={len(splits_data['test'])})")
    print(f"[Validate] Duplicates removed: {duplicates_removed}, Invalid removed: {invalid_removed}")
    print(f"[Validate] Class distribution: {class_distribution}")
    return stats


if __name__ == "__main__":
    staged = DATASETS_DIR / "raw" / "staged_6class"
    prepare_and_split_dataset(staged)
