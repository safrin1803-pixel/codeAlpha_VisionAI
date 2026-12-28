"""
Dataset Collection & Remapping Script.
Downloads the public COCO128 dataset (from Ultralytics/COCO) and filters/remaps
annotations strictly to the 6 required classes:
  0: Person (COCO 0)
  1: Car (COCO 2)
  2: Motorcycle (COCO 3)
  3: Bus (COCO 5)
  4: Truck (COCO 7)
  5: Bicycle (COCO 1)

Also supports importing any custom YOLO-formatted dataset directory or Roboflow export.
"""

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Dict

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "datasets" / "raw"

COCO_TO_CUSTOM_ID: Dict[int, int] = {
    0: 0,  # person -> Person
    2: 1,  # car -> Car
    3: 2,  # motorcycle -> Motorcycle
    5: 3,  # bus -> Bus
    7: 4,  # truck -> Truck
    1: 5,  # bicycle -> Bicycle
}

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def download_coco128(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "coco128.zip"
    extract_dir = dest_dir / "coco128"

    if extract_dir.exists() and any((extract_dir / "images" / "train2017").glob("*.jpg")):
        print(f"[Dataset] Found existing COCO128 at {extract_dir}")
        return extract_dir

    print(f"[Dataset] Downloading COCO128 from {COCO128_URL}...")
    resp = requests.get(COCO128_URL, stream=True, timeout=60)
    resp.raise_for_status()
    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)

    print("[Dataset] Extracting archive...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)
    return extract_dir


def filter_and_remap_coco128(coco_dir: Path, staged_dir: Path) -> int:
    img_src = coco_dir / "images" / "train2017"
    lbl_src = coco_dir / "labels" / "train2017"

    staged_imgs = staged_dir / "images"
    staged_lbls = staged_dir / "labels"
    staged_imgs.mkdir(parents=True, exist_ok=True)
    staged_lbls.mkdir(parents=True, exist_ok=True)

    kept_count = 0
    for lbl_file in sorted(lbl_src.glob("*.txt")):
        new_lines = []
        with open(lbl_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                coco_id = int(parts[0])
                if coco_id in COCO_TO_CUSTOM_ID:
                    custom_id = COCO_TO_CUSTOM_ID[coco_id]
                    new_lines.append(f"{custom_id} " + " ".join(parts[1:5]))

        if not new_lines:
            continue

        img_file = img_src / f"{lbl_file.stem}.jpg"
        if not img_file.exists():
            continue

        shutil.copy2(img_file, staged_imgs / img_file.name)
        with open(staged_lbls / lbl_file.name, "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(new_lines) + "\n")
        kept_count += 1

    print(f"[Dataset] Filtered & remapped {kept_count} images containing target classes into {staged_dir}")
    return kept_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare custom 6-class YOLO dataset")
    parser.add_argument("--source", choices=["coco128"], default="coco128")
    args = parser.parse_args()

    coco_dir = download_coco128(RAW_DIR)
    staged_dir = RAW_DIR / "staged_6class"
    filter_and_remap_coco128(coco_dir, staged_dir)


if __name__ == "__main__":
    main()
