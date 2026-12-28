"""
Data Augmentation Pipeline.
Implements horizontal flipping, rotation, brightness/contrast adjustment,
and mosaic augmentation for YOLO bounding boxes, plus visual verification output.
"""

import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
SAMPLES_DIR = BASE_DIR / "outputs" / "dataset_samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def horizontal_flip(image: np.ndarray, boxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
    flipped_img = cv2.flip(image, 1)
    flipped_boxes = [[cls_id, 1.0 - xc, yc, w, h] for cls_id, xc, yc, w, h in boxes]
    return flipped_img, flipped_boxes


def adjust_brightness_contrast(image: np.ndarray, alpha: float = 1.2, beta: int = 20) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def rotate_image(image: np.ndarray, angle: float = 10.0) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def create_mosaic(images: List[np.ndarray], out_size: int = 640) -> np.ndarray:
    """Combine 4 images into a 2x2 mosaic augmentation grid."""
    if len(images) < 4:
        raise ValueError("Mosaic requires 4 images.")
    half = out_size // 2
    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    positions = [(0, 0), (half, 0), (0, half), (half, half)]
    for img, (px, py) in zip(images[:4], positions):
        resized = cv2.resize(img, (half, half))
        canvas[py : py + half, px : px + half] = resized
    return canvas


def generate_augmentation_previews() -> None:
    train_imgs = sorted((DATASETS_DIR / "images" / "train").glob("*.jpg"))
    if not train_imgs:
        print("[Augmentation] No training images found.")
        return

    sample = cv2.imread(str(train_imgs[0]))
    if sample is not None:
        flipped, _ = horizontal_flip(sample, [])
        bright = adjust_brightness_contrast(sample, alpha=1.25, beta=25)
        rotated = rotate_image(sample, angle=random.uniform(-12, 12))

        cv2.imwrite(str(SAMPLES_DIR / "aug_flip.jpg"), flipped)
        cv2.imwrite(str(SAMPLES_DIR / "aug_brightness.jpg"), bright)
        cv2.imwrite(str(SAMPLES_DIR / "aug_rotate.jpg"), rotated)

    if len(train_imgs) >= 4:
        imgs4 = [cv2.imread(str(p)) for p in train_imgs[:4]]
        if all(i is not None for i in imgs4):
            mosaic = create_mosaic(imgs4)
            cv2.imwrite(str(SAMPLES_DIR / "aug_mosaic.jpg"), mosaic)

    print(f"[Augmentation] Saved augmentation previews to {SAMPLES_DIR}")


if __name__ == "__main__":
    generate_augmentation_previews()
