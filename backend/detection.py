"""
YOLO11 Object Detection & Inference Engine.
Supports both custom-trained models (models/best.pt) and pretrained YOLO11 (yolo11n.pt)
mapped to the 6 target classes: Person, Car, Motorcycle, Bus, Truck, Bicycle.
"""

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["Person", "Car", "Motorcycle", "Bus", "Truck", "Bicycle"]

# COCO class ID -> target class mapping when using pretrained COCO YOLO11 weights
COCO_TO_TARGET = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# Custom dataset class ID -> target class name
CUSTOM_ID_TO_NAME = {i: name for i, name in enumerate(TARGET_CLASSES)}

# Distinct BGR colors for OpenCV rendering
CLASS_COLORS_BGR = {
    "Person": (16, 185, 129),      # Emerald
    "Car": (245, 158, 11),         # Amber/Blue-ish in BGR -> actually (11, 158, 245) orange; let's use vivid BGR:
    "Motorcycle": (236, 72, 153),
    "Bus": (59, 130, 246),
    "Truck": (139, 92, 246),
    "Bicycle": (6, 182, 212),
}
CLASS_COLORS_BGR = {
    "Person": (129, 185, 16),      # Emerald green
    "Car": (246, 130, 59),         # Bright blue
    "Motorcycle": (153, 72, 236),  # Pink/Magenta
    "Bus": (11, 158, 245),         # Amber
    "Truck": (246, 92, 139),       # Violet
    "Bicycle": (212, 182, 6),      # Cyan
}


class YOLODetector:
    """Thread-safe YOLO11 detector and tracker wrapper."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model: Optional[YOLO] = None
        self.model_path: str = ""
        self.is_custom_model: bool = False
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self._ensure_loaded("auto")

    def resolve_model_path(self, preference: str = "auto") -> Tuple[Path, bool]:
        custom_best = MODELS_DIR / "best.pt"
        pretrained = MODELS_DIR / "yolo11n.pt"

        if preference == "custom" and custom_best.exists():
            return custom_best, True
        if preference == "pretrained":
            return (pretrained if pretrained.exists() else Path("yolo11n.pt")), False
        if preference == "auto":
            if custom_best.exists():
                return custom_best, True
            return (pretrained if pretrained.exists() else Path("yolo11n.pt")), False

        candidate = Path(preference)
        if candidate.exists():
            return candidate, ("best" in candidate.name.lower())
        return (pretrained if pretrained.exists() else Path("yolo11n.pt")), False

    def _ensure_loaded(self, preference: str = "auto") -> None:
        path, is_custom = self.resolve_model_path(preference)
        if self.model is not None and str(path) == self.model_path:
            return
        self.model = YOLO(str(path))
        self.model_path = str(path)
        self.is_custom_model = is_custom
        # Check if loaded model actually has 6 custom classes or 80 COCO classes
        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            if len(self.model.names) <= 6:
                self.is_custom_model = True
            else:
                self.is_custom_model = False

    def reload(self, preference: str = "auto") -> Dict[str, Any]:
        with self._lock:
            self.model = None
            self._ensure_loaded(preference)
            return self.get_model_info()

    def get_model_info(self) -> Dict[str, Any]:
        custom_best = MODELS_DIR / "best.pt"
        return {
            "active_model_path": self.model_path,
            "is_custom_model": self.is_custom_model,
            "custom_model_available": custom_best.exists(),
            "device": self.device,
            "classes": TARGET_CLASSES,
        }

    def _map_class(self, cls_id: int) -> Optional[str]:
        if self.is_custom_model:
            if hasattr(self.model, "names") and cls_id in self.model.names:
                raw = str(self.model.names[cls_id]).strip().title()
                if raw in TARGET_CLASSES:
                    return raw
            return CUSTOM_ID_TO_NAME.get(cls_id)
        return COCO_TO_TARGET.get(cls_id)

    def _target_class_filter(self) -> Optional[List[int]]:
        if self.is_custom_model:
            return None
        return list(COCO_TO_TARGET.keys())

    def infer_frame(
        self,
        frame: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        imgsz: int = 640,
        use_tracking: bool = True,
        persist: bool = True,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Run YOLO11 detection (or ByteTrack tracking) on a single BGR frame."""
        t0 = time.perf_counter()
        with self._lock:
            if self.model is None:
                self._ensure_loaded("auto")

            classes_filter = self._target_class_filter()
            if use_tracking:
                results = self.model.track(
                    source=frame,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    classes=classes_filter,
                    tracker="bytetrack.yaml",
                    persist=persist,
                    verbose=False,
                    device=self.device,
                )
            else:
                results = self.model.predict(
                    source=frame,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    classes=classes_filter,
                    verbose=False,
                    device=self.device,
                )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        detections: List[Dict[str, Any]] = []

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else [None] * len(xyxy)
                )

                for box, score, cls_id, tid in zip(xyxy, confs, clss, track_ids):
                    mapped_name = self._map_class(int(cls_id))
                    if mapped_name is None:
                        continue
                    detections.append(
                        {
                            "class_id": TARGET_CLASSES.index(mapped_name),
                            "class_name": mapped_name,
                            "confidence": round(float(score), 4),
                            "bbox": [round(float(v), 2) for v in box.tolist()],
                            "track_id": int(tid) if tid is not None else None,
                        }
                    )

        return detections, round(inference_ms, 2)


def draw_annotations(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    trajectories: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    counting_line: Optional[Dict[str, Any]] = None,
    fps: float = 0.0,
    show_trajectories: bool = True,
) -> np.ndarray:
    """Render bounding boxes, labels, confidence, tracking IDs, trajectories, and counting line."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Draw virtual counting line if enabled
    if counting_line and counting_line.get("enabled", True):
        lx1 = int(counting_line.get("x1", 0.0) * w)
        ly1 = int(counting_line.get("y1", 0.55) * h)
        lx2 = int(counting_line.get("x2", 1.0) * w)
        ly2 = int(counting_line.get("y2", 0.55) * h)
        cv2.line(annotated, (lx1, ly1), (lx2, ly2), (0, 215, 255), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            "COUNTING LINE",
            (lx1 + 10, max(20, ly1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

    # Draw trajectories
    if show_trajectories and trajectories:
        for tid, pts in trajectories.items():
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    thickness = max(1, int(alpha * 3))
                    cv2.line(annotated, pts[i - 1], pts[i], (56, 189, 248), thickness, cv2.LINE_AA)

    # Draw bounding boxes & labels
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cls_name = det["class_name"]
        conf_pct = int(round(det["confidence"] * 100))
        tid = det.get("track_id")
        color = CLASS_COLORS_BGR.get(cls_name, (255, 255, 255))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"ID:{tid} {cls_name} {conf_pct}%" if tid is not None else f"{cls_name} {conf_pct}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    # Subtle HUD overlay for live FPS
    if fps > 0:
        cv2.rectangle(annotated, (10, 10), (145, 40), (15, 23, 42), -1)
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (18, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (52, 211, 153),
            2,
            cv2.LINE_AA,
        )

    return annotated
