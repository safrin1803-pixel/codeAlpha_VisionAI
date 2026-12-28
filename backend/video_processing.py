"""
Real-Time Webcam & Uploaded Video Processing Pipeline.
Handles OpenCV webcam capture, start/pause/stop controls, MJPEG streaming,
uploaded video frame-by-frame processing, annotated video export, and CSV report generation.
"""

import csv
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import cv2
import numpy as np

from counting import ObjectCounter
from database import (
    create_session,
    db_session,
    finalize_session,
    get_settings,
    save_frame_detections,
    upsert_object_counts,
    upsert_tracking_records,
    utc_now,
)
from detection import YOLODetector, draw_annotations
from tracking import TrackingManager

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PROCESSED_VIDEOS_DIR = OUTPUTS_DIR / "processed_videos"
SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"
REPORTS_DIR = OUTPUTS_DIR / "reports"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"

for d in (PROCESSED_VIDEOS_DIR, SCREENSHOTS_DIR, REPORTS_DIR, UPLOADS_DIR):
    d.mkdir(parents=True, exist_ok=True)


class WebcamStreamManager:
    """Manages real-time webcam detection, ByteTrack tracking, and object counting."""

    def __init__(self, detector: YOLODetector) -> None:
        self.detector = detector
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.status: str = "stopped"  # stopped | running | paused | error
        self.error_message: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.session_id: Optional[int] = None

        self.tracker = TrackingManager()
        self.counter = ObjectCounter()

        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_detections: list = []
        self.frame_number: int = 0
        self.fps: float = 0.0
        self.inference_ms: float = 0.0
        self.fps_history: list = []
        self.inference_sum: float = 0.0

    def start(self, webcam_index: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if self.status == "running":
                return self.get_status()
            if self.status == "paused":
                self.status = "running"
                return self.get_status()

            settings = get_settings()
            idx = webcam_index if webcam_index is not None else settings.get("webcam_index", 0)

            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                self.status = "error"
                self.error_message = f"Unable to open webcam at index {idx}. Ensure a camera is connected and not in use."
                return self.get_status()

            self.cap = cap
            self.error_message = None
            self.tracker.reset()
            self.counter.reset()
            self.frame_number = 0
            self.fps = 0.0
            self.inference_ms = 0.0
            self.fps_history = []
            self.inference_sum = 0.0

            model_info = self.detector.get_model_info()
            self.session_id = create_session(
                session_name=f"Webcam Live #{datetime.now().strftime('%H:%M:%S')}",
                source_type="webcam",
                model_name=Path(model_info["active_model_path"]).name,
                confidence_threshold=settings.get("confidence_threshold", 0.35),
                iou_threshold=settings.get("iou_threshold", 0.45),
                source_path=f"camera:{idx}",
            )

            self.status = "running"
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.status == "running":
                self.status = "paused"
            return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self.status == "paused":
                self.status = "running"
            return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self.status in ("running", "paused"):
                self.status = "stopped"
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.session_id is not None:
                avg_fps = sum(self.fps_history) / max(1, len(self.fps_history))
                avg_inf = self.inference_sum / max(1, self.frame_number)
                upsert_object_counts(self.session_id, self.counter.get_summary())
                upsert_tracking_records(self.session_id, self.tracker.get_all_tracks())
                finalize_session(self.session_id, self.frame_number, avg_fps, avg_inf, "completed")
                self.session_id = None
            return self.get_status()

    def capture_screenshot(self) -> Optional[str]:
        with self._lock:
            if self.latest_frame is None:
                return None
            filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            out_path = SCREENSHOTS_DIR / filename
            cv2.imwrite(str(out_path), self.latest_frame)
            return filename

    def _loop(self) -> None:
        last_db_flush = time.time()
        while True:
            with self._lock:
                current_status = self.status
                cap = self.cap
                session_id = self.session_id

            if current_status == "stopped" or cap is None:
                break

            if current_status == "paused":
                time.sleep(0.1)
                continue

            t_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                with self._lock:
                    self.status = "error"
                    self.error_message = "Webcam stream ended or failed to read frame."
                break

            settings = get_settings()
            conf = float(settings.get("confidence_threshold", 0.35))
            iou = float(settings.get("iou_threshold", 0.45))
            imgsz = int(settings.get("imgsz", 640))
            counting_line = settings.get("counting_line", {"x1": 0.0, "y1": 0.55, "x2": 1.0, "y2": 0.55, "enabled": True})
            show_traj = bool(settings.get("show_trajectories", True))

            self.frame_number += 1
            detections, inf_ms = self.detector.infer_frame(
                frame, conf=conf, iou=iou, imgsz=imgsz, use_tracking=True, persist=True
            )
            trajectories = self.tracker.update(detections, self.frame_number)
            self.counter.update(detections, self.tracker, frame.shape, counting_line)

            elapsed = time.perf_counter() - t_start
            fps = 1.0 / max(1e-4, elapsed)

            annotated = draw_annotations(
                frame,
                detections,
                trajectories=trajectories,
                counting_line=counting_line,
                fps=fps,
                show_trajectories=show_traj,
            )

            ok_enc, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with self._lock:
                self.fps = round(fps, 1)
                self.inference_ms = inf_ms
                self.inference_sum += inf_ms
                self.fps_history.append(fps)
                if len(self.fps_history) > 120:
                    self.fps_history.pop(0)
                self.latest_detections = detections
                self.latest_frame = annotated
                if ok_enc:
                    self.latest_jpeg = buf.tobytes()

            if session_id is not None:
                if detections and self.frame_number % 3 == 0:
                    save_frame_detections(session_id, self.frame_number, detections)
                if time.time() - last_db_flush >= 2.0:
                    upsert_object_counts(session_id, self.counter.get_summary())
                    upsert_tracking_records(session_id, self.tracker.get_all_tracks())
                    last_db_flush = time.time()

    def mjpeg_generator(self) -> Generator[bytes, None, None]:
        while True:
            with self._lock:
                status = self.status
                jpeg = self.latest_jpeg
            if status not in ("running", "paused"):
                break
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            time.sleep(0.03)

    def get_status(self) -> Dict[str, Any]:
        avg_conf = 0.0
        if self.latest_detections:
            avg_conf = round(
                sum(d["confidence"] for d in self.latest_detections) / len(self.latest_detections), 4
            )
        return {
            "status": self.status,
            "error": self.error_message,
            "session_id": self.session_id,
            "frame_number": self.frame_number,
            "fps": self.fps,
            "inference_ms": self.inference_ms,
            "avg_confidence": avg_conf,
            "active_tracks": self.tracker.get_active_track_count(),
            "detections": self.latest_detections,
            "counts": self.counter.get_summary(),
            "tracks": self.tracker.get_all_tracks()[:100],
        }


def process_video_file(
    video_path: Path,
    original_filename: str,
    detector: YOLODetector,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    counting_line: Optional[Dict[str, Any]] = None,
) -> int:
    """Create a video analysis job and process the video asynchronously in a background thread."""
    settings = get_settings()
    conf_val = float(conf if conf is not None else settings.get("confidence_threshold", 0.35))
    iou_val = float(iou if iou is not None else settings.get("iou_threshold", 0.45))
    line_cfg = counting_line if counting_line is not None else settings.get(
        "counting_line", {"x1": 0.0, "y1": 0.55, "x2": 1.0, "y2": 0.55, "enabled": True}
    )

    model_info = detector.get_model_info()
    session_id = create_session(
        session_name=f"Video: {original_filename}",
        source_type="video",
        model_name=Path(model_info["active_model_path"]).name,
        confidence_threshold=conf_val,
        iou_threshold=iou_val,
        source_path=str(video_path),
    )

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO video_analyses
            (session_id, original_filename, input_video_path, status, created_at)
            VALUES (?, ?, ?, 'processing', ?)
            """,
            (session_id, original_filename, str(video_path), utc_now()),
        )
        analysis_id = int(cur.lastrowid)

    thread = threading.Thread(
        target=_run_video_job,
        args=(analysis_id, session_id, video_path, original_filename, detector, conf_val, iou_val, line_cfg, settings),
        daemon=True,
    )
    thread.start()
    return analysis_id


def _run_video_job(
    analysis_id: int,
    session_id: int,
    video_path: Path,
    original_filename: str,
    detector: YOLODetector,
    conf: float,
    iou: float,
    counting_line: Dict[str, Any],
    settings: Dict[str, Any],
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        with db_session() as conn:
            conn.execute(
                "UPDATE video_analyses SET status='failed', error_message=? WHERE id=?",
                ("Could not open uploaded video file.", analysis_id),
            )
        finalize_session(session_id, 0, 0.0, 0.0, "failed")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

    stem = Path(original_filename).stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_video_name = f"{stem}_annotated_{ts}.mp4"
    out_video_path = PROCESSED_VIDEOS_DIR / out_video_name
    csv_name = f"{stem}_report_{ts}.csv"
    csv_path = REPORTS_DIR / csv_name

    # Try H.264 (avc1) first for browser HTML5 compatibility, fallback to mp4v
    writer = None
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()

    if writer is None:
        cap.release()
        with db_session() as conn:
            conn.execute(
                "UPDATE video_analyses SET status='failed', error_message=? WHERE id=?",
                ("Failed to initialize VideoWriter.", analysis_id),
            )
        finalize_session(session_id, 0, 0.0, 0.0, "failed")
        return

    with db_session() as conn:
        conn.execute(
            """
            UPDATE video_analyses
            SET duration_sec=?, fps=?, resolution=?, total_frames=?, processed_video_path=?, csv_report_path=?
            WHERE id=?
            """,
            (duration_sec, round(fps, 2), f"{width}x{height}", total_frames, out_video_name, csv_name, analysis_id),
        )

    tracker = TrackingManager()
    counter = ObjectCounter()
    imgsz = int(settings.get("imgsz", 640))
    show_traj = bool(settings.get("show_trajectories", True))

    frame_idx = 0
    total_detections = 0
    inf_sum = 0.0
    t_job_start = time.perf_counter()

    csv_rows = []
    # Reset tracker state in YOLO for a clean video run
    detector.reload(settings.get("active_model", "auto"))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            t_f = time.perf_counter()
            detections, inf_ms = detector.infer_frame(
                frame, conf=conf, iou=iou, imgsz=imgsz, use_tracking=True, persist=True
            )
            inf_sum += inf_ms
            total_detections += len(detections)

            trajectories = tracker.update(detections, frame_idx)
            counter.update(detections, tracker, frame.shape, counting_line)
            proc_fps = 1.0 / max(1e-4, time.perf_counter() - t_f)

            annotated = draw_annotations(
                frame,
                detections,
                trajectories=trajectories,
                counting_line=counting_line,
                fps=proc_fps,
                show_trajectories=show_traj,
            )
            writer.write(annotated)

            if detections:
                save_frame_detections(session_id, frame_idx, detections)
                for d in detections:
                    csv_rows.append(
                        {
                            "frame": frame_idx,
                            "timestamp_sec": round(frame_idx / fps, 3),
                            "track_id": d.get("track_id", ""),
                            "class_name": d["class_name"],
                            "confidence": d["confidence"],
                            "x1": d["bbox"][0],
                            "y1": d["bbox"][1],
                            "x2": d["bbox"][2],
                            "y2": d["bbox"][3],
                        }
                    )

            if frame_idx % 15 == 0:
                with db_session() as conn:
                    conn.execute(
                        "UPDATE video_analyses SET processed_frames=?, total_detections=? WHERE id=?",
                        (frame_idx, total_detections, analysis_id),
                    )
    finally:
        cap.release()
        writer.release()

    # Write CSV report
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame", "timestamp_sec", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(csv_rows)

    elapsed_total = max(1e-3, time.perf_counter() - t_job_start)
    avg_fps = frame_idx / elapsed_total
    avg_inf = inf_sum / max(1, frame_idx)
    summary = counter.get_summary()
    all_tracks = tracker.get_all_tracks()

    upsert_object_counts(session_id, summary)
    upsert_tracking_records(session_id, all_tracks)
    finalize_session(session_id, frame_idx, avg_fps, avg_inf, "completed")

    with db_session() as conn:
        conn.execute(
            """
            UPDATE video_analyses
            SET status='completed', processed_frames=?, total_frames=?, total_detections=?,
                unique_tracks=?, completed_at=?
            WHERE id=?
            """,
            (frame_idx, frame_idx, total_detections, len(all_tracks), utc_now(), analysis_id),
        )
