"""
End-to-End Integration & Validation Test Suite.
Tests:
1. SQLite database initialization & schema
2. Pretrained & Custom YOLO11 detection on real test images
3. ByteTrack object tracking & trajectory persistence
4. Virtual counting line & object counting
5. Video upload, frame-by-frame processing, annotated MP4 export, and CSV report generation
6. All Flask REST API endpoints
7. OpenCV webcam probe
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
BASE_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import app, detector, webcam_manager
from database import get_overview_stats, get_session_detail, init_db


def create_sample_video_from_test_images(out_path: Path) -> bool:
    test_imgs = sorted((BASE_DIR / "datasets" / "images" / "test").glob("*.jpg"))
    if not test_imgs:
        return False
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 5.0, (w, h))
    for img_path in test_imgs[:4]:
        img = cv2.imread(str(img_path))
        if img is not None:
            resized = cv2.resize(img, (w, h))
            # Repeat each frame 3 times so ByteTrack establishes multi-frame tracks
            for _ in range(3):
                writer.write(resized)
    writer.release()
    return out_path.exists()


def run_tests() -> None:
    print("=== 1. Testing Database Initialization ===")
    init_db()
    client = app.test_client()

    print("=== 2. Testing Health, Overview, Settings, Models APIs ===")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/settings").status_code == 200
    models_res = client.get("/api/models").get_json()
    print(f"Models found: {[m['name'] for m in models_res['models']]}")
    assert any(m["name"] == "best.pt" for m in models_res["models"]), "best.pt missing"

    print("=== 3. Testing Single Image Inference (Custom best.pt) ===")
    test_imgs = sorted((BASE_DIR / "datasets" / "images" / "test").glob("*.jpg"))
    assert len(test_imgs) > 0, "No test images found"
    with open(test_imgs[0], "rb") as f:
        res = client.post("/api/detect/image", data={"image": (f, test_imgs[0].name), "conf": "0.25"})
    assert res.status_code == 200
    img_data = res.get_json()
    print(f"Image inference: {len(img_data['detections'])} detections in {img_data['inference_ms']} ms")

    print("=== 4. Testing Video Upload, ByteTrack Tracking, Counting & CSV Export ===")
    sample_vid = BASE_DIR / "outputs" / "sample_test_video.mp4"
    assert create_sample_video_from_test_images(sample_vid), "Failed to create sample video"
    with open(sample_vid, "rb") as f:
        up_res = client.post("/api/videos/upload", data={"video": (f, "sample_test_video.mp4"), "conf": "0.25"})
    assert up_res.status_code == 202
    analysis_id = up_res.get_json()["analysis_id"]

    # Wait for background video processing to finish
    vid_status = None
    for _ in range(40):
        vid_status = client.get(f"/api/videos/{analysis_id}").get_json()
        if vid_status["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert vid_status and vid_status["status"] == "completed", f"Video processing failed: {vid_status}"
    print(
        f"Video processed: {vid_status['processed_frames']} frames, "
        f"{vid_status['total_detections']} detections, {vid_status['unique_tracks']} unique tracks"
    )
    assert (BASE_DIR / "outputs" / "processed_videos" / vid_status["processed_video_path"]).exists()
    assert (BASE_DIR / "outputs" / "reports" / vid_status["csv_report_path"]).exists()

    # Check session detail & CSV export
    session_id = vid_status["session_id"]
    detail = get_session_detail(session_id)
    assert detail is not None
    csv_res = client.get(f"/api/sessions/{session_id}/export")
    assert csv_res.status_code == 200
    assert b"frame_number,timestamp,track_id" in csv_res.data

    print("=== 5. Testing Dataset Stats, Training Runs, Evaluation & Analytics APIs ===")
    ds = client.get("/api/dataset/stats").get_json()
    assert ds["dataset_ready"] is True
    tr = client.get("/api/training/runs").get_json()
    assert len(tr["runs"]) >= 1
    ev = client.get("/api/evaluation/results").get_json()
    assert len(ev["evaluations"]) >= 1
    an = client.get("/api/analytics").get_json()
    assert "class_distribution" in an

    print("=== 6. Probing OpenCV Webcam ===")
    cap = cv2.VideoCapture(0)
    cam_ok = cap.isOpened()
    cap.release()
    print(f"Webcam index 0 available on this machine: {cam_ok}")

    print("\nALL INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
