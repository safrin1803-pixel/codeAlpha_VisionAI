"""
Flask REST API & Video Streaming Server for the AI-Powered Object Detection,
Tracking, Counting & Custom YOLO11 Training System.
"""

import base64
import csv
import io
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Ensure backend directory is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import (
    TARGET_CLASSES,
    db_session,
    get_overview_stats,
    get_session_detail,
    get_session_history,
    get_settings,
    init_db,
    update_settings,
)
from detection import YOLODetector, draw_annotations
from evaluation import EVAL_DIR, get_all_evaluations, run_evaluation
from training import get_training_runs, start_training_job
from video_processing import (
    PROCESSED_VIDEOS_DIR,
    REPORTS_DIR,
    SCREENSHOTS_DIR,
    UPLOADS_DIR,
    WebcamStreamManager,
    process_video_file,
)

BASE_DIR = BACKEND_DIR.parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB max upload

init_db()
detector = YOLODetector()
webcam_manager = WebcamStreamManager(detector)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": detector.get_model_info()})


@app.route("/api/overview", methods=["GET"])
def overview():
    stats = get_overview_stats()
    stats["model_info"] = detector.get_model_info()
    stats["webcam"] = webcam_manager.get_status()
    return jsonify(stats)


@app.route("/api/settings", methods=["GET", "POST"])
def handle_settings():
    if request.method == "GET":
        return jsonify({"settings": get_settings(), "model_info": detector.get_model_info()})
    payload = request.get_json(silent=True) or {}
    updated = update_settings(payload)
    if "active_model" in payload:
        detector.reload(payload["active_model"])
    return jsonify({"settings": updated, "model_info": detector.get_model_info()})


@app.route("/api/models", methods=["GET"])
def list_models():
    models = []
    for p in MODELS_DIR.glob("*.pt"):
        models.append(
            {
                "name": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "is_custom": p.name == "best.pt",
            }
        )
    return jsonify({"models": models, "active": detector.get_model_info()})


@app.route("/api/models/select", methods=["POST"])
def select_model():
    payload = request.get_json(silent=True) or {}
    preference = payload.get("preference", "auto")
    update_settings({"active_model": preference})
    info = detector.reload(preference)
    return jsonify({"model_info": info})


@app.route("/api/models/upload", methods=["POST"])
def upload_custom_model():
    if "file" not in request.files:
        return jsonify({"error": "No model file uploaded."}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.endswith(".pt"):
        return jsonify({"error": "Please upload a valid PyTorch .pt weights file (e.g., best.pt)."}), 400
    dest = MODELS_DIR / "best.pt"
    f.save(str(dest))
    update_settings({"active_model": "custom"})
    info = detector.reload("custom")
    return jsonify({"message": "Custom model best.pt uploaded and activated.", "model_info": info})


# ---------------------------------------------------------------------------
# Webcam Live Detection & Tracking
# ---------------------------------------------------------------------------

@app.route("/api/webcam/start", methods=["POST"])
def webcam_start():
    payload = request.get_json(silent=True) or {}
    idx = payload.get("webcam_index")
    status = webcam_manager.start(webcam_index=idx)
    code = 200 if status["status"] != "error" else 500
    return jsonify(status), code


@app.route("/api/webcam/pause", methods=["POST"])
def webcam_pause():
    return jsonify(webcam_manager.pause())


@app.route("/api/webcam/resume", methods=["POST"])
def webcam_resume():
    return jsonify(webcam_manager.resume())


@app.route("/api/webcam/stop", methods=["POST"])
def webcam_stop():
    return jsonify(webcam_manager.stop())


@app.route("/api/webcam/status", methods=["GET"])
def webcam_status():
    return jsonify(webcam_manager.get_status())


@app.route("/api/webcam/screenshot", methods=["POST"])
def webcam_screenshot():
    filename = webcam_manager.capture_screenshot()
    if not filename:
        return jsonify({"error": "No active frame available to capture."}), 400
    return jsonify({"filename": filename, "url": f"/api/screenshots/{filename}"})


@app.route("/api/webcam/feed", methods=["GET"])
def webcam_feed():
    if webcam_manager.status not in ("running", "paused"):
        return jsonify({"error": "Webcam is not running."}), 404
    return Response(
        webcam_manager.mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/screenshots/<path:filename>", methods=["GET"])
def serve_screenshot(filename: str):
    return send_from_directory(str(SCREENSHOTS_DIR), filename)


# ---------------------------------------------------------------------------
# Single Image Detection
# ---------------------------------------------------------------------------

@app.route("/api/detect/image", methods=["POST"])
def detect_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400
    file = request.files["image"]
    raw_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image file."}), 400

    settings = get_settings()
    conf = float(request.form.get("conf", settings.get("confidence_threshold", 0.35)))
    iou = float(request.form.get("iou", settings.get("iou_threshold", 0.45)))

    detections, inf_ms = detector.infer_frame(frame, conf=conf, iou=iou, use_tracking=False)
    annotated = draw_annotations(frame, detections, show_trajectories=False)
    out_name = f"img_{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(str(SCREENSHOTS_DIR / out_name), annotated)

    ok_enc, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    annotated_b64 = (
        "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        if ok_enc
        else None
    )

    return jsonify(
        {
            "detections": detections,
            "inference_ms": inf_ms,
            "annotated_url": f"/api/screenshots/{out_name}",
            "annotated_image": annotated_b64,
            "counts": {
                cls: sum(1 for d in detections if d["class_name"] == cls)
                for cls in TARGET_CLASSES
            },
        }
    )


# ---------------------------------------------------------------------------
# Video Upload & Analysis
# ---------------------------------------------------------------------------

@app.route("/api/videos/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided."}), 400
    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    safe_name = secure_filename(file.filename)
    save_path = UPLOADS_DIR / safe_name
    file.save(str(save_path))

    conf = request.form.get("conf", type=float)
    iou = request.form.get("iou", type=float)
    line_raw = request.form.get("counting_line")
    counting_line = json.loads(line_raw) if line_raw else None

    analysis_id = process_video_file(
        save_path, safe_name, detector, conf=conf, iou=iou, counting_line=counting_line
    )
    return jsonify({"analysis_id": analysis_id, "status": "processing"}), 202


@app.route("/api/videos", methods=["GET"])
def list_videos():
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT va.*, oc.total_objects, oc.person_count, oc.vehicle_count,
                   oc.car_count, oc.motorcycle_count, oc.bus_count, oc.truck_count,
                   oc.bicycle_count, oc.line_crossings, s.avg_fps, s.avg_inference_ms
            FROM video_analyses va
            LEFT JOIN object_counts oc ON oc.session_id = va.session_id
            LEFT JOIN detection_sessions s ON s.id = va.session_id
            ORDER BY va.id DESC
            """
        ).fetchall()
    return jsonify({"videos": [dict(r) for r in rows]})


@app.route("/api/videos/<int:analysis_id>", methods=["GET"])
def get_video_status(analysis_id: int):
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT va.*, oc.total_objects, oc.person_count, oc.vehicle_count,
                   oc.car_count, oc.motorcycle_count, oc.bus_count, oc.truck_count,
                   oc.bicycle_count, oc.line_crossings, s.avg_fps, s.avg_inference_ms
            FROM video_analyses va
            LEFT JOIN object_counts oc ON oc.session_id = va.session_id
            LEFT JOIN detection_sessions s ON s.id = va.session_id
            WHERE va.id = ?
            """,
            (analysis_id,),
        ).fetchone()
    if not row:
        return jsonify({"error": "Video analysis not found."}), 404
    return jsonify(dict(row))


@app.route("/api/videos/file/<path:filename>", methods=["GET"])
def serve_processed_video(filename: str):
    return send_from_directory(str(PROCESSED_VIDEOS_DIR), filename)


@app.route("/api/reports/<path:filename>", methods=["GET"])
def serve_report(filename: str):
    return send_from_directory(str(REPORTS_DIR), filename, as_attachment=True)


# ---------------------------------------------------------------------------
# Sessions, Tracking History & CSV Export
# ---------------------------------------------------------------------------

@app.route("/api/sessions", methods=["GET"])
def sessions_list():
    limit = request.args.get("limit", default=50, type=int)
    return jsonify({"sessions": get_session_history(limit=limit)})


@app.route("/api/sessions/<int:session_id>", methods=["GET"])
def session_detail(session_id: int):
    detail = get_session_detail(session_id)
    if not detail:
        return jsonify({"error": "Session not found."}), 404
    return jsonify(detail)


@app.route("/api/sessions/<int:session_id>/export", methods=["GET"])
def export_session_csv(session_id: int):
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT frame_number, timestamp, track_id, class_name, confidence,
                   bbox_x1, bbox_y1, bbox_x2, bbox_y2
            FROM detection_results
            WHERE session_id = ?
            ORDER BY frame_number ASC, id ASC
            """,
            (session_id,),
        ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["frame_number", "timestamp", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])
    for r in rows:
        writer.writerow([r["frame_number"], r["timestamp"], r["track_id"], r["class_name"], r["confidence"], r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=session_{session_id}_report.csv"},
    )


# ---------------------------------------------------------------------------
# Dataset Statistics & Sample Visualizations
# ---------------------------------------------------------------------------

@app.route("/api/dataset/stats", methods=["GET"])
def dataset_stats():
    stats_file = OUTPUTS_DIR / "dataset_stats.json"
    if stats_file.exists():
        with open(stats_file, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))

    # Compute live from datasets/ directory if stats file hasn't been generated yet
    splits = {}
    class_counts = {c: 0 for c in TARGET_CLASSES}
    for split in ("train", "val", "test"):
        img_dir = DATASETS_DIR / "images" / split
        lbl_dir = DATASETS_DIR / "labels" / split
        img_count = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
        lbl_count = 0
        if lbl_dir.exists():
            for lf in lbl_dir.glob("*.txt"):
                lbl_count += 1
                with open(lf, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            cid = int(parts[0])
                            if 0 <= cid < len(TARGET_CLASSES):
                                class_counts[TARGET_CLASSES[cid]] += 1
        splits[split] = {"images": img_count, "labels": lbl_count}

    return jsonify(
        {
            "splits": splits,
            "class_distribution": class_counts,
            "dataset_ready": sum(s["images"] for s in splits.values()) > 0,
        }
    )


@app.route("/api/dataset/samples/<path:filename>", methods=["GET"])
def serve_dataset_sample(filename: str):
    samples_dir = OUTPUTS_DIR / "dataset_samples"
    return send_from_directory(str(samples_dir), filename)


# ---------------------------------------------------------------------------
# Custom Model Training & Evaluation
# ---------------------------------------------------------------------------

@app.route("/api/training/runs", methods=["GET"])
def training_runs():
    return jsonify({"runs": get_training_runs()})


@app.route("/api/training/start", methods=["POST"])
def start_training():
    payload = request.get_json(silent=True) or {}
    try:
        run_id = start_training_job(
            base_model=payload.get("base_model", "yolo11n.pt"),
            dataset_yaml=payload.get("dataset_yaml"),
            epochs=int(payload.get("epochs", 10)),
            batch_size=int(payload.get("batch_size", 8)),
            imgsz=int(payload.get("imgsz", 640)),
            run_name=payload.get("run_name"),
        )
        return jsonify({"run_id": run_id, "status": "running"}), 202
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/evaluation/results", methods=["GET"])
def evaluation_results():
    return jsonify({"evaluations": get_all_evaluations()})


@app.route("/api/evaluation/run", methods=["POST"])
def trigger_evaluation():
    payload = request.get_json(silent=True) or {}
    try:
        result = run_evaluation(
            model_path=payload.get("model_path"),
            dataset_yaml=payload.get("dataset_yaml"),
            split=payload.get("split", "test"),
            imgsz=int(payload.get("imgsz", 640)),
        )
        return jsonify({"evaluation": result})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/evaluation/plots/<path:filename>", methods=["GET"])
def serve_eval_plot(filename: str):
    return send_from_directory(str(EVAL_DIR), filename)


# ---------------------------------------------------------------------------
# Analytics Aggregation
# ---------------------------------------------------------------------------

@app.route("/api/analytics", methods=["GET"])
def analytics():
    with db_session() as conn:
        class_dist = [
            dict(r)
            for r in conn.execute(
                """
                SELECT class_name, COUNT(*) as total_detections,
                       ROUND(AVG(confidence), 4) as avg_confidence
                FROM detection_results
                GROUP BY class_name
                ORDER BY total_detections DESC
                """
            ).fetchall()
        ]
        session_perf = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, session_name, source_type, avg_fps, avg_inference_ms, total_frames, started_at
                FROM detection_sessions
                ORDER BY id DESC LIMIT 15
                """
            ).fetchall()
        ]
        tracks_summary = [
            dict(r)
            for r in conn.execute(
                """
                SELECT class_name, COUNT(*) as unique_tracks,
                       SUM(crossed_line) as line_crossings,
                       ROUND(AVG(total_frames_visible), 1) as avg_duration_frames
                FROM tracking_history
                GROUP BY class_name
                """
            ).fetchall()
        ]
    return jsonify(
        {
            "class_distribution": class_dist,
            "session_performance": session_perf,
            "tracks_summary": tracks_summary,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
