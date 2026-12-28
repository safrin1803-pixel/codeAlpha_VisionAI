"""
SQLite Database layer for the AI-Powered Object Detection, Tracking & Training System.
Manages sessions, frame detections, ByteTrack trajectories, object counts,
video analysis jobs, training runs, evaluation metrics, and application settings.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "backend" / "object_detection.db"

TARGET_CLASSES = ["Person", "Car", "Motorcycle", "Bus", "Truck", "Bicycle"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all required tables and default settings if they do not exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT NOT NULL,
                source_type TEXT NOT NULL CHECK(source_type IN ('webcam', 'video', 'image')),
                source_path TEXT,
                model_name TEXT NOT NULL,
                confidence_threshold REAL NOT NULL DEFAULT 0.35,
                iou_threshold REAL NOT NULL DEFAULT 0.45,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                total_frames INTEGER NOT NULL DEFAULT 0,
                avg_fps REAL NOT NULL DEFAULT 0.0,
                avg_inference_ms REAL NOT NULL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS detection_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                frame_number INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_x1 REAL NOT NULL,
                bbox_y1 REAL NOT NULL,
                bbox_x2 REAL NOT NULL,
                bbox_y2 REAL NOT NULL,
                track_id INTEGER,
                FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_detection_results_session
                ON detection_results(session_id, frame_number);

            CREATE TABLE IF NOT EXISTS tracking_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                first_seen_frame INTEGER NOT NULL,
                last_seen_frame INTEGER NOT NULL,
                total_frames_visible INTEGER NOT NULL DEFAULT 1,
                avg_confidence REAL NOT NULL DEFAULT 0.0,
                crossed_line INTEGER NOT NULL DEFAULT 0,
                crossing_direction TEXT,
                trajectory_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL,
                UNIQUE(session_id, track_id),
                FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS object_counts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL UNIQUE,
                total_objects INTEGER NOT NULL DEFAULT 0,
                person_count INTEGER NOT NULL DEFAULT 0,
                vehicle_count INTEGER NOT NULL DEFAULT 0,
                car_count INTEGER NOT NULL DEFAULT 0,
                motorcycle_count INTEGER NOT NULL DEFAULT 0,
                bus_count INTEGER NOT NULL DEFAULT 0,
                truck_count INTEGER NOT NULL DEFAULT 0,
                bicycle_count INTEGER NOT NULL DEFAULT 0,
                line_crossings INTEGER NOT NULL DEFAULT 0,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS video_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                input_video_path TEXT NOT NULL,
                processed_video_path TEXT,
                duration_sec REAL DEFAULT 0.0,
                fps REAL DEFAULT 0.0,
                resolution TEXT,
                total_frames INTEGER DEFAULT 0,
                processed_frames INTEGER DEFAULT 0,
                total_detections INTEGER DEFAULT 0,
                unique_tracks INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'queued',
                csv_report_path TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                dataset_yaml TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                batch_size INTEGER NOT NULL,
                imgsz INTEGER NOT NULL,
                device TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                current_epoch INTEGER NOT NULL DEFAULT 0,
                best_map50 REAL,
                best_map50_95 REAL,
                best_precision REAL,
                best_recall REAL,
                best_model_path TEXT,
                results_dir TEXT,
                metrics_json TEXT DEFAULT '[]',
                started_at TEXT NOT NULL,
                completed_at TEXT,
                error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS evaluation_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_path TEXT NOT NULL,
                dataset_yaml TEXT NOT NULL,
                split TEXT NOT NULL DEFAULT 'val',
                map50 REAL NOT NULL,
                map50_95 REAL NOT NULL,
                precision REAL NOT NULL,
                recall REAL NOT NULL,
                f1_score REAL NOT NULL,
                inference_ms REAL DEFAULT 0.0,
                per_class_json TEXT NOT NULL DEFAULT '[]',
                confusion_matrix_path TEXT,
                pr_curve_path TEXT,
                evaluated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        default_settings = {
            "active_model": "auto",
            "confidence_threshold": "0.35",
            "iou_threshold": "0.45",
            "tracker_type": "bytetrack",
            "counting_line": json.dumps({"x1": 0.0, "y1": 0.55, "x2": 1.0, "y2": 0.55, "enabled": True}),
            "webcam_index": "0",
            "imgsz": "640",
            "show_trajectories": "true",
            "trajectory_length": "30",
        }
        now = utc_now()
        for k, v in default_settings.items():
            conn.execute(
                "INSERT OR IGNORE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                (k, v, now),
            )


def get_settings() -> Dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    result: Dict[str, Any] = {}
    for row in rows:
        k, v = row["key"], row["value"]
        if k == "counting_line":
            try:
                result[k] = json.loads(v)
            except json.JSONDecodeError:
                result[k] = {"x1": 0.0, "y1": 0.55, "x2": 1.0, "y2": 0.55, "enabled": True}
        elif v in ("true", "false"):
            result[k] = v == "true"
        elif k in ("confidence_threshold", "iou_threshold"):
            result[k] = float(v)
        elif k in ("webcam_index", "imgsz", "trajectory_length"):
            result[k] = int(v)
        else:
            result[k] = v
    return result


def update_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now()
    with db_session() as conn:
        for k, v in updates.items():
            if isinstance(v, (dict, list)):
                val_str = json.dumps(v)
            elif isinstance(v, bool):
                val_str = "true" if v else "false"
            else:
                val_str = str(v)
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (k, val_str, now),
            )
    return get_settings()


def create_session(
    session_name: str,
    source_type: str,
    model_name: str,
    confidence_threshold: float,
    iou_threshold: float = 0.45,
    source_path: Optional[str] = None,
) -> int:
    now = utc_now()
    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO detection_sessions
            (session_name, source_type, source_path, model_name, confidence_threshold, iou_threshold, started_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
            """,
            (session_name, source_type, source_path, model_name, confidence_threshold, iou_threshold, now),
        )
        session_id = cur.lastrowid
        conn.execute(
            """
            INSERT INTO object_counts (session_id, recorded_at) VALUES (?, ?)
            """,
            (session_id, now),
        )
        return int(session_id)


def finalize_session(
    session_id: int,
    total_frames: int,
    avg_fps: float,
    avg_inference_ms: float,
    status: str = "completed",
) -> None:
    with db_session() as conn:
        conn.execute(
            """
            UPDATE detection_sessions
            SET ended_at = ?, status = ?, total_frames = ?, avg_fps = ?, avg_inference_ms = ?
            WHERE id = ?
            """,
            (utc_now(), status, total_frames, round(avg_fps, 2), round(avg_inference_ms, 2), session_id),
        )


def save_frame_detections(session_id: int, frame_number: int, detections: List[Dict[str, Any]]) -> None:
    if not detections:
        return
    now = utc_now()
    with db_session() as conn:
        conn.executemany(
            """
            INSERT INTO detection_results
            (session_id, frame_number, timestamp, class_id, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, track_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    frame_number,
                    now,
                    int(d["class_id"]),
                    d["class_name"],
                    float(d["confidence"]),
                    float(d["bbox"][0]),
                    float(d["bbox"][1]),
                    float(d["bbox"][2]),
                    float(d["bbox"][3]),
                    int(d["track_id"]) if d.get("track_id") is not None else None,
                )
                for d in detections
            ],
        )


def upsert_object_counts(session_id: int, counts: Dict[str, int]) -> None:
    now = utc_now()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO object_counts
            (session_id, total_objects, person_count, vehicle_count, car_count,
             motorcycle_count, bus_count, truck_count, bicycle_count, line_crossings, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                total_objects=excluded.total_objects,
                person_count=excluded.person_count,
                vehicle_count=excluded.vehicle_count,
                car_count=excluded.car_count,
                motorcycle_count=excluded.motorcycle_count,
                bus_count=excluded.bus_count,
                truck_count=excluded.truck_count,
                bicycle_count=excluded.bicycle_count,
                line_crossings=excluded.line_crossings,
                recorded_at=excluded.recorded_at
            """,
            (
                session_id,
                counts.get("total_objects", 0),
                counts.get("Person", 0),
                counts.get("vehicle_count", 0),
                counts.get("Car", 0),
                counts.get("Motorcycle", 0),
                counts.get("Bus", 0),
                counts.get("Truck", 0),
                counts.get("Bicycle", 0),
                counts.get("line_crossings", 0),
                now,
            ),
        )


def upsert_tracking_records(session_id: int, tracks: List[Dict[str, Any]]) -> None:
    if not tracks:
        return
    now = utc_now()
    with db_session() as conn:
        for t in tracks:
            conn.execute(
                """
                INSERT INTO tracking_history
                (session_id, track_id, class_name, first_seen_frame, last_seen_frame,
                 total_frames_visible, avg_confidence, crossed_line, crossing_direction, trajectory_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, track_id) DO UPDATE SET
                    last_seen_frame=excluded.last_seen_frame,
                    total_frames_visible=excluded.total_frames_visible,
                    avg_confidence=excluded.avg_confidence,
                    crossed_line=excluded.crossed_line,
                    crossing_direction=excluded.crossing_direction,
                    trajectory_json=excluded.trajectory_json,
                    updated_at=excluded.updated_at
                """,
                (
                    session_id,
                    int(t["track_id"]),
                    t["class_name"],
                    int(t["first_seen_frame"]),
                    int(t["last_seen_frame"]),
                    int(t["total_frames_visible"]),
                    float(t["avg_confidence"]),
                    1 if t.get("crossed_line") else 0,
                    t.get("crossing_direction"),
                    json.dumps(t.get("trajectory", [])[-30:]),
                    now,
                ),
            )


def get_overview_stats() -> Dict[str, Any]:
    with db_session() as conn:
        sessions_count = conn.execute("SELECT COUNT(*) FROM detection_sessions").fetchone()[0]
        total_detections = conn.execute("SELECT COUNT(*) FROM detection_results").fetchone()[0]
        unique_tracks = conn.execute("SELECT COUNT(*) FROM tracking_history").fetchone()[0]
        videos_processed = conn.execute(
            "SELECT COUNT(*) FROM video_analyses WHERE status = 'completed'"
        ).fetchone()[0]

        counts_row = conn.execute(
            """
            SELECT
                COALESCE(SUM(total_objects), 0) AS total_objects,
                COALESCE(SUM(person_count), 0) AS person_count,
                COALESCE(SUM(vehicle_count), 0) AS vehicle_count,
                COALESCE(SUM(car_count), 0) AS car_count,
                COALESCE(SUM(motorcycle_count), 0) AS motorcycle_count,
                COALESCE(SUM(bus_count), 0) AS bus_count,
                COALESCE(SUM(truck_count), 0) AS truck_count,
                COALESCE(SUM(bicycle_count), 0) AS bicycle_count,
                COALESCE(SUM(line_crossings), 0) AS line_crossings
            FROM object_counts
            """
        ).fetchone()

        recent_sessions = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.*, oc.total_objects, oc.person_count, oc.vehicle_count, oc.line_crossings
                FROM detection_sessions s
                LEFT JOIN object_counts oc ON oc.session_id = s.id
                ORDER BY s.id DESC LIMIT 10
                """
            ).fetchall()
        ]

        latest_eval = conn.execute(
            "SELECT * FROM evaluation_metrics ORDER BY id DESC LIMIT 1"
        ).fetchone()

        latest_train = conn.execute(
            "SELECT * FROM training_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "sessions_count": sessions_count,
        "total_detections": total_detections,
        "unique_tracks": unique_tracks,
        "videos_processed": videos_processed,
        "counts": dict(counts_row) if counts_row else {},
        "recent_sessions": recent_sessions,
        "latest_evaluation": dict(latest_eval) if latest_eval else None,
        "latest_training": dict(latest_train) if latest_train else None,
    }


def get_session_history(limit: int = 50) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT s.*, oc.total_objects, oc.person_count, oc.vehicle_count,
                   oc.car_count, oc.motorcycle_count, oc.bus_count, oc.truck_count,
                   oc.bicycle_count, oc.line_crossings
            FROM detection_sessions s
            LEFT JOIN object_counts oc ON oc.session_id = s.id
            ORDER BY s.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_session_detail(session_id: int) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        session = conn.execute("SELECT * FROM detection_sessions WHERE id = ?", (session_id,)).fetchone()
        if not session:
            return None
        counts = conn.execute("SELECT * FROM object_counts WHERE session_id = ?", (session_id,)).fetchone()
        tracks = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM tracking_history WHERE session_id = ? ORDER BY track_id ASC",
                (session_id,),
            ).fetchall()
        ]
        class_breakdown = [
            dict(r)
            for r in conn.execute(
                """
                SELECT class_name, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM detection_results
                WHERE session_id = ?
                GROUP BY class_name
                """,
                (session_id,),
            ).fetchall()
        ]
    return {
        "session": dict(session),
        "counts": dict(counts) if counts else {},
        "tracks": tracks,
        "class_breakdown": class_breakdown,
    }
