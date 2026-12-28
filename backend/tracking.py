"""
Object Tracking Manager.
Maintains ByteTrack ID trajectories, handles temporary disappearance without ID duplication,
and computes per-track statistics for database persistence and live visualization.
"""

from collections import deque
from typing import Any, Dict, List, Optional, Tuple


class TrackState:
    def __init__(self, track_id: int, class_name: str, frame_num: int, conf: float, center: Tuple[int, int]):
        self.track_id = track_id
        self.class_name = class_name
        self.first_seen_frame = frame_num
        self.last_seen_frame = frame_num
        self.total_frames_visible = 1
        self.conf_sum = conf
        self.trajectory: deque = deque(maxlen=40)
        self.trajectory.append(center)
        self.crossed_line = False
        self.crossing_direction: Optional[str] = None

    @property
    def avg_confidence(self) -> float:
        return round(self.conf_sum / max(1, self.total_frames_visible), 4)

    def update(self, frame_num: int, conf: float, center: Tuple[int, int], class_name: str) -> None:
        self.last_seen_frame = frame_num
        self.total_frames_visible += 1
        self.conf_sum += conf
        self.class_name = class_name
        self.trajectory.append(center)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "total_frames_visible": self.total_frames_visible,
            "avg_confidence": self.avg_confidence,
            "crossed_line": self.crossed_line,
            "crossing_direction": self.crossing_direction,
            "trajectory": list(self.trajectory),
        }


class TrackingManager:
    """Manages active and historical ByteTrack object trajectories."""

    def __init__(self, max_disappeared_frames: int = 45, max_trail_len: int = 30) -> None:
        self.tracks: Dict[int, TrackState] = {}
        self.max_disappeared_frames = max_disappeared_frames
        self.max_trail_len = max_trail_len
        self.current_frame = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.current_frame = 0

    def update(self, detections: List[Dict[str, Any]], frame_num: int) -> Dict[int, List[Tuple[int, int]]]:
        """Update track states from frame detections and return active trajectories."""
        self.current_frame = frame_num
        for det in detections:
            tid = det.get("track_id")
            if tid is None:
                continue
            x1, y1, x2, y2 = det["bbox"]
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)

            if tid in self.tracks:
                self.tracks[tid].update(frame_num, det["confidence"], (cx, cy), det["class_name"])
            else:
                state = TrackState(tid, det["class_name"], frame_num, det["confidence"], (cx, cy))
                state.trajectory = deque([center for center in state.trajectory], maxlen=self.max_trail_len)
                self.tracks[tid] = state

        return self.get_active_trajectories()

    def get_active_trajectories(self) -> Dict[int, List[Tuple[int, int]]]:
        """Return trajectories for tracks seen recently (handles temporary occlusion)."""
        active: Dict[int, List[Tuple[int, int]]] = {}
        for tid, state in self.tracks.items():
            if (self.current_frame - state.last_seen_frame) <= self.max_disappeared_frames:
                active[tid] = list(state.trajectory)
        return active

    def get_active_track_count(self) -> int:
        return sum(
            1
            for state in self.tracks.values()
            if (self.current_frame - state.last_seen_frame) <= 5
        )

    def get_all_tracks(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.tracks.values()]
