"""
Intelligent Object Counting & Virtual Line-Crossing Engine.
Tracks unique object IDs per category and detects virtual counting line crossings
without double-counting the same tracking ID.
"""

from typing import Any, Dict, List, Set, Tuple
from tracking import TrackingManager

VEHICLE_CLASSES = {"Car", "Motorcycle", "Bus", "Truck", "Bicycle"}


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Return True if line segment p1-p2 intersects segment q1-q2."""
    return (
        _ccw(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
        != _ccw(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
        and _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
        != _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    )


class ObjectCounter:
    """Counts unique tracked objects by class and virtual line crossings."""

    def __init__(self) -> None:
        self.seen_ids_by_class: Dict[str, Set[int]] = {
            "Person": set(),
            "Car": set(),
            "Motorcycle": set(),
            "Bus": set(),
            "Truck": set(),
            "Bicycle": set(),
        }
        self.crossed_ids: Set[int] = set()
        self.line_crossings_by_class: Dict[str, int] = {k: 0 for k in self.seen_ids_by_class}
        self.live_frame_counts: Dict[str, int] = {k: 0 for k in self.seen_ids_by_class}

    def reset(self) -> None:
        for s in self.seen_ids_by_class.values():
            s.clear()
        self.crossed_ids.clear()
        for k in self.line_crossings_by_class:
            self.line_crossings_by_class[k] = 0
            self.live_frame_counts[k] = 0

    def update(
        self,
        detections: List[Dict[str, Any]],
        tracker: TrackingManager,
        frame_shape: Tuple[int, int],
        counting_line: Dict[str, Any],
    ) -> Dict[str, Any]:
        h, w = frame_shape[:2]
        for k in self.live_frame_counts:
            self.live_frame_counts[k] = 0

        for det in detections:
            cls_name = det["class_name"]
            if cls_name in self.live_frame_counts:
                self.live_frame_counts[cls_name] += 1

            tid = det.get("track_id")
            if tid is not None and cls_name in self.seen_ids_by_class:
                self.seen_ids_by_class[cls_name].add(tid)

        # Virtual line crossing detection
        if counting_line and counting_line.get("enabled", True):
            q1 = (counting_line.get("x1", 0.0) * w, counting_line.get("y1", 0.55) * h)
            q2 = (counting_line.get("x2", 1.0) * w, counting_line.get("y2", 0.55) * h)

            for tid, state in tracker.tracks.items():
                if tid in self.crossed_ids or len(state.trajectory) < 2:
                    continue
                p1 = state.trajectory[-2]
                p2 = state.trajectory[-1]
                if _segments_intersect(p1, p2, q1, q2):
                    self.crossed_ids.add(tid)
                    state.crossed_line = True
                    state.crossing_direction = "down/right" if (p2[1] - p1[1]) >= 0 else "up/left"
                    if state.class_name in self.line_crossings_by_class:
                        self.line_crossings_by_class[state.class_name] += 1

        return self.get_summary()

    def get_summary(self) -> Dict[str, Any]:
        unique_counts = {k: len(v) for k, v in self.seen_ids_by_class.items()}
        person_count = unique_counts["Person"]
        vehicle_count = sum(unique_counts[c] for c in VEHICLE_CLASSES)
        total_objects = person_count + vehicle_count

        return {
            "total_objects": total_objects,
            "Person": person_count,
            "vehicle_count": vehicle_count,
            "Car": unique_counts["Car"],
            "Motorcycle": unique_counts["Motorcycle"],
            "Bus": unique_counts["Bus"],
            "Truck": unique_counts["Truck"],
            "Bicycle": unique_counts["Bicycle"],
            "line_crossings": len(self.crossed_ids),
            "line_crossings_by_class": dict(self.line_crossings_by_class),
            "live_frame_counts": dict(self.live_frame_counts),
        }
