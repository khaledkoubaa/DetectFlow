"""Object tracking and counting across video frames."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.detector import Detection, FrameResult


@dataclass
class TrackRecord:
    """History for a single tracked object."""

    track_id: int
    class_name: str
    positions: list[tuple[int, int]] = field(default_factory=list)
    first_seen: int = 0
    last_seen: int = 0
    crossed: bool = False


class ObjectTracker:
    """Tracks objects across frames and counts line crossings.

    Use case: count vehicles/people crossing a virtual line in a video feed.
    The counting line is horizontal, defined by its y-coordinate.
    """

    def __init__(self, line_y: int | None = None, direction: str = "down") -> None:
        """
        Args:
            line_y: Y-coordinate for counting line. None = auto (middle of frame).
            direction: Count objects moving "down", "up", or "both".
        """
        self.line_y = line_y
        self.direction = direction
        self.tracks: dict[int, TrackRecord] = {}
        self.frame_count = 0
        self.crossing_count = 0

    def update(self, result: FrameResult) -> int:
        """Process a new frame's detections. Returns new crossings this frame."""
        self.frame_count += 1
        new_crossings = 0

        if self.line_y is None and result.frame_shape[0] > 0:
            self.line_y = result.frame_shape[0] // 2

        for det in result.detections:
            if det.track_id is None:
                continue

            tid = det.track_id
            center = det.center

            if tid not in self.tracks:
                self.tracks[tid] = TrackRecord(
                    track_id=tid,
                    class_name=det.class_name,
                    first_seen=self.frame_count,
                )

            track = self.tracks[tid]
            track.positions.append(center)
            track.last_seen = self.frame_count

            if self.line_y is not None and not track.crossed and len(track.positions) >= 2:
                prev_y = track.positions[-2][1]
                curr_y = center[1]

                crossed = False
                if self.direction == "down":
                    crossed = prev_y < self.line_y <= curr_y
                elif self.direction == "up":
                    crossed = prev_y > self.line_y >= curr_y
                elif self.direction == "both":
                    crossed = (prev_y < self.line_y <= curr_y) or (
                        prev_y > self.line_y >= curr_y
                    )

                if crossed:
                    track.crossed = True
                    self.crossing_count += 1
                    new_crossings += 1

        return new_crossings

    def draw_line(self, image: np.ndarray, color: tuple = (0, 0, 255)) -> np.ndarray:
        """Draw the counting line on an image."""
        annotated = image.copy()
        if self.line_y is not None:
            h, w = annotated.shape[:2]
            cv2.line(annotated, (0, self.line_y), (w, self.line_y), color, 2)
            cv2.putText(
                annotated,
                f"Count: {self.crossing_count}",
                (10, self.line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated

    def draw_trails(
        self, image: np.ndarray, max_length: int = 30
    ) -> np.ndarray:
        """Draw tracking trails for active objects."""
        annotated = image.copy()
        for track in self.tracks.values():
            if track.last_seen < self.frame_count - 5:
                continue
            pts = track.positions[-max_length:]
            if len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                thickness = max(1, int(3 * alpha))
                cv2.line(
                    annotated, pts[i - 1], pts[i], (0, 255, 0), thickness
                )
        return annotated

    @property
    def active_tracks(self) -> list[TrackRecord]:
        """Get tracks seen in the last 10 frames."""
        cutoff = self.frame_count - 10
        return [t for t in self.tracks.values() if t.last_seen >= cutoff]

    @property
    def class_crossing_counts(self) -> dict[str, int]:
        """Count crossings per class."""
        counts: dict[str, int] = {}
        for track in self.tracks.values():
            if track.crossed:
                counts[track.class_name] = counts.get(track.class_name, 0) + 1
        return counts

    def reset(self) -> None:
        self.tracks.clear()
        self.frame_count = 0
        self.crossing_count = 0
