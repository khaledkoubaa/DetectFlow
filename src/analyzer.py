"""Analytics and statistics for detection results."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.detector import FrameResult


@dataclass
class SessionStats:
    """Aggregated stats across multiple frames."""

    total_frames: int = 0
    total_detections: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    confidence_values: list[float] = field(default_factory=list)
    inference_times: list[float] = field(default_factory=list)
    detections_per_frame: list[int] = field(default_factory=list)

    @property
    def avg_confidence(self) -> float:
        return float(np.mean(self.confidence_values)) if self.confidence_values else 0.0

    @property
    def avg_inference_ms(self) -> float:
        return float(np.mean(self.inference_times)) if self.inference_times else 0.0

    @property
    def fps(self) -> float:
        if not self.inference_times:
            return 0.0
        avg_ms = np.mean(self.inference_times)
        return 1000.0 / avg_ms if avg_ms > 0 else 0.0

    @property
    def avg_detections_per_frame(self) -> float:
        return float(np.mean(self.detections_per_frame)) if self.detections_per_frame else 0.0


class DetectionAnalyzer:
    """Collects and analyzes detection results over time.

    Feed frame results into the analyzer to build up statistics,
    then query for summary stats, dataframes, and chart-ready data.
    """

    def __init__(self) -> None:
        self._stats = SessionStats()
        self._frame_records: list[dict] = []
        self._detection_records: list[dict] = []

    @property
    def stats(self) -> SessionStats:
        return self._stats

    def add_frame(self, result: FrameResult, frame_idx: int | None = None) -> None:
        """Record detections from a single frame."""
        idx = frame_idx if frame_idx is not None else self._stats.total_frames
        self._stats.total_frames += 1
        self._stats.total_detections += result.count
        self._stats.inference_times.append(result.inference_time_ms)
        self._stats.detections_per_frame.append(result.count)

        self._frame_records.append(
            {
                "frame": idx,
                "detections": result.count,
                "inference_ms": result.inference_time_ms,
            }
        )

        for det in result.detections:
            self._stats.class_counts[det.class_name] = (
                self._stats.class_counts.get(det.class_name, 0) + 1
            )
            self._stats.confidence_values.append(det.confidence)

            self._detection_records.append(
                {
                    "frame": idx,
                    "class": det.class_name,
                    "confidence": det.confidence,
                    "x1": det.bbox[0],
                    "y1": det.bbox[1],
                    "x2": det.bbox[2],
                    "y2": det.bbox[3],
                    "area": det.area,
                    "track_id": det.track_id,
                }
            )

    def get_frame_df(self) -> pd.DataFrame:
        """Per-frame statistics as a DataFrame."""
        if not self._frame_records:
            return pd.DataFrame(columns=["frame", "detections", "inference_ms"])
        return pd.DataFrame(self._frame_records)

    def get_detection_df(self) -> pd.DataFrame:
        """All individual detections as a DataFrame."""
        if not self._detection_records:
            return pd.DataFrame(
                columns=[
                    "frame", "class", "confidence",
                    "x1", "y1", "x2", "y2", "area", "track_id",
                ]
            )
        return pd.DataFrame(self._detection_records)

    def get_class_summary(self) -> pd.DataFrame:
        """Summary stats grouped by object class."""
        df = self.get_detection_df()
        if df.empty:
            return pd.DataFrame(
                columns=["class", "count", "avg_confidence", "avg_area"]
            )
        return (
            df.groupby("class")
            .agg(count=("class", "size"), avg_confidence=("confidence", "mean"), avg_area=("area", "mean"))
            .reset_index()
            .sort_values("count", ascending=False)
        )

    def get_confidence_distribution(self, bins: int = 20) -> dict:
        """Confidence score histogram data."""
        if not self._stats.confidence_values:
            return {"bin_edges": [], "counts": []}
        counts, edges = np.histogram(self._stats.confidence_values, bins=bins, range=(0, 1))
        return {
            "bin_edges": edges.tolist(),
            "counts": counts.tolist(),
        }

    def reset(self) -> None:
        self._stats = SessionStats()
        self._frame_records.clear()
        self._detection_records.clear()
