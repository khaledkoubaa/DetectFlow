"""Tests for the analytics engine."""

import pytest

from src.analyzer import DetectionAnalyzer
from src.detector import Detection, FrameResult


def _frame(n_persons: int, n_cars: int, conf: float = 0.8) -> FrameResult:
    dets = []
    for i in range(n_persons):
        dets.append(Detection(
            bbox=(i * 50, 0, i * 50 + 40, 40),
            confidence=conf,
            class_id=0,
            class_name="person",
        ))
    for i in range(n_cars):
        dets.append(Detection(
            bbox=(i * 100, 100, i * 100 + 80, 160),
            confidence=conf - 0.1,
            class_id=2,
            class_name="car",
        ))
    return FrameResult(detections=dets, inference_time_ms=20.0, frame_shape=(480, 640, 3))


class TestAnalyzer:
    def test_add_frame(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(2, 1))
        assert a.stats.total_frames == 1
        assert a.stats.total_detections == 3

    def test_multiple_frames(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(3, 0))
        a.add_frame(_frame(1, 2))
        assert a.stats.total_frames == 2
        assert a.stats.total_detections == 6
        assert a.stats.class_counts == {"person": 4, "car": 2}

    def test_avg_confidence(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(2, 0, conf=0.9))
        assert 0.89 < a.stats.avg_confidence < 0.91

    def test_class_summary(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(2, 1))
        summary = a.get_class_summary()
        assert len(summary) == 2
        assert summary.iloc[0]["class"] == "person"

    def test_frame_df(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(1, 1))
        a.add_frame(_frame(0, 0))
        df = a.get_frame_df()
        assert len(df) == 2
        assert df.iloc[0]["detections"] == 2
        assert df.iloc[1]["detections"] == 0

    def test_confidence_distribution(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(5, 5))
        hist = a.get_confidence_distribution()
        assert sum(hist["counts"]) == 10

    def test_reset(self):
        a = DetectionAnalyzer()
        a.add_frame(_frame(3, 3))
        a.reset()
        assert a.stats.total_frames == 0
        assert a.stats.total_detections == 0

    def test_empty_analyzer(self):
        a = DetectionAnalyzer()
        assert a.stats.avg_confidence == 0.0
        assert a.stats.fps == 0.0
        assert a.get_class_summary().empty
