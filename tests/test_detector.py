"""Tests for the detection engine."""

import numpy as np
import pytest

from src.detector import Detection, FrameResult


class TestDetection:
    def test_center(self):
        d = Detection(bbox=(10, 20, 30, 40), confidence=0.9, class_id=0, class_name="person")
        assert d.center == (20, 30)

    def test_area(self):
        d = Detection(bbox=(0, 0, 100, 50), confidence=0.8, class_id=1, class_name="car")
        assert d.area == 5000

    def test_track_id_default_none(self):
        d = Detection(bbox=(0, 0, 10, 10), confidence=0.5, class_id=0, class_name="dog")
        assert d.track_id is None


class TestFrameResult:
    def _make_result(self) -> FrameResult:
        return FrameResult(
            detections=[
                Detection(bbox=(0, 0, 50, 50), confidence=0.9, class_id=0, class_name="person"),
                Detection(bbox=(100, 100, 200, 200), confidence=0.6, class_id=0, class_name="person"),
                Detection(bbox=(50, 50, 80, 80), confidence=0.3, class_id=2, class_name="car"),
            ],
            inference_time_ms=15.0,
            frame_shape=(480, 640, 3),
        )

    def test_count(self):
        result = self._make_result()
        assert result.count == 3

    def test_filter_by_confidence(self):
        result = self._make_result()
        high_conf = result.filter_by_confidence(0.5)
        assert len(high_conf) == 2
        assert all(d.confidence >= 0.5 for d in high_conf)

    def test_filter_by_class(self):
        result = self._make_result()
        persons = result.filter_by_class("person")
        assert len(persons) == 2
        cars = result.filter_by_class("car")
        assert len(cars) == 1

    def test_class_counts(self):
        result = self._make_result()
        assert result.class_counts == {"person": 2, "car": 1}

    def test_empty_result(self):
        result = FrameResult()
        assert result.count == 0
        assert result.class_counts == {}
        assert result.filter_by_confidence(0.5) == []
