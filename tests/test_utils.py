"""Tests for utility functions."""

import numpy as np
import pytest

from src.utils import bgr_to_rgb, resize_with_aspect_ratio, create_heatmap


class TestColorConversion:
    def test_bgr_to_rgb(self):
        bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255  # blue channel
        rgb = bgr_to_rgb(bgr)
        assert rgb[:, :, 2].mean() == 255  # now in red channel
        assert rgb[:, :, 0].mean() == 0


class TestResize:
    def test_no_resize_needed(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = resize_with_aspect_ratio(img, 200, 200)
        assert result.shape == (100, 100, 3)

    def test_downscale_width(self):
        img = np.zeros((100, 2000, 3), dtype=np.uint8)
        result = resize_with_aspect_ratio(img, max_width=1000)
        assert result.shape[1] <= 1000
        assert result.shape[0] <= 100  # should scale proportionally

    def test_downscale_height(self):
        img = np.zeros((2000, 100, 3), dtype=np.uint8)
        result = resize_with_aspect_ratio(img, max_height=500)
        assert result.shape[0] <= 500

    def test_aspect_ratio_preserved(self):
        img = np.zeros((400, 800, 3), dtype=np.uint8)
        result = resize_with_aspect_ratio(img, max_width=400, max_height=400)
        ratio_orig = 800 / 400
        ratio_new = result.shape[1] / result.shape[0]
        assert abs(ratio_orig - ratio_new) < 0.1


class TestHeatmap:
    def test_output_shape(self):
        points = [(50, 50), (100, 100)]
        heatmap = create_heatmap(points, (200, 200))
        assert heatmap.shape == (200, 200, 3)

    def test_empty_points(self):
        heatmap = create_heatmap([], (100, 100))
        assert heatmap.shape == (100, 100, 3)
