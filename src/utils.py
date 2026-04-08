"""Utility functions for image/video I/O and processing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image


def load_image(source: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    """Load an image from various sources into BGR numpy array."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, Image.Image):
        rgb = np.array(source)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    path = str(source)
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB for display."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_with_aspect_ratio(
    image: np.ndarray, max_width: int = 1280, max_height: int = 720
) -> np.ndarray:
    """Resize image while maintaining aspect ratio."""
    h, w = image.shape[:2]
    if w <= max_width and h <= max_height:
        return image

    scale = min(max_width / w, max_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def iter_video_frames(
    video_path: str | Path, skip: int = 0
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) tuples from a video file.

    Args:
        video_path: Path to video file.
        skip: Process every Nth frame (0 = every frame).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if skip <= 0 or idx % (skip + 1) == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def get_video_info(video_path: str | Path) -> dict:
    """Get video metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    info["duration_s"] = info["frame_count"] / info["fps"] if info["fps"] > 0 else 0
    cap.release()
    return info


def create_heatmap(
    detections_xy: list[tuple[int, int]],
    frame_shape: tuple[int, int],
    radius: int = 30,
) -> np.ndarray:
    """Generate a detection heatmap from center points.

    Returns a colored heatmap overlay (BGR) the same size as frame_shape.
    """
    h, w = frame_shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for x, y in detections_xy:
        cv2.circle(heat, (x, y), radius, 1.0, -1)

    if heat.max() > 0:
        heat = heat / heat.max()

    heat_u8 = (heat * 255).astype(np.uint8)
    return cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
