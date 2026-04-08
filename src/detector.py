"""Object detection engine wrapping YOLOv8."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    """Single detected object."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


@dataclass
class FrameResult:
    """Detection results for a single frame."""

    detections: list[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    frame_shape: tuple[int, int, int] = (0, 0, 0)

    @property
    def count(self) -> int:
        return len(self.detections)

    def filter_by_confidence(self, threshold: float) -> list[Detection]:
        return [d for d in self.detections if d.confidence >= threshold]

    def filter_by_class(self, class_name: str) -> list[Detection]:
        return [d for d in self.detections if d.class_name == class_name]

    @property
    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts


class ObjectDetector:
    """YOLOv8 object detection wrapper.

    Supports detection on images, video frames, and batch processing.
    Uses YOLOv8n by default for fast inference; swap to larger variants
    (yolov8s, yolov8m, yolov8l, yolov8x) for higher accuracy.
    """

    COLORS = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
        (0, 128, 255),
        (128, 255, 0),
    ]

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "",
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device
        self.class_names: dict[int, str] = self.model.names

    def detect(self, image: np.ndarray, track: bool = False) -> FrameResult:
        """Run detection on a single image/frame.

        Args:
            image: BGR image as numpy array.
            track: If True, enable object tracking across frames.

        Returns:
            FrameResult with all detections.
        """
        if track:
            results = self.model.track(
                image,
                conf=self.confidence,
                iou=self.iou_threshold,
                device=self.device or None,
                persist=True,
                verbose=False,
            )
        else:
            results = self.model(
                image,
                conf=self.confidence,
                iou=self.iou_threshold,
                device=self.device or None,
                verbose=False,
            )

        result = results[0]
        detections: list[Detection] = []

        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            track_ids = (
                result.boxes.id.cpu().numpy().astype(int)
                if result.boxes.id is not None
                else [None] * len(boxes)
            )

            for bbox, conf, cls_id, trk_id in zip(
                boxes, confidences, class_ids, track_ids
            ):
                detections.append(
                    Detection(
                        bbox=tuple(bbox),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        class_name=self.class_names[int(cls_id)],
                        track_id=int(trk_id) if trk_id is not None else None,
                    )
                )

        return FrameResult(
            detections=detections,
            inference_time_ms=result.speed.get("inference", 0.0),
            frame_shape=image.shape,
        )

    def detect_image_file(self, path: str | Path) -> FrameResult:
        """Run detection on an image file."""
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return self.detect(image)

    def draw_detections(
        self, image: np.ndarray, result: FrameResult, line_width: int = 2
    ) -> np.ndarray:
        """Draw bounding boxes and labels on an image.

        Returns a copy with annotations drawn.
        """
        annotated = image.copy()

        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            color = self.COLORS[det.class_id % len(self.COLORS)]

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)

            label = f"{det.class_name} {det.confidence:.0%}"
            if det.track_id is not None:
                label = f"#{det.track_id} {label}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(
                annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return annotated
