"""Plate detectors. Anything with a matching ``detect`` method can be plugged in."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .models import detector_path, thread_count
from .types import BBox, Detection

CONFIDENCE = 0.25
# For models that accept any size. This is the training size of yolo11m: fast, and with the
# 640 px retry it finds the most plates.
IMAGE_SIZE = 480
# Second try for images where the first pass finds nothing, usually because the plate is tiny.
FALLBACK_SIZE = 640


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]:
        """Find plates in a BGR image, best first."""
        ...


def letterbox(image: np.ndarray, size: int, stride: int = 32) -> tuple[np.ndarray, float, int, int]:
    """Resize the long side to ``size`` and pad both sides to a multiple of ``stride``."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = -new_width % stride, -new_height % stride
    left, top = pad_x // 2, pad_y // 2
    padded = cv2.copyMakeBorder(
        resized,
        top,
        pad_y - top,
        left,
        pad_x - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def decode_yolo(
    output: np.ndarray,
    scale: float,
    left: int,
    top: int,
    width: int,
    height: int,
    min_confidence: float,
    max_iou: float,
) -> list[Detection]:
    """Turn a raw ``(4 + classes, anchors)`` YOLO output into plate detections.

    The training set labels plates with two classes that both mean "plate", so classes are
    merged before non-maximum suppression. Otherwise one plate can be reported twice.
    """
    scores = output[4:].max(axis=0)
    keep = scores >= min_confidence
    scores = scores[keep]
    if scores.size == 0:
        return []
    cx, cy, w, h = output[:4, keep]
    x, y = (cx - w / 2 - left) / scale, (cy - h / 2 - top) / scale
    w, h = w / scale, h / scale
    boxes = np.stack([x, y, w, h], axis=1)
    order = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), min_confidence, max_iou)
    detections = []
    for i in np.asarray(order).flatten():
        box = BBox(
            max(0, round(float(x[i]))),
            max(0, round(float(y[i]))),
            min(width, round(float(x[i] + w[i]))),
            min(height, round(float(y[i] + h[i]))),
        )
        if box.area > 0:
            detections.append(Detection(box, float(scores[i])))
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


def decode_end2end(
    output: np.ndarray,
    scale: float,
    left: int,
    top: int,
    width: int,
    height: int,
    min_confidence: float,
) -> list[Detection]:
    """Read ``(batch, x1, y1, x2, y2, class, score)`` rows from a model that has NMS built in."""
    detections = []
    for _, x1, y1, x2, y2, _, score in output.tolist():
        box = BBox(
            max(0, round((x1 - left) / scale)),
            max(0, round((y1 - top) / scale)),
            min(width, round((x2 - left) / scale)),
            min(height, round((y2 - top) / scale)),
        )
        if score >= min_confidence and box.x2 > box.x1 and box.y2 > box.y1:
            detections.append(Detection(box, score))
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


def merge(detections: list[Detection], min_iou: float = 0.3) -> list[Detection]:
    """Join overlapping boxes into one box that encloses them all."""
    merged: list[Detection] = []
    for found in sorted(detections, key=lambda d: d.confidence, reverse=True):
        for i, kept in enumerate(merged):
            if kept.bbox.iou(found.bbox) >= min_iou:
                a, b = kept.bbox, found.bbox
                box = BBox(min(a.x1, b.x1), min(a.y1, b.y1), max(a.x2, b.x2), max(a.y2, b.y2))
                merged[i] = Detection(box, kept.confidence)
                break
        else:
            merged.append(found)
    return merged


class OnnxDetector:
    """YOLO detector on ONNX Runtime. Does not need PyTorch.

    ``image_size`` and ``fallback_size`` apply to models that accept any size. A model exported
    with a fixed size always runs once, at that size.
    """

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        confidence: float = CONFIDENCE,
        iou: float = 0.5,
        image_size: int = IMAGE_SIZE,
        fallback_size: int | None = FALLBACK_SIZE,
        threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = thread_count(threads)
        self._session = ort.InferenceSession(
            str(detector_path(model)), options, providers=ort.get_available_providers()
        )
        source = self._session.get_inputs()[0]
        self._input = source.name
        fixed = source.shape[2]
        if isinstance(fixed, int):
            image_size, fallback_size = fixed, None
        self._stride = fixed if isinstance(fixed, int) else 32
        self.confidence, self.iou = confidence, iou
        self.image_size, self.fallback_size = image_size, fallback_size
        self.always_both = False

    def thorough(self, confidence: float) -> OnnxDetector:
        """Same loaded model with another threshold, searching at both sizes if it has two.

        Finds more plates and more false ones, which is the right trade for anonymising.
        """
        clone = copy(self)
        clone.confidence, clone.always_both = confidence, True
        return clone

    def detect(self, image: np.ndarray) -> list[Detection]:
        if self.always_both and self.fallback_size:
            sizes = (self.image_size, self.fallback_size)
            return merge([found for size in sizes for found in self._detect(image, size)])
        found = self._detect(image, self.image_size)
        if not found and self.fallback_size:
            found = self._detect(image, self.fallback_size)
        return found

    def _detect(self, image: np.ndarray, size: int) -> list[Detection]:
        height, width = image.shape[:2]
        padded, scale, left, top = letterbox(image, size, self._stride)
        tensor = padded[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self._session.run(None, {self._input: tensor})[0]
        if output.ndim == 2:
            return decode_end2end(output, scale, left, top, width, height, self.confidence)
        output = output[0]
        return decode_yolo(output, scale, left, top, width, height, self.confidence, self.iou)


class UltralyticsDetector:
    """Runs a ``.pt`` checkpoint. Needs the ``torch`` extra."""

    def __init__(
        self,
        model: str | Path = "weights/best.pt",
        *,
        confidence: float = CONFIDENCE,
        iou: float = 0.5,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(str(model))
        self.confidence, self.iou, self.image_size = confidence, iou, image_size

    def detect(self, image: np.ndarray) -> list[Detection]:
        result = self._model.predict(
            image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            agnostic_nms=True,
            verbose=False,
        )[0]
        return [
            Detection(BBox(*(round(v) for v in xyxy)), float(score))
            for xyxy, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf, strict=True)
        ]


def load_detector(
    model: str | Path | None = None, *, confidence: float = CONFIDENCE, threads: int = 0
) -> Detector:
    """Load a named model or a file. The file extension decides the backend."""
    path = detector_path(model)
    if path.suffix == ".pt":
        return UltralyticsDetector(path, confidence=confidence)
    return OnnxDetector(path, confidence=confidence, threads=threads)
