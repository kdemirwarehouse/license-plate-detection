import numpy as np
import pytest

from platelens.detector import OnnxDetector, decode_yolo, letterbox
from platelens.types import BBox


def test_letterbox_pads_to_stride_and_keeps_aspect_ratio():
    padded, scale, left, top = letterbox(np.zeros((300, 960, 3), np.uint8), 480)
    assert padded.shape == (160, 480, 3)
    assert scale == 0.5
    assert (left, top) == (0, 5)


def output(*rows):
    return np.array(rows, dtype=np.float32).T


def decode(raw, **changes):
    options = {"scale": 0.5, "left": 0, "top": 5, "width": 960, "height": 300} | changes
    return decode_yolo(raw, **options, min_confidence=0.25, max_iou=0.5)


def test_decode_maps_boxes_back_to_the_original_image():
    (found,) = decode(output([100, 55, 40, 10, 0.1, 0.8]))
    assert found.bbox == BBox(160, 90, 240, 110)
    assert found.confidence == pytest.approx(0.8)


def test_decode_merges_the_two_plate_classes():
    raw = output([100, 55, 40, 10, 0.7, 0.0], [101, 55, 40, 10, 0.0, 0.8])
    assert len(decode(raw)) == 1


def test_decode_drops_weak_boxes_and_clips_to_the_image():
    assert decode(output([100, 55, 40, 10, 0.1, 0.2])) == []
    (found,) = decode(output([0, 55, 40, 10, 0.9, 0.0]))
    assert found.bbox.x1 == 0


def test_fallback_runs_only_when_nothing_is_found(image):
    detector = object.__new__(OnnxDetector)
    detector.image_size, detector.fallback_size, detector.confidence = 480, 640, 0.25
    sizes = []
    detector._detect = lambda _, size: sizes.append(size) or (["hit"] if size == 640 else [])
    assert detector.detect(image) == ["hit"]
    assert sizes == [480, 640]


def test_with_confidence_leaves_the_original_alone():
    detector = object.__new__(OnnxDetector)
    detector.confidence = 0.25
    assert detector.with_confidence(0.1).confidence == 0.1
    assert detector.confidence == 0.25
