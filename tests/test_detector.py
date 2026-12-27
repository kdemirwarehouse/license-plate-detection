import numpy as np
import pytest

from platelens.detector import OnnxDetector, decode_end2end, decode_yolo, letterbox, merge
from platelens.types import BBox, Detection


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


def test_decode_end2end_maps_filters_and_sorts():
    rows = np.array(
        [
            [0, 80, 50, 120, 60, 0, 0.6],
            [0, -5, 50, 20, 60, 0, 0.9],
            [0, 80, 50, 120, 60, 0, 0.1],
            [0, 700, 50, 720, 60, 0, 0.9],
        ],
        dtype=np.float32,
    )
    found = decode_end2end(rows, 0.5, 0, 5, 960, 300, 0.25)
    assert [d.bbox for d in found] == [BBox(0, 90, 40, 110), BBox(160, 90, 240, 110)]


def test_fallback_runs_only_when_nothing_is_found(image):
    detector = object.__new__(OnnxDetector)
    detector.image_size, detector.fallback_size = 480, 640
    detector.always_both = False
    sizes = []
    detector._detect = lambda _, size: sizes.append(size) or (["hit"] if size == 640 else [])
    assert detector.detect(image) == ["hit"]
    assert sizes == [480, 640]


def test_thorough_search_joins_both_sizes_and_leaves_the_original_alone(image):
    detector = object.__new__(OnnxDetector)
    detector.image_size, detector.fallback_size = 480, 640
    detector.confidence, detector.always_both = 0.25, False
    found = {
        480: [Detection(BBox(10, 10, 50, 20), 0.9)],
        640: [Detection(BBox(12, 9, 54, 21), 0.5), Detection(BBox(100, 10, 140, 20), 0.2)],
    }
    detector._detect = lambda _, size: found[size]
    thorough = detector.thorough(0.1)
    assert [d.bbox for d in thorough.detect(image)] == [
        BBox(10, 9, 54, 21),
        BBox(100, 10, 140, 20),
    ]
    assert thorough.confidence == 0.1
    assert detector.detect(image) == found[480]


def test_merge_keeps_separate_plates_apart():
    apart = [Detection(BBox(0, 0, 10, 10), 0.9), Detection(BBox(20, 0, 30, 10), 0.8)]
    assert merge(apart) == apart
