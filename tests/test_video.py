import cv2
import numpy as np
import pytest
from conftest import FakeDetector, FakeOcr

from platelens.overlay import draw_plates
from platelens.pipeline import PlateReader
from platelens.types import BBox, OcrResult, Plate
from platelens.video import PlateTracker, process_video


def plate(text, confidence=0.9, x=0, valid=True):
    return Plate(BBox(x, 0, x + 100, 30), 0.9, text, text, text, confidence, "TR", valid)


def test_votes_outweigh_one_bad_frame():
    tracker = PlateTracker()
    for frame, text in enumerate(["34KLC617", "34KLC617", "34KLC817"]):
        (shown,) = tracker.update([plate(text, x=frame * 5)], frame)
    assert shown.text == "34KLC617"
    assert len(tracker.tracks) == 1


def test_invalid_readings_count_for_less():
    tracker = PlateTracker()
    tracker.update([plate("3AKLC617", 0.95, valid=False)], 0)
    (shown,) = tracker.update([plate("34KLC617", 0.6)], 1)
    assert shown.text == "34KLC617"


def test_separate_plates_and_long_gaps_get_new_tracks():
    tracker = PlateTracker(max_gap=5)
    tracker.update([plate("34KLC617"), plate("06DM4084", x=200)], 0)
    tracker.update([plate("34KLC617")], 20)
    assert [track.id for track in tracker.tracks] == [1, 2, 3]


def test_summary_skips_single_frame_noise():
    tracker = PlateTracker()
    tracker.update([plate("34KLC617"), plate("NOISE1", x=300)], 0)
    tracker.update([plate("34KLC617")], 25)
    assert tracker.summary(25) == []
    tracker.update([plate("34KLC617")], 30)
    (row,) = tracker.summary(25)
    assert (row["text"], row["first_seen"], row["last_seen"]) == ("34KLC617", 1.0, 1.2)


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(10):
        writer.write(np.full((240, 320, 3), 90, np.uint8))
    writer.release()
    return path


def test_process_video_writes_every_frame(clip, tmp_path):
    ocr = FakeOcr(OcrResult("34KLC617", 0.98, "TR"))
    reader = PlateReader(FakeDetector((100, 100, 200, 130)), ocr)
    output = tmp_path / "out" / "clip.mp4"
    (row,) = process_video(reader, clip, output, every=2, render=draw_plates)
    assert row["frames"] == len(ocr.crops) == 5
    capture = cv2.VideoCapture(str(output))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 10
    capture.release()


def test_bad_video_input(tmp_path, reader):
    with pytest.raises(ValueError, match="cannot open"):
        process_video(reader, tmp_path / "missing.mp4")
    with pytest.raises(ValueError, match="at least 1"):
        process_video(reader, tmp_path / "missing.mp4", every=0)
