from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import FakeDetector, FakeOcr

from platelens.imaging import ImageError, read_image, write_image
from platelens.ocr import to_result
from platelens.overlay import draw_plates
from platelens.pipeline import PlateReader
from platelens.privacy import anonymize, pseudonym
from platelens.types import BBox, OcrResult


def test_reads_and_formats_every_plate(image):
    ocr = FakeOcr(OcrResult("34KLC617", 0.98, "TR"), OcrResult("AB562KQ", 0.9, "F"))
    reader = PlateReader(FakeDetector((10, 10, 110, 40), (100, 100, 200, 130)), ocr)
    plates = reader.read(image)
    assert [p.display for p in plates] == ["34 KLC 617", "AB-562-KQ"]
    assert ocr.crops[0][:2] == (34, 106)  # the crop is a little larger than the box


@pytest.mark.parametrize("result", [OcrResult("", 0.0), OcrResult("34KLC617", 0.2, "TR")])
def test_empty_or_doubtful_text_is_unreadable(image, result):
    detector = FakeDetector((10, 10, 110, 40))
    (plate,) = PlateReader(detector, FakeOcr(result)).read(image)
    assert not plate.readable
    assert PlateReader(detector, FakeOcr(result), keep_unreadable=False).read(image) == []


def test_repaired_text_keeps_the_raw_reading(image):
    ocr = FakeOcr(OcrResult("O6DM4084", 0.8, "TR"))
    (plate,) = PlateReader(FakeDetector((10, 10, 110, 40)), ocr).read(image)
    assert (plate.text, plate.raw_text) == ("06DM4084", "O6DM4084")


def test_ocr_confidence_is_the_weakest_character():
    prediction = SimpleNamespace(
        plate="34AB", char_probs=[0.9, 0.8, 0.4, 0.9, 0.1], region="Turkey"
    )
    assert to_result(prediction) == OcrResult("34AB", 0.4, "TR")


def test_unicode_paths_round_trip(tmp_path, image):
    path = tmp_path / "görüntü ş.png"
    write_image(path, image)
    assert np.array_equal(read_image(path), image)


def test_corrupt_image_is_reported(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ImageError, match=r"broken\.jpg"):
        read_image(path)


@pytest.mark.parametrize("box", [(100, 100, 200, 130), (0, 0, 60, 20), (300, 220, 320, 240)])
def test_overlay_draws_without_touching_the_input(image, box, reader):
    before = image.copy()
    plates = PlateReader(FakeDetector(box), reader.ocr).read(image)
    drawn = draw_plates(image, plates)
    assert drawn.shape == image.shape
    assert not np.array_equal(drawn, image)
    assert np.array_equal(before, image)


def test_anonymize_removes_the_detail_only_inside_the_box():
    image = np.full((100, 300, 3), 255, np.uint8)
    cv2.putText(image, "34 KLC 617", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
    hidden = anonymize(image, [BBox(45, 30, 240, 70)])
    edges = cv2.Laplacian(hidden[30:70, 45:240], cv2.CV_64F)
    assert np.abs(edges).max() < 20
    assert np.array_equal(hidden[:, 280:], image[:, 280:])


def test_pseudonym_is_stable_keyed_and_ignores_formatting():
    key, other = b"k" * 16, b"o" * 16
    assert pseudonym("34 KLC 617", key) == pseudonym("34klc617", key)
    assert pseudonym("34KLC617", key) != pseudonym("34KLC617", other)
    with pytest.raises(ValueError, match="16 bytes"):
        pseudonym("34KLC617", b"short")
