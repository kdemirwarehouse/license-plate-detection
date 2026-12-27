"""The image pipeline: detect, crop, read, validate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .detector import Detector, load_detector
from .formats import format_plate
from .imaging import crop, read_image
from .ocr import FastPlateOcr, OcrEngine
from .types import Detection, Plate

# Tight YOLO boxes clip the first and last character, so read slightly more than the box.
CROP_MARGIN = (0.03, 0.08)
# Below this, the weakest character is more likely wrong than right, so no text is reported.
MIN_OCR_CONFIDENCE = 0.5


class PlateReader:
    """Find and read every plate in an image.

    >>> reader = PlateReader()
    >>> [plate.display for plate in reader.read("car.jpg")]
    ['34 KLC 617']
    """

    def __init__(
        self,
        detector: Detector | None = None,
        ocr: OcrEngine | None = None,
        *,
        min_ocr_confidence: float = MIN_OCR_CONFIDENCE,
        keep_unreadable: bool = True,
        threads: int = 0,
    ) -> None:
        self.detector = detector or load_detector(threads=threads)
        self.ocr = ocr or FastPlateOcr()
        self.min_ocr_confidence = min_ocr_confidence
        self.keep_unreadable = keep_unreadable

    def read(self, image: np.ndarray | str | Path) -> list[Plate]:
        """Return the plates in an image, most confident detection first."""
        if not isinstance(image, np.ndarray):
            image = read_image(image)
        plates = [self.read_detection(image, found) for found in self.detector.detect(image)]
        return [plate for plate in plates if plate.readable or self.keep_unreadable]

    def read_detection(self, image: np.ndarray, found: Detection) -> Plate:
        height, width = image.shape[:2]
        result = self.ocr.read(crop(image, found.bbox.expand(*CROP_MARGIN, width, height)))
        if not result.text or result.confidence < self.min_ocr_confidence:
            return Plate(found.bbox, found.confidence, ocr_confidence=result.confidence)
        formatted = format_plate(result.text, result.country)
        return Plate(
            bbox=found.bbox,
            detection_confidence=found.confidence,
            text=formatted.text,
            raw_text=result.text,
            display=formatted.display,
            ocr_confidence=result.confidence,
            country=result.country,
            valid=formatted.valid,
        )
