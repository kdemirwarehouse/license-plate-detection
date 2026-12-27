"""Plate OCR engines. Anything with a matching ``read`` method can be plugged in."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .formats import COUNTRY_CODES, normalize
from .types import OcrResult

EMPTY = OcrResult("", 0.0)


class OcrEngine(Protocol):
    def read(self, plate: np.ndarray) -> OcrResult:
        """Read one BGR plate crop."""
        ...


class NoOcr:
    """Skips reading, for jobs that only need plate positions, such as anonymising."""

    def read(self, plate: np.ndarray) -> OcrResult:
        return EMPTY


class FastPlateOcr:
    """Default engine: a compact transformer trained on plates from 65+ countries.

    It returns empty text for crops that are not plates, which the pipeline uses to
    discard false detections.
    """

    def __init__(self, model: str = "cct-xs-v2-global-model", *, threads: int = 1) -> None:
        import onnxruntime as ort
        from fast_plate_ocr import LicensePlateRecognizer

        # The model is tiny, and idle OCR threads would compete with the detector: with four of
        # them, detection took 2.6 times as long.
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._model = LicensePlateRecognizer(model, sess_options=options)  # type: ignore[arg-type]
        self._rgb = self._model.config.image_color_mode == "rgb"

    def read(self, plate: np.ndarray) -> OcrResult:
        import cv2

        code = cv2.COLOR_BGR2RGB if self._rgb else cv2.COLOR_BGR2GRAY
        prediction = self._model.run(cv2.cvtColor(plate, code), return_confidence=True)[0]
        return to_result(prediction)


def to_result(prediction: Any) -> OcrResult:
    text = normalize(prediction.plate)
    if not text:
        return EMPTY
    # The weakest character decides whether a plate is right, so report that one.
    confidence = float(np.min(prediction.char_probs[: len(text)]))
    return OcrResult(text, confidence, COUNTRY_CODES.get(getattr(prediction, "region", "") or ""))
