"""PlateLens: license plate detection and recognition for images and video."""

from .detector import Detector, OnnxDetector, UltralyticsDetector
from .ocr import FastPlateOcr, OcrEngine
from .overlay import draw_plates
from .pipeline import PlateReader
from .privacy import anonymize, pseudonym
from .types import BBox, Detection, OcrResult, Plate
from .video import PlateTracker, process_video

__version__ = "1.0.1"

__all__ = [
    "BBox",
    "Detection",
    "Detector",
    "FastPlateOcr",
    "OcrEngine",
    "OcrResult",
    "OnnxDetector",
    "Plate",
    "PlateReader",
    "PlateTracker",
    "UltralyticsDetector",
    "anonymize",
    "draw_plates",
    "process_video",
    "pseudonym",
]
