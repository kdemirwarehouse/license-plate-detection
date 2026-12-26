"""Plain data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BBox:
    """Pixel box with an exclusive bottom-right corner."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: BBox) -> float:
        width = min(self.x2, other.x2) - max(self.x1, other.x1)
        height = min(self.y2, other.y2) - max(self.y1, other.y1)
        if width <= 0 or height <= 0:
            return 0.0
        overlap = width * height
        return overlap / (self.area + other.area - overlap)

    def expand(self, x_ratio: float, y_ratio: float, width: int, height: int) -> BBox:
        """Grow the box by a share of its own size, clipped to the image."""
        dx, dy = round(self.width * x_ratio), round(self.height * y_ratio)
        return BBox(
            max(0, self.x1 - dx),
            max(0, self.y1 - dy),
            min(width, self.x2 + dx),
            min(height, self.y2 + dy),
        )

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: BBox
    confidence: float


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Raw OCR output. ``text`` is empty when the crop holds no readable plate."""

    text: str
    confidence: float
    country: str | None = None


@dataclass(frozen=True, slots=True)
class Plate:
    """A located plate and what was read from it."""

    bbox: BBox
    detection_confidence: float
    text: str = ""
    raw_text: str = ""
    display: str = ""
    ocr_confidence: float = 0.0
    country: str | None = None
    valid: bool | None = None
    track_id: int | None = None

    @property
    def readable(self) -> bool:
        return bool(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "display": self.display,
            "country": self.country,
            "valid": self.valid,
            "ocr_confidence": round(self.ocr_confidence, 4),
            "detection_confidence": round(self.detection_confidence, 4),
            "bbox": self.bbox.as_list(),
            "track_id": self.track_id,
        }
