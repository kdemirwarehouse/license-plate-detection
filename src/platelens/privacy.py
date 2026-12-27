"""Irreversible plate anonymisation and keyed pseudonyms.

A plate identifies a person, so it is personal data under GDPR and Turkey's KVKK. Blurring
can sometimes be undone, so the plate is first reduced to a few flat blocks.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable

import cv2
import numpy as np

from .formats import normalize
from .types import BBox

_BLOCKS = (6, 2)
MIN_KEY_BYTES = 16
# A missed plate is a leak and a blurred bumper is not, so look harder than when reading.
PRIVACY_CONFIDENCE = 0.05


def anonymize(image: np.ndarray, boxes: Iterable[BBox], margin: float = 0.12) -> np.ndarray:
    """Return a copy of the image in which every box is unreadable."""
    output = image.copy()
    height, width = image.shape[:2]
    for box in boxes:
        box = box.expand(margin, margin, width, height)
        if box.area == 0:
            continue
        region = output[box.y1 : box.y2, box.x1 : box.x2]
        blocks = cv2.resize(region, _BLOCKS, interpolation=cv2.INTER_AREA)
        smooth = cv2.resize(blocks, (box.width, box.height), interpolation=cv2.INTER_LINEAR)
        output[box.y1 : box.y2, box.x1 : box.x2] = smooth
    return output


def pseudonym(text: str, key: bytes) -> str:
    """Stable ID for counting vehicles without storing plates.

    Keyed, because plain hashes of plates are reversed quickly by trying every plate.
    """
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(f"the key must be at least {MIN_KEY_BYTES} bytes")
    return hmac.new(key, normalize(text).encode(), hashlib.sha256).hexdigest()[:16]
