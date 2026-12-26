"""Image reading and writing that also works with non-ASCII paths on Windows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .types import BBox

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


class ImageError(ValueError):
    """The input could not be decoded as an image."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode bytes to a BGR array, applying the EXIF orientation."""
    if not data:
        raise ImageError("empty image data")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageError("unsupported or corrupt image")
    return image


def read_image(path: str | Path) -> np.ndarray:
    try:
        return decode_image(Path(path).read_bytes())
    except ImageError as error:
        raise ImageError(f"{path}: {error}") from None


def encode_image(image: np.ndarray, suffix: str = ".jpg", quality: int = 92) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix in {".jpg", ".jpeg"} else []
    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        raise ImageError(f"cannot encode image as {suffix}")
    return buffer.tobytes()


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_image(image, path.suffix.lower() or ".jpg"))


def crop(image: np.ndarray, box: BBox) -> np.ndarray:
    return image[box.y1 : box.y2, box.x1 : box.x2]
