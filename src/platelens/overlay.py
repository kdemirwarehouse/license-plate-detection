"""Draws results as small EU-style plates: blue country band, white body, black text."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import as_file, files

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .types import BBox, Plate

# RGB. The web interface uses the same values.
BAND = (0, 51, 153)
BODY = (247, 247, 242)
INK = (17, 19, 21)
SIGNAL = (255, 180, 0)
MUTED = (150, 158, 166)


@lru_cache(maxsize=32)
def _font(size: int) -> ImageFont.FreeTypeFont:
    with as_file(files("platelens") / "fonts" / "BarlowCondensed-SemiBold.ttf") as path:
        return ImageFont.truetype(str(path), size)


def draw_plates(image: np.ndarray, plates: Iterable[Plate]) -> np.ndarray:
    """Return a copy of a BGR image with every plate marked and labelled."""
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    unit = max(1, round(min(canvas.size) / 360))
    for plate in sorted(plates, key=lambda p: p.readable):  # readable labels end up on top
        _brackets(draw, plate.bbox, SIGNAL if plate.readable else MUTED, unit)
        if plate.readable:
            _label(draw, plate, canvas.size, unit)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def _brackets(draw: ImageDraw.ImageDraw, box: BBox, color: tuple, unit: int) -> None:
    """Corner brackets keep the plate itself visible, unlike a full rectangle."""
    gap, width = 2 * unit, max(2, unit)
    x1, y1, x2, y2 = box.x1 - gap, box.y1 - gap, box.x2 + gap, box.y2 + gap
    arm = max(4 * unit, min(box.width, box.height) // 3)
    for x, dx in ((x1, arm), (x2, -arm)):
        for y, dy in ((y1, arm), (y2, -arm)):
            draw.line([(x + dx, y), (x, y), (x, y + dy)], fill=color, width=width, joint="curve")


def _label(draw: ImageDraw.ImageDraw, plate: Plate, size: tuple[int, int], unit: int) -> None:
    height = max(18, min(20 * unit, max(16 * unit, plate.bbox.height)))
    font, small = _font(round(height * 0.86)), _font(max(8, round(height * 0.46)))
    band = 0
    if plate.country:
        band = max(round(height * 0.62), round(small.getlength(plate.country) + height * 0.3))
    pad = round(height * 0.24)
    width = band + round(font.getlength(plate.display)) + 2 * pad

    center = (plate.bbox.x1 + plate.bbox.x2) // 2
    x = min(max(0, center - width // 2), max(0, size[0] - width))
    y = plate.bbox.y1 - height - 6 * unit
    if y < 0:
        y = min(plate.bbox.y2 + 6 * unit, size[1] - height)

    radius = max(2, height // 7)
    frame = (x, y, x + width, y + height)
    draw.rounded_rectangle(frame, radius, fill=BODY)
    if plate.country:
        draw.rounded_rectangle(
            (x, y, x + band, y + height), radius, fill=BAND, corners=(True, False, False, True)
        )
        draw.text(
            (x + band / 2, y + height * 0.72), plate.country, font=small, fill=BODY, anchor="mm"
        )
    draw.rounded_rectangle(frame, radius, outline=INK, width=max(1, unit // 2))
    middle = (x + band + (width - band) / 2, y + height / 2)
    draw.text(middle, plate.display, font=font, fill=INK, anchor="mm")
