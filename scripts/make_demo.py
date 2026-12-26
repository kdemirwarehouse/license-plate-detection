"""Render the README animation. Every reading comes from running the real models.

python scripts/make_demo.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from platelens import Plate, PlateReader, anonymize, draw_plates
from platelens.imaging import read_image

ROOT = Path(__file__).parent.parent
SCENES = ["tr-34klc617.png", "fr-ab562kq.png", "us-t742981c.png", "tr-34bzy512.png"]
SIZE = (560, 368)
FPS = 12
SIGNAL = (0, 180, 255)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def view(image: np.ndarray, plate: Plate, zoom: float) -> np.ndarray:
    """Camera view that moves from the whole photo towards the plate."""
    height, width = image.shape[:2]
    ratio = SIZE[0] / SIZE[1]
    full_w = min(width, height * ratio)
    w = full_w * (1 - 0.55 * zoom)
    h = w / ratio
    box = plate.bbox
    cx = width / 2 * (1 - zoom) + (box.x1 + box.x2) / 2 * zoom
    cy = height / 2 * (1 - zoom) + (box.y1 + box.y2) / 2 * zoom
    x, y = min(max(0, cx - w / 2), width - w), min(max(0, cy - h / 2), height - h)
    matrix = np.array([[SIZE[0] / w, 0, -x * SIZE[0] / w], [0, SIZE[1] / h, -y * SIZE[1] / h]])
    return cv2.warpAffine(image, matrix, SIZE, flags=cv2.INTER_AREA)


def scan(frame: np.ndarray, t: float) -> np.ndarray:
    """A light bar that sweeps the photo while the detector runs."""
    y = int(t * (SIZE[1] - 1))
    glow = frame.copy()
    cv2.rectangle(glow, (0, max(0, y - 36)), (SIZE[0], y), SIGNAL, -1)
    frame = cv2.addWeighted(glow, 0.18, frame, 0.82, 0)
    cv2.line(frame, (0, y), (SIZE[0], y), SIGNAL, 2)
    return frame


def scene(reader: PlateReader, name: str, hide: bool) -> list[np.ndarray]:
    image = read_image(ROOT / "assets" / "samples" / name)
    plates = [plate for plate in reader.read(image) if plate.readable]
    marked = draw_plates(image, plates)
    frames = [scan(view(image, plates[0], 0), i / 7) for i in range(8)]
    frames += [view(marked, plates[0], ease(i / 9)) for i in range(10)]
    frames += [frames[-1]] * 9
    if hide:
        hidden = anonymize(image, [plate.bbox for plate in plates])
        frames += [view(hidden, plates[0], 1)] * 14
    return frames


def main() -> None:
    reader = PlateReader()
    images: list[Image.Image] = []
    for name in SCENES:
        frames = scene(reader, name, hide=name == SCENES[-1])
        shots = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
        # One palette per scene: accurate colours without flicker between frames.
        sheet = Image.new("RGB", (SIZE[0], SIZE[1] * 2))
        sheet.paste(shots[4], (0, 0))
        sheet.paste(shots[20], (0, SIZE[1]))
        palette = sheet.quantize(255)
        images += [shot.quantize(palette=palette, dither=Image.Dither.NONE) for shot in shots]
    target = ROOT / "docs" / "media" / "demo.gif"
    images[0].save(
        target, save_all=True, append_images=images[1:], duration=1000 // FPS, loop=0, optimize=True
    )
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB, {len(images)} frames")


if __name__ == "__main__":
    main()
