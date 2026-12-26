"""How reading holds up when the sample photos are made worse in controlled ways.

python benchmarks/robustness.py
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from platelens import PlateReader
from platelens.imaging import decode_image, encode_image, read_image

SAMPLES = Path(__file__).parent.parent / "assets" / "samples"
Effect = Callable[[np.ndarray], np.ndarray]


def reference(image: np.ndarray, side: int = 960) -> np.ndarray:
    """Same long side for every photo, so that an effect is equally strong on each."""
    scale = side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def dark(gain: float, noise: float) -> Effect:
    def apply(image: np.ndarray) -> np.ndarray:
        grain = np.random.default_rng(0).normal(0, noise, image.shape)
        return np.clip(image * gain + grain, 0, 255).astype(np.uint8)

    return apply


def motion(length: int) -> Effect:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1 / length
    return lambda image: cv2.filter2D(image, -1, kernel)


def rotate(degrees: float) -> Effect:
    def apply(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
        return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)

    return apply


def shrink(factor: float) -> Effect:
    return lambda image: cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


EFFECTS: dict[str, Effect] = {
    "Unchanged": lambda image: image,
    "Half the size": shrink(0.5),
    "A third of the size": shrink(1 / 3),
    "Dark (25% light) with noise": dark(0.25, 6),
    "Very dark (10% light) with noise": dark(0.10, 6),
    "Motion blur, 5 px": motion(5),
    "Motion blur, 9 px": motion(9),
    "Rotated 10 degrees": rotate(10),
    "Rotated 20 degrees": rotate(20),
    "JPEG quality 15": lambda image: decode_image(encode_image(image, quality=15)),
}


def main() -> None:
    with (SAMPLES / "labels.csv").open(newline="") as file:
        labels = {row["file"]: row["text"] for row in csv.DictReader(file) if row["text"]}
    photos = {name: reference(read_image(SAMPLES / name)) for name in labels}
    reader = PlateReader(keep_unreadable=False)
    print("| Condition | Read exactly | Read wrongly | Not read |\n| --- | --- | --- | --- |")
    for title, effect in EFFECTS.items():
        exact = wrong = 0
        for name, text in labels.items():
            found = [plate.text for plate in reader.read(effect(photos[name]))]
            exact += text in found
            wrong += bool(found) and text not in found
        print(f"| {title} | {exact} | {wrong} | {len(labels) - exact - wrong} |")


if __name__ == "__main__":
    main()
