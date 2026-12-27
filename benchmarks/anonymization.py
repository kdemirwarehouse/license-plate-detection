"""How many labelled plates anonymising hides, on a YOLO-format split.

python benchmarks/anonymization.py path/to/test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from detection import load_labels

from platelens.detector import OnnxDetector
from platelens.imaging import read_image
from platelens.privacy import PRIVACY_CONFIDENCE, anonymize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", type=Path)
    parser.add_argument("--model", help="model name or file")
    args = parser.parse_args()

    detector = OnnxDetector(args.model).thorough(PRIVACY_CONFIDENCE)
    covered: list[float] = []
    changed: list[float] = []
    images = sorted((args.split / "images").iterdir())
    for path in images:
        image = read_image(path)
        height, width = image.shape[:2]
        # Anonymise a mask through the real code path, so margins and clipping are included.
        boxes = [found.bbox for found in detector.detect(image)]
        ramp = np.random.default_rng(0).integers(0, 255, image.shape, dtype=np.uint8)
        touched = (anonymize(ramp, boxes) != ramp).any(axis=2)
        changed.append(float(touched.mean()))
        for box in load_labels(args.split / "labels" / f"{path.stem}.txt", width, height):
            covered.append(float(touched[box.y1 : box.y2, box.x1 : box.x2].mean()))
    shares = np.array(covered)
    print(
        json.dumps(
            {
                "images": len(images),
                "plates": len(shares),
                "hidden": int((shares >= 0.9).sum()),
                "partly_hidden": int(((shares >= 0.1) & (shares < 0.9)).sum()),
                "missed": int((shares < 0.1).sum()),
                "median_share_of_photo_changed": round(float(np.median(changed)), 4),
                "worst_share_of_photo_changed": round(float(np.max(changed)), 4),
            }
        )
    )


if __name__ == "__main__":
    main()
