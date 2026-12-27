"""Detection precision, recall and AP@0.5 on a YOLO-format split.

    python benchmarks/detection.py path/to/test --readable

The folder must hold ``images/`` and ``labels/``. Polygon labels are reduced to their boxes,
and both dataset classes count as "plate". For a meaningful AP, pass ``--min-confidence 0.01``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from platelens.detector import OnnxDetector
from platelens.imaging import read_image
from platelens.pipeline import PlateReader
from platelens.types import BBox


def load_labels(path: Path, width: int, height: int) -> list[BBox]:
    boxes = []
    for line in path.read_text().splitlines():
        values = [float(v) for v in line.split()[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        boxes.append(
            BBox(round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height))
        )
    return boxes


def match(detections: list, truth: list[BBox]) -> list[tuple[float, bool]]:
    """Greedy matching at IoU 0.5, most confident first."""
    free, scored = list(truth), []
    for found in detections:
        best = max(free, key=found.bbox.iou, default=None)
        hit = best is not None and found.bbox.iou(best) >= 0.5
        if hit:
            free.remove(best)
        scored.append((found.confidence, hit))
    return scored


def summarize(scored: list[tuple[float, bool]], total: int, threshold: float) -> dict:
    scored = sorted(scored, reverse=True)
    hits = np.cumsum([hit for _, hit in scored])
    recall = hits / total
    precision = hits / np.arange(1, len(scored) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap50 = float(np.sum(np.diff(recall, prepend=0.0) * envelope))
    kept = [hit for confidence, hit in scored if confidence >= threshold]
    return {
        "precision": round(sum(kept) / max(1, len(kept)), 4),
        "recall": round(sum(kept) / total, 4),
        "ap50": round(ap50, 4),
        "plates": total,
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", type=Path)
    parser.add_argument("--model", help="model name or file")
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument(
        "--fallback", type=int, default=640, help="second size when nothing is found"
    )
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument(
        "--readable", action="store_true", help="count only boxes from which text was read"
    )
    parser.add_argument("--part", type=int, default=0, help="run one of --parts slices")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    detector = OnnxDetector(
        args.model,
        confidence=args.min_confidence,
        image_size=args.size,
        fallback_size=args.fallback,
        threads=args.threads,
    )
    reader = PlateReader(detector) if args.readable else None
    scored: list[tuple[float, bool]] = []
    total = 0
    images = sorted((args.split / "images").iterdir())[args.part :: args.parts]
    for path in images:
        image = read_image(path)
        height, width = image.shape[:2]
        truth = load_labels(args.split / "labels" / f"{path.stem}.txt", width, height)
        total += len(truth)
        detections = detector.detect(image)
        if reader:
            detections = [d for d in detections if reader.read_detection(image, d).readable]
        scored += match(detections, truth)
    report = {
        "images": len(images),
        "size": detector.image_size,
        "fallback": detector.fallback_size,
        "readable": args.readable,
    }
    print(json.dumps(report | summarize(scored, total, args.threshold)))


if __name__ == "__main__":
    main()
