"""Command line interface."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import __version__
from .imaging import IMAGE_SUFFIXES, VIDEO_SUFFIXES, ImageError, read_image, write_image
from .models import ModelError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="platelens", description="Read license plates from images and video."
    )
    parser.add_argument("--version", action="version", version=f"platelens {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    read = commands.add_parser("read", help="read the plates in images, folders or videos")
    read.add_argument("source", type=Path, nargs="+")
    read.add_argument("-o", "--output", type=Path, help="folder for annotated copies")
    read.add_argument("--format", choices=["table", "json", "csv"], default="table")

    blur = commands.add_parser("anonymize", help="make every plate unreadable")
    blur.add_argument("source", type=Path, nargs="+")
    blur.add_argument("-o", "--output", type=Path, required=True, help="folder for the copies")

    for command in (read, blur):
        command.add_argument(
            "--model", help="yolo-v9-t-640 (default), yolo11m or your own .onnx/.pt file"
        )
        command.add_argument(
            "--confidence", type=float, help="default: 0.25 to read, 0.05 to anonymize"
        )
        command.add_argument("--every", type=int, default=1, help="analyse each N-th video frame")
        command.add_argument("--threads", type=int, default=0, help="CPU threads (0 = automatic)")

    serve = commands.add_parser("serve", help="start the web interface and REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def expand(sources: list[Path]) -> Iterator[Path]:
    for source in sources:
        if source.is_dir():
            suffixes = IMAGE_SUFFIXES | VIDEO_SUFFIXES
            yield from sorted(p for p in source.iterdir() if p.suffix.lower() in suffixes)
        else:
            yield source


def run_files(args: argparse.Namespace) -> int:
    from .detector import CONFIDENCE, OnnxDetector, load_detector
    from .ocr import NoOcr
    from .overlay import draw_plates
    from .pipeline import PlateReader
    from .privacy import PRIVACY_CONFIDENCE, anonymize
    from .video import process_video

    hide = args.command == "anonymize"
    confidence = args.confidence
    if confidence is None:
        confidence = PRIVACY_CONFIDENCE if hide else CONFIDENCE
    detector = load_detector(args.model, confidence=confidence, threads=args.threads)
    if hide and isinstance(detector, OnnxDetector):
        detector = detector.thorough(confidence)
    reader = PlateReader(
        detector,
        NoOcr() if hide else None,
        threads=args.threads,
    )

    def render(image: Any, plates: Any) -> Any:
        return anonymize(image, [p.bbox for p in plates]) if hide else draw_plates(image, plates)

    rows: list[dict[str, Any]] = []
    failed = False
    for path in expand(args.source):
        target = args.output / path.name if args.output else None
        if target and target.resolve() == path.resolve():
            print(f"error: {path}: output would overwrite the input", file=sys.stderr)
            failed = True
            continue
        try:
            if path.suffix.lower() in VIDEO_SUFFIXES:
                target = target.with_suffix(".mp4") if target else None
                found = process_video(reader, path, target, every=args.every, render=render)
            else:
                image = read_image(path)
                plates = reader.read(image)
                if target:
                    write_image(target, render(image, plates))
                found = [plate.to_dict() for plate in plates if plate.readable]
        except (ImageError, OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            failed = True
            continue
        rows += [{"file": str(path), **row} for row in found]
        if hide:
            print(f"{path} -> {target}")
    if not hide:
        report(rows, args.format)
    return 1 if failed else 0


def report(rows: list[dict[str, Any]], style: str) -> None:
    if style == "json":
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif style == "csv":
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        for row in rows:
            country = row["country"] or "-"
            print(f"{row['display']:<12} {country:<4} {row['ocr_confidence']:.0%}  {row['file']}")
        if not rows:
            print("No readable plates found.")


def serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from .api import create_app
    except ImportError:
        print('error: install the web extra first: pip install "platelens[api]"', file=sys.stderr)
        return 1
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return serve(args) if args.command == "serve" else run_files(args)
    except ModelError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
