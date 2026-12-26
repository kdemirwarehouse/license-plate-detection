"""Prepare an independent test set that shares no source with the training data.

    python benchmarks/independent.py outputs/independent
    python benchmarks/detection.py outputs/independent

Uses the test split of "Vehicle Registration Plates" by Augmented Startups (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from platelens.models import download

URL = (
    "https://huggingface.co/datasets/keremberke/license-plate-object-detection"
    "/resolve/main/data/test.zip"
)
SHA256 = "8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    archive = args.output / "test.zip"
    if not archive.is_file():
        download(URL, archive, SHA256)
    for folder in ("images", "labels"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive) as files:
        data = json.loads(files.read("_annotations.coco.json"))
        lines: dict[int, list[str]] = {image["id"]: [] for image in data["images"]}
        sizes = {image["id"]: (image["width"], image["height"]) for image in data["images"]}
        for item in data["annotations"]:
            width, height = sizes[item["image_id"]]
            x, y, w, h = (float(value) for value in item["bbox"])
            values = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            lines[item["image_id"]].append("0 " + " ".join(f"{v:.6f}" for v in values))
        for image in data["images"]:
            name = Path(image["file_name"]).name
            (args.output / "images" / name).write_bytes(files.read(image["file_name"]))
            label = args.output / "labels" / f"{Path(name).stem}.txt"
            label.write_text("\n".join(lines[image["id"]]))
    print(f"{len(lines)} images, {sum(map(len, lines.values()))} plates")


if __name__ == "__main__":
    main()
