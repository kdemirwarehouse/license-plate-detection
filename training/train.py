"""Reproduce the detector: same settings as the published checkpoint.

pip install -e ".[torch]"
python training/train.py
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the plate detector and export it to ONNX.")
    parser.add_argument("--dataset", type=Path, default=HERE / "license-plate-1")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--size", type=int, default=480)
    args = parser.parse_args()

    # Ultralytics resolves relative dataset paths against its own settings, so write absolute ones.
    config = (HERE / "data.yaml").read_text(encoding="utf-8")
    config = config.replace("path: license-plate-1", f"path: {args.dataset.resolve().as_posix()}")
    resolved = args.dataset / "resolved.yaml"
    resolved.write_text(config, encoding="utf-8")

    model = YOLO("yolo11m.pt")
    model.train(data=str(resolved), epochs=args.epochs, batch=args.batch, imgsz=args.size)
    model.export(format="onnx", dynamic=True, simplify=True, opset=17)


if __name__ == "__main__":
    main()
