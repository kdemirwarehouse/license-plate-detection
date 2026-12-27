"""Detector model download with checksum verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_DETECTOR = "yolo-v9-t-640"
# Name: (URL, SHA-256)
DETECTORS = {
    # Small general plate detector from open-image-models (MIT).
    "yolo-v9-t-640": (
        "https://github.com/ankandrew/open-image-models"
        "/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx",
        "c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076",
    ),
    # This project's own model, ten times larger and trained mostly on American plates.
    "yolo11m": (
        "https://github.com/kdemirwarehouse/license-plate-detection"
        "/releases/download/models-v1/plate-yolo11m.onnx",
        "4923ed77666a4ed31118167da56d5a40adc4cc97a530c29aaf92abe1c538ee15",
    ),
}


class ModelError(RuntimeError):
    """A model file is missing or does not match its published checksum."""


def thread_count(threads: int = 0) -> int:
    """Resolve 0 to a sensible default.

    ONNX Runtime would use every core. On CPUs that mix fast and slow cores, the fast ones then
    wait for the slow ones: four threads were three times faster on an i7-13620H.
    """
    return threads if threads > 0 else min(4, os.cpu_count() or 1)


def cache_dir() -> Path:
    override = os.environ.get("PLATELENS_CACHE")
    return Path(override) if override else Path.home() / ".cache" / "platelens"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def detector_path(model: str | Path | None = None) -> Path:
    """Resolve a name from ``DETECTORS`` or a file (.onnx or .pt), downloading named models once.

    Without an argument, ``PLATELENS_DETECTOR`` decides, then the default.
    """
    model = model or os.environ.get("PLATELENS_DETECTOR") or DEFAULT_DETECTOR
    known = DETECTORS.get(str(model))
    if known is None:
        path = Path(model)
        if not path.is_file():
            raise ModelError(
                f"detector is neither a file nor one of {', '.join(DETECTORS)}: {model}"
            )
        return path
    target = cache_dir() / f"plate-{model}.onnx"
    if not target.is_file():
        download(known[0], target, known[1])
    return target


def download(url: str, target: Path, checksum: str) -> None:
    """Download to a temporary file and move it into place only if the checksum matches."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, suffix=".part")
    partial = Path(name)
    try:
        with os.fdopen(handle, "wb") as file, urllib.request.urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, file)
        if sha256(partial) != checksum:
            raise ModelError(f"checksum mismatch for {url}")
        partial.replace(target)
    except OSError as error:
        raise ModelError(f"cannot download {url}: {error}") from error
    finally:
        partial.unlink(missing_ok=True)
