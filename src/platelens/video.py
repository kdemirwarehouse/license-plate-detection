"""Plate tracking in video. Votes over many frames instead of trusting a single one."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .pipeline import PlateReader
from .types import BBox, Plate


@dataclass
class Track:
    """One plate followed through the video."""

    id: int
    bbox: BBox
    first_frame: int
    last_frame: int
    hits: int = 0
    votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    best: dict[str, Plate] = field(default_factory=dict)

    def update(self, plate: Plate, frame: int) -> None:
        self.bbox, self.last_frame = plate.bbox, frame
        self.hits += 1
        if not plate.readable:
            return
        # Readings that break the country's rules still count, but for less.
        self.votes[plate.text] += plate.ocr_confidence * (0.5 if plate.valid is False else 1.0)
        known = self.best.get(plate.text)
        if known is None or plate.ocr_confidence > known.ocr_confidence:
            self.best[plate.text] = plate

    @property
    def winner(self) -> Plate | None:
        if not self.votes:
            return None
        return self.best[max(self.votes, key=lambda text: self.votes[text])]


class PlateTracker:
    """Greedy IoU tracker, enough for plates that move a little between frames."""

    def __init__(self, *, min_iou: float = 0.2, max_gap: int = 15) -> None:
        self.min_iou, self.max_gap = min_iou, max_gap
        self.tracks: list[Track] = []
        self._active: list[Track] = []

    def update(self, plates: list[Plate], frame: int) -> list[Plate]:
        """Assign plates to tracks and return them with each track's best reading so far."""
        self._active = [t for t in self._active if frame - t.last_frame <= self.max_gap]
        pairs = sorted(
            (
                (track.bbox.iou(plate.bbox), t, p)
                for t, track in enumerate(self._active)
                for p, plate in enumerate(plates)
            ),
            reverse=True,
        )
        assigned: dict[int, Track] = {}
        used: set[int] = set()
        for iou, t, p in pairs:
            if iou >= self.min_iou and t not in used and p not in assigned:
                assigned[p] = self._active[t]
                used.add(t)
        output = []
        for p, plate in enumerate(plates):
            track = assigned.get(p)
            if track is None:
                track = Track(len(self.tracks) + 1, plate.bbox, frame, frame)
                self.tracks.append(track)
                self._active.append(track)
            track.update(plate, frame)
            output.append(
                replace(
                    track.winner or plate,
                    bbox=plate.bbox,
                    detection_confidence=plate.detection_confidence,
                    track_id=track.id,
                )
            )
        return output

    def summary(self, fps: float, min_hits: int = 2) -> list[dict[str, Any]]:
        """One entry per readable plate that was seen in at least ``min_hits`` frames."""
        rows = []
        for track in self.tracks:
            winner = track.winner
            if winner is None or track.hits < min_hits:
                continue
            rows.append(
                {
                    "track_id": track.id,
                    "text": winner.text,
                    "display": winner.display,
                    "country": winner.country,
                    "valid": winner.valid,
                    "ocr_confidence": round(winner.ocr_confidence, 4),
                    "first_seen": round(track.first_frame / fps, 2),
                    "last_seen": round(track.last_frame / fps, 2),
                    "frames": track.hits,
                }
            )
        return rows


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def video_fps(path: str | Path) -> float:
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return fps if fps and fps > 0 else 25.0


def process_video(
    reader: PlateReader,
    source: str | Path,
    output: str | Path | None = None,
    *,
    every: int = 1,
    render: Callable[[np.ndarray, list[Plate]], np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Read plates from a video and optionally write a rendered copy.

    Only each ``every``-th frame is analysed. The frames between reuse the last boxes.
    """
    if every < 1:
        raise ValueError("every must be at least 1")
    fps = video_fps(source)
    tracker = PlateTracker(max_gap=max(15, 3 * every))
    writer: cv2.VideoWriter | None = None
    plates: list[Plate] = []
    try:
        for index, frame in enumerate(iter_frames(source)):
            if index % every == 0:
                plates = tracker.update(reader.read(frame), index)
            if output is None or render is None:
                continue
            if writer is None:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                size = (frame.shape[1], frame.shape[0])
                codec = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output), codec, fps, size)
                if not writer.isOpened():
                    raise ValueError(f"cannot write video: {output}")
            writer.write(render(frame, plates))
    finally:
        if writer is not None:
            writer.release()
    return tracker.summary(fps)
