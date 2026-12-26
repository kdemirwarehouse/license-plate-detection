import numpy as np
import pytest

from platelens.pipeline import PlateReader
from platelens.types import BBox, Detection, OcrResult


class FakeDetector:
    def __init__(self, *boxes):
        self.boxes = boxes

    def detect(self, image):
        return [Detection(BBox(*box), 0.9) for box in self.boxes]


class FakeOcr:
    def __init__(self, *results):
        self.results = list(results)
        self.crops = []

    def read(self, plate):
        self.crops.append(plate.shape)
        return self.results[(len(self.crops) - 1) % len(self.results)]


@pytest.fixture
def image():
    return np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)


@pytest.fixture
def reader():
    return PlateReader(
        FakeDetector((100, 100, 200, 130)), FakeOcr(OcrResult("34KLC617", 0.98, "TR"))
    )
