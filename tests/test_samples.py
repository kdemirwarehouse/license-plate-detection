"""End-to-end check with the real models. Run with ``pytest -m models``."""

import csv
from pathlib import Path

import pytest

from platelens import PlateReader

SAMPLES = Path(__file__).parent.parent / "assets" / "samples"

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def real_reader():
    return PlateReader(keep_unreadable=False)


def test_every_sample_is_read_exactly(real_reader):
    with (SAMPLES / "labels.csv").open(newline="") as file:
        expected = {
            row["file"]: [row["text"]] if row["text"] else [] for row in csv.DictReader(file)
        }
    actual = {name: [p.text for p in real_reader.read(SAMPLES / name)] for name in expected}
    assert actual == expected
