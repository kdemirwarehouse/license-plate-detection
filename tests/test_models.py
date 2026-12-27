import pytest

from platelens import models


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("PLATELENS_DETECTOR", raising=False)
    monkeypatch.setenv("PLATELENS_CACHE", str(tmp_path))
    monkeypatch.setattr(models, "download", lambda url, target, _: target.write_text(url))


@pytest.mark.parametrize("name", [None, *models.DETECTORS])
def test_named_models_are_downloaded_to_their_own_file(name):
    path = models.detector_path(name)
    assert path.read_text() == models.DETECTORS[name or models.DEFAULT_DETECTOR][0]


def test_environment_picks_the_model_unless_one_is_given(monkeypatch, tmp_path):
    own = tmp_path / "own.onnx"
    own.touch()
    monkeypatch.setenv("PLATELENS_DETECTOR", "yolo11m")
    assert models.detector_path().name == "plate-yolo11m.onnx"
    assert models.detector_path(own) == own


def test_unknown_model_is_an_error():
    with pytest.raises(models.ModelError, match="yolo11m"):
        models.detector_path("missing.onnx")
