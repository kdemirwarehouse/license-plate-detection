import json

import pytest

from platelens import cli, models
from platelens.imaging import read_image, write_image


@pytest.fixture
def run(monkeypatch, reader):
    monkeypatch.setattr("platelens.detector.load_detector", lambda *_, **__: reader.detector)
    monkeypatch.setattr("platelens.pipeline.FastPlateOcr", lambda **_: reader.ocr)
    return lambda *args: cli.main([str(arg) for arg in args])


@pytest.fixture
def folder(tmp_path, image):
    write_image(tmp_path / "in" / "car.png", image)
    (tmp_path / "in" / "notes.txt").write_text("ignored")
    return tmp_path / "in"


def test_read_folder_as_json(run, folder, capsys):
    assert run("read", folder, "--format", "json") == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert (row["text"], row["country"]) == ("34KLC617", "TR")


def test_read_as_csv_and_table(run, folder, capsys):
    run("read", folder, "--format", "csv")
    assert capsys.readouterr().out.startswith("file,text,")
    run("read", folder)
    assert "34 KLC 617" in capsys.readouterr().out


def test_anonymize_writes_a_changed_copy(run, folder, tmp_path, image):
    assert run("anonymize", folder, "-o", tmp_path / "out") == 0
    assert (read_image(tmp_path / "out" / "car.png") != image).any()


def test_never_overwrites_the_input(run, folder, capsys):
    before = (folder / "car.png").read_bytes()
    assert run("anonymize", folder, "-o", folder) == 1
    assert "overwrite" in capsys.readouterr().err
    assert (folder / "car.png").read_bytes() == before


def test_missing_file_is_reported_and_the_rest_still_runs(run, folder, capsys):
    assert run("read", folder / "gone.jpg", folder / "car.png") == 1
    captured = capsys.readouterr()
    assert "gone.jpg" in captured.err
    assert "34 KLC 617" in captured.out


def test_download_rejects_a_wrong_checksum(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    target = tmp_path / "cache" / "model.onnx"
    with pytest.raises(models.ModelError, match="checksum"):
        models.download(source.as_uri(), target, "0" * 64)
    assert list(target.parent.iterdir()) == []
    models.download(source.as_uri(), target, models.sha256(source))
    assert target.read_bytes() == b"tampered"


def test_thread_count(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    assert models.thread_count() == 4
    assert models.thread_count(8) == 8
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert models.thread_count() == 2


def test_missing_model_override(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("PLATELENS_DETECTOR", str(tmp_path / "none.onnx"))
    assert cli.main(["read", "car.png"]) == 1
    assert "PLATELENS_DETECTOR" in capsys.readouterr().err
