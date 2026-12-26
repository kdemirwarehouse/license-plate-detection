import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from platelens import api
from platelens.imaging import decode_image, encode_image


@pytest.fixture
def client(reader):
    with TestClient(api.create_app(reader)) as client:
        yield client


def upload(data):
    return {"image": ("car.png", data, "image/png")}


def test_recognize(client, image):
    body = client.post("/v1/recognize", files=upload(encode_image(image, ".png"))).json()
    assert (body["width"], body["height"]) == (320, 240)
    assert body["plates"][0]["display"] == "34 KLC 617"


def test_anonymize_returns_a_changed_jpeg(client, image):
    response = client.post("/v1/anonymize", files=upload(encode_image(image, ".png")))
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-plates"] == "1"
    assert decode_image(response.content).shape == image.shape


@pytest.mark.parametrize("path", ["/v1/recognize", "/v1/anonymize"])
def test_rejects_files_that_are_not_images(client, path):
    assert client.post(path, files=upload(b"hello")).status_code == 415
    assert client.post(path, files=upload(b"")).status_code == 415


def test_rejects_large_uploads(client, monkeypatch, image):
    data = encode_image(image, ".png")
    monkeypatch.setattr(api, "MAX_PIXELS", 100)
    assert client.post("/v1/recognize", files=upload(data)).status_code == 413
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert client.post("/v1/recognize", files=upload(data)).status_code == 413


def test_pages_and_security_headers(client):
    assert client.get("/healthz").json()["status"] == "ok"
    page = client.get("/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store"
    for path in ["app.js", "style.css", "icon.svg", "fonts/BarlowCondensed-SemiBold.ttf"]:
        assert client.get(f"/static/{path}").status_code == 200
    assert client.get("/docs").status_code == 200


def test_grey_images_are_accepted(client):
    data = encode_image(np.zeros((50, 50), np.uint8), ".png")
    assert client.post("/v1/recognize", files=upload(data)).status_code == 200
