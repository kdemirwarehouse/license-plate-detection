"""REST API and web interface. Images are processed in memory and never written to disk."""

from __future__ import annotations

import io
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import __version__
from .detector import OnnxDetector
from .imaging import ImageError, decode_image, encode_image
from .ocr import NoOcr
from .pipeline import PlateReader
from .privacy import PRIVACY_CONFIDENCE, anonymize

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 40_000_000
WEB = Path(__file__).parent / "web"
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def load_upload(upload: UploadFile) -> np.ndarray:
    """Check size limits before decoding, so a small file cannot expand into gigabytes."""
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"image is larger than {MAX_BYTES // 1024 // 1024} MB")
    try:
        with Image.open(io.BytesIO(data)) as header:
            width, height = header.size
        if width * height > MAX_PIXELS:
            raise HTTPException(413, f"image has more than {MAX_PIXELS // 1_000_000} megapixels")
        return decode_image(data)
    except (ImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(415, "unsupported or corrupt image") from None


def create_app(reader: PlateReader | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.reader = reader or PlateReader()
        detector = app.state.reader.detector
        if isinstance(detector, OnnxDetector):
            detector = detector.with_confidence(PRIVACY_CONFIDENCE)
        app.state.locator = PlateReader(detector, NoOcr())
        yield

    app = FastAPI(
        title="PlateLens",
        version=__version__,
        summary="License plate detection and recognition",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for name, value in HEADERS.items():
            # The interactive docs load their scripts from a CDN.
            if name != "Content-Security-Policy" or not request.url.path.startswith("/docs"):
                response.headers.setdefault(name, value)
        return response

    @app.get("/healthz", tags=["service"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    # Plain functions: FastAPI runs them in a worker thread, so inference never blocks the loop.
    @app.post("/v1/recognize", tags=["plates"])
    def recognize(request: Request, image: Annotated[UploadFile, File()]) -> dict[str, Any]:
        """Find and read every plate in an image."""
        pixels = load_upload(image)
        start = time.perf_counter()
        plates = request.app.state.reader.read(pixels)
        return {
            "width": pixels.shape[1],
            "height": pixels.shape[0],
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
            "plates": [plate.to_dict() for plate in plates],
        }

    @app.post(
        "/v1/anonymize",
        tags=["plates"],
        response_class=Response,
        responses={200: {"content": {"image/jpeg": {}}}},
    )
    def hide(request: Request, image: Annotated[UploadFile, File()]) -> Response:
        """Return the image with every plate made unreadable. Metadata such as GPS is dropped."""
        pixels = load_upload(image)
        plates = request.app.state.locator.read(pixels)
        output = anonymize(pixels, [plate.bbox for plate in plates])
        return Response(
            encode_image(output), media_type="image/jpeg", headers={"X-Plates": str(len(plates))}
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB / "index.html")

    app.mount("/static/fonts", StaticFiles(directory=WEB.parent / "fonts"), name="fonts")
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
