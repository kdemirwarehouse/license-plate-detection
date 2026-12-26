FROM python:3.15-slim

RUN useradd --create-home app
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Bake the models in, so the container starts fast and works offline.
USER app
RUN python -c "from platelens import PlateReader; PlateReader()"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/healthz')"]
CMD ["platelens", "serve", "--host", "0.0.0.0"]
