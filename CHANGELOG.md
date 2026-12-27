# Changelog

This project follows [Semantic Versioning](https://semver.org).

## 1.1.0 - 2026-12-27

### Changed

- The default detector is now the 8 MB YOLOv9-t from open-image-models. On the independent test it finds
  95.9% of plates, up from 81.8%, and the download shrinks from 84 MB to 11 MB.
- Anonymising misses 17 of 902 test plates, down from 73
- Text is reported only when its weakest character is at least 50% certain, up from 35%

### Added

- `--model yolo11m` selects the previous detector
- ONNX detectors with a fixed input size and built-in NMS are supported

### Fixed

- Turkish plates with two letters and two digits, such as `44 FT 79`, are no longer marked invalid

## 1.0.1 - 2026-12-27

### Fixed

- Anonymising searches at two sizes with a lower threshold: it misses 73 of 902 test plates, down from 105
- Reading is about 2.6 times faster on CPUs that mix fast and slow cores
- Accuracy figures now come from an independent dataset. The earlier ones used a test split that
  shares photos with the training set.
- The documentation said the detector was trained on Turkish plates. The data is mostly American.

## 1.0.0 - 2026-12-27

The single script became the `platelens` package.

### Added

- Reading every plate in a photo, with country and format check
- Video tracking that votes on the text across frames
- `platelens` command, REST API, web interface in English and Turkish, and Docker image
- Irreversible anonymisation and keyed pseudonyms
- ONNX detector that runs without PyTorch
- Tests, type checking, CodeQL, Dependabot and an accuracy check in CI

### Changed

- OCR moved from EasyOCR to fast-plate-ocr: 16 of 16 legible samples are read exactly, up from 4
- Detection runs at 480 px, the training size, and retries at 640 px when nothing is found
- Weights shrank from 161 MB to 41 MB with identical detections
- `python detect.py <image> [output]` still works, and now uses the new pipeline

### Fixed

- The documentation called the model YOLOv8. It is YOLO11m.
- Image paths with non-English characters now work on Windows

## 0.1.0 - 2026-06-06

- YOLO and EasyOCR script, kept in `docs/archive/v0-easyocr`
