<div align="center">

<img src="src/platelens/web/icon.svg" width="88" alt="">

# PlateLens

**Finds and reads license plates in photos and video, on an ordinary CPU.**

[![CI](https://github.com/kdemirwarehouse/license-plate-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/license-plate-detection/actions/workflows/ci.yml)
[![CodeQL](https://github.com/kdemirwarehouse/license-plate-detection/actions/workflows/codeql.yml/badge.svg)](https://github.com/kdemirwarehouse/license-plate-detection/actions/workflows/codeql.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-003399)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-ffb400)](LICENSE)

<img src="docs/media/demo.gif" width="560" alt="PlateLens scans four cars, reads each plate, then hides the last one">

[Türkçe](README.tr.md)

</div>

PlateLens pairs a YOLO11m detector, trained mostly on American plates, with a compact OCR model that
covers more than 65 countries. It checks each reading against the country's plate format, and it
can hide plates instead of reading them.

## Quick start

```bash
pip install "platelens[api] @ git+https://github.com/kdemirwarehouse/license-plate-detection"
platelens read car.jpg
```

```text
34 KLC 617   TR   100%  car.jpg
```

The first run downloads the models (84 MB) and verifies the detector's checksum. PyTorch is not
needed.

| Task | Command |
| --- | --- |
| Save annotated copies of a folder | `platelens read photos/ -o out/` |
| Get JSON or CSV | `platelens read photos/ --format json` |
| Read a video, analysing every third frame | `platelens read traffic.mp4 --every 3 -o out/` |
| Hide every plate | `platelens anonymize photos/ -o hidden/` |
| Start the web interface and API | `platelens serve` |

## Python

```python
from platelens import PlateReader

reader = PlateReader()
for plate in reader.read("car.jpg"):
    print(plate.display, plate.country, plate.ocr_confidence, plate.bbox)
```

The detector and the OCR engine are both replaceable. Pass any object with a `detect(image)` or
`read(plate)` method:

```python
reader = PlateReader(ocr=MyOcr())
```

## Web interface and API

![The web interface showing a photo of a car and its plate, 34 KLC 617](docs/media/web.jpg)

```bash
docker build -t platelens . && docker run -p 8000:8000 platelens
curl -F image=@car.jpg http://localhost:8000/v1/recognize
```

| Endpoint | Returns |
| --- | --- |
| `POST /v1/recognize` | Every plate with its text, country, confidence and box |
| `POST /v1/anonymize` | The photo with every plate made unreadable |
| `GET /docs` | Interactive API reference |

The API has no login. Put it behind a reverse proxy with authentication before exposing it.

## Accuracy

**Detection**, on 882 photos from an [independent dataset](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk)
with 902 plates (IoU 0.5):

| Output | Precision | Recall |
| --- | --- | --- |
| Every box | 84.9% | 81.8% |
| Boxes with readable text, as shown by `platelens read` | 99.5% | 79.9% |

In other words, what it reports is almost always a plate, and it misses about one plate in five.
These figures cover finding plates. They do not say whether the text was read correctly.

**Reading**, on the 16 sample photos with a legible plate:

| Version | Plates read exactly |
| --- | --- |
| First version (EasyOCR) | 4 of 16 |
| PlateLens 1.0 | 16 of 16 |

Sixteen photos show that the change works, not how it will do on your cameras. They were also used
during development. Measure on your own footage before relying on it. CI reads all of them with the
real models on every change.

One photo takes 0.1 to 0.4 seconds on an Intel i7-13620H laptop without a GPU, depending on its power
state. The
[model card](docs/MODEL_CARD.md) explains how to reproduce these results, and why
the training dataset's own test split is not used.

## How it works

```mermaid
flowchart LR
    A[Photo or frame] --> B[YOLO11m at 480 px]
    B -->|nothing found| C[Retry at 640 px]
    B --> D[Crop]
    C --> D
    D --> E[Plate OCR]
    E --> F[Country format check]
    F --> G[Text, JSON or overlay]
    F -->|video| H[Track and vote] --> G
```

- **Formats:** Turkey, Germany, France, Spain, Portugal, Poland and the Netherlands are checked.
  Plates from other countries are read, and `valid` is `null`.
- **Turkish plates:** the province must be 01 to 81, and the number of digits must suit the number
  of letters. Look-alikes such as `O` and `0` are corrected only when a single legal reading exists,
  and `raw_text` keeps the original.
- **Video:** a plate is followed across frames, and its text is decided by a vote.

## Limits

- German plates are shown as `MSWL 525`, not `MS WL 525`. The OCR drops the gap between the district
  and the letters, and guessing it would often be wrong.
- Plates narrower than about 50 pixels may be missed or misread.
- Motion blur hurts most: with a 9-pixel blur, only 6 of the 16 samples are read exactly. See the
  [robustness table](docs/MODEL_CARD.md#robustness).
- Country is a prediction, so an unusual custom plate can be given the wrong one.

## Privacy

A plate can identify a person, so it is personal data under KVKK and GDPR. The API keeps nothing,
and anonymising cannot be undone. It does miss plates: 73 of 902 in the same
test, so check the output before publishing it. See the [privacy guide](docs/PRIVACY.md) before processing
footage of public places.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities as described in
[SECURITY.md](SECURITY.md).

## Credits and license

Released under [AGPL-3.0](LICENSE), which the Ultralytics-trained detector requires. If you offer a
modified version over a network, you must publish its source.

- Detector: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- OCR: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT). The interchangeable
  detector and OCR design follows [fast-alpr](https://github.com/ankandrew/fast-alpr).
- Training data: [license-plate-w8chc](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1) (CC BY 4.0)
- Font: [Barlow Condensed](https://github.com/jpt/barlow) (OFL 1.1)
