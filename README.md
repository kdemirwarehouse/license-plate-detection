# License Plate Detection

YOLO11m + EasyOCR pipeline for license plate detection and OCR. Trained on Turkish plates (1,297 images, Roboflow) — generalizes to European and US formats without fine-tuning.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-brightgreen)](https://github.com/ultralytics/ultralytics)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-Turkish-orange)](https://github.com/JaidedAI/EasyOCR)
[![Dataset](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1)

---

## Pipeline

```
Input image
    └─ Night mode check (brightness < 80)
    └─ YOLOv8 detection  (conf ≥ 0.25)
         └─ Highest-confidence plate selected
              ├─ Skew correction  (Hough lines → median angle)
              ├─ Upscale if width < 200 px
              ├─ Gamma correction  (γ = 1.5)
              ├─ CLAHE + bilateral filter + unsharp mask
              └─ EasyOCR  (beamsearch, allowlist A-Z 0-9 TR chars)
                   └─ Post-processing
                        ├─ Noise removal (regex clean)
                        ├─ Format normalization (TR / DE patterns)
                        └─ Character-position correction (O↔0, I↔1 …)
```

Output is written to `output.jpg`. Green bounding box = high OCR confidence (≥ 0.40); orange = detected but low OCR confidence.

---

## Results

### Turkish Plates (trained domain)

<table>
  <tr>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result.png" width="280"><br>
      <sub>06 DM 4084</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result7.jpg" width="280"><br>
      <sub>34 KLC 617</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result9.jpg" width="280"><br>
      <sub>34 LZ 7812</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result10.jpg" width="280"><br>
      <sub>34 TC 1567</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result5.jpg" width="280"><br>
      <sub>34 KLM 578</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result13.jpg" width="280"><br>
      <sub>34 BZY 512</sub>
    </td>
  </tr>
</table>

### European & US Plates (cross-domain generalization)

<table>
  <tr>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result3.png" width="280"><br>
      <sub>Netherlands — V-483-KT</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result8.jpg" width="280"><br>
      <sub>Germany — B AB 4721</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result14.jpg" width="280"><br>
      <sub>France — AB-562-KQ</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result2.png" width="280"><br>
      <sub>Spain — 4821 LMF</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result15.jpg" width="280"><br>
      <sub>Poland — WA 4821K</sub>
    </td>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result16.jpg" width="280"><br>
      <sub>USA (New York) — T742981C</sub>
    </td>
  </tr>
</table>

---

## Supported Plate Formats

| Country | Example | Result |
|---------|---------|--------|
| Turkey | 34 KLC 617 | Trained domain |
| Germany | B AB 4721 | Cross-domain |
| Netherlands | V-483-KT | Cross-domain |
| France | AB-562-KQ | Cross-domain |
| Spain | 4821 LMF | Cross-domain |
| Poland | WA 4821K | Cross-domain |
| USA (New York) | T742981C | Cross-domain |

---

## Dataset

| Property | Value |
|----------|-------|
| Source | [Roboflow Universe — license-plate-w8chc](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1) |
| License | CC BY 4.0 |
| Images | 1,297 |
| Format | YOLOv8 (640×640) |
| Classes | 2 (plate region) |

---

## Model

| Parameter | Value |
|-----------|-------|
| Architecture | YOLO11m |
| Weights | `weights/best.pt` (41 MB, Git LFS) |
| Input size | 640×640 |
| Detection conf | 0.25 |
| OCR conf threshold | 0.10 |

Model weights are stored with Git LFS. If `weights/best.pt` appears as a pointer file, run:

```bash
git lfs pull
```

---

## Installation

```bash
pip install ultralytics easyocr opencv-python
```

> **CPU-only torch** (recommended to avoid CUDA conflicts):
> ```bash
> pip install torch==2.3.0+cpu torchvision==0.18.0+cpu --index-url https://download.pytorch.org/whl/cpu
> pip install "numpy<2"
> ```

EasyOCR downloads its model files (~100 MB from HuggingFace) on first run.

---

## Usage

```bash
python detect.py <image_path>
python detect.py <image_path> <output_path>
```

Example:

```bash
python detect.py assets/samples/tr-34tc1567.jpg result_out.jpg
```

---

## Project Structure

```
license-plate-detection/
├── weights/
│   └── best.pt          # Trained YOLO11m weights (Git LFS)
├── docs/archive/v0-easyocr/             # Detection output samples
├── images*/             # Test input images
├── data.yaml            # Dataset config (Colab paths — not for local use)
├── detect.py            # Inference pipeline
└── README.md
```

---

## Limitations

**Embedded symbols on European plates**

Gece çekimi + plakanın ortasındaki Alman bayrağı sembolü OCR'ı olumsuz etkiledi. YOLO plakayı tespit etti (conf: 0.47), EasyOCR `MM4L 525` okudu. Doğrusu `MS WL 525`. Sembol gürültü olarak algılandı ve bitişik karakterleri bozdu.

<table>
  <tr>
    <td align="center">
      <img src="docs/archive/v0-easyocr/result4.jpg" width="420"><br>
      <sub>Night + German flag symbol — OCR: <code>MM4L 525</code> | Ground truth: <code>MS WL 525</code></sub>
    </td>
  </tr>
</table>

**Other known constraints**

- EasyOCR is loaded with the Turkish (`tr`) language model; characters outside its alphabet may be misread.
- Very small plates (width < 200 px before upscale) and extreme angles reduce OCR accuracy.
- Multi-vehicle scenes pick only the highest-confidence detection; secondary plates are ignored.
- `data.yaml` contains absolute Colab paths and is not usable for local training without modification.

---

## Credits

- Dataset: [Roboflow Universe — license-plate-w8chc](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1) (CC BY 4.0)
- Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- OCR: [EasyOCR](https://github.com/JaidedAI/EasyOCR)
