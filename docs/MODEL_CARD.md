# Model card

## Detector

| | |
| --- | --- |
| Architecture | YOLO11m, 20.1 million parameters |
| Training | 200 epochs scheduled, batch 16, 480 px, best epoch 148 |
| Data | 908 training, 259 validation and 130 test images ([source](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1), CC BY 4.0) |
| Files | `weights/best.pt` (PyTorch, Git LFS) and `plate-yolo11m.onnx` ([release](https://github.com/kdemirwarehouse/license-plate-detection/releases/tag/models-v1)) |
| License | AGPL-3.0 |

**Intended use:** finding plates on cars photographed from the front or back, for parking, gates,
traffic counts and anonymising footage.

**Not suitable for:** fines, enforcement or any decision about a person without human review.

## Results on independent photos

Measured on the 882-image test split of
[Vehicle Registration Plates](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk)
(CC BY 4.0), with 902 plates, IoU 0.5 and confidence 0.25. In a check of 200 of these images, none
resembled a training image.

| Setting | Precision | Recall |
| --- | --- | --- |
| 480 px | 86.2% | 71.8% |
| 640 px | 84.4% | 80.0% |
| **480 px, then 640 px if nothing is found (default)** | 84.9% | 81.8% |
| Default, counting only boxes with readable text | 99.5% | 79.9% |

**Anonymising** searches at both sizes and accepts confidence from 5%. It hid at least 90% of the
plate area for 793 plates (88%), part of it for 36, and missed 73 (8%).

```bash
python benchmarks/independent.py outputs/independent
python benchmarks/detection.py outputs/independent --readable
python benchmarks/anonymization.py outputs/independent
```

### Why the dataset's own test split is not used

It contains altered copies (rotated, noisy, combined) of the same photos as the training set. 122 of
its 130 images share a source photo with a training image, so it mostly measures memory. The model
scores 92.8% precision and 90.5% recall there, well above the independent result.

## Robustness

The 16 legible sample photos, resized to 960 px and then made worse artificially:

| Condition | Read exactly | Read wrongly | Not read |
| --- | --- | --- | --- |
| Unchanged | 16 | 0 | 0 |
| Half the size | 14 | 1 | 1 |
| A third of the size | 11 | 2 | 3 |
| Dark (25% light) with noise | 16 | 0 | 0 |
| Very dark (10% light) with noise | 13 | 2 | 1 |
| Motion blur, 5 px | 13 | 0 | 3 |
| Motion blur, 9 px | 6 | 5 | 5 |
| Rotated 10 degrees | 14 | 1 | 1 |
| Rotated 20 degrees | 13 | 1 | 2 |
| JPEG quality 15 | 15 | 1 | 0 |

Motion blur does the most harm, so a short exposure matters more than extra light. Run
`python benchmarks/robustness.py` to reproduce the table.

## Known weaknesses

- The 908 training images come from only 322 source photos, mostly of American plates. More varied
  data is the most promising way to improve recall.
- Motorcycles, two-line plates and trucks have
  not been measured.
- The dataset has two classes that both mean "plate". They are merged before results are reported.
- Real night, rain and motion footage has not been measured. The table above only simulates it.

## OCR

[`cct-xs-v2-global-model`](https://github.com/ankandrew/fast-plate-ocr) from fast-plate-ocr (MIT),
used unmodified. PlateLens reports the confidence of the weakest character, because one wrong
character makes the whole plate wrong.
