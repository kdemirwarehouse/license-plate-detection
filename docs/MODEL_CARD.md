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

## Results on the test split

| Input size | Precision | Recall | AP@0.5 |
| --- | --- | --- | --- |
| 640 px, used by the first version | 82.7% | 85.4% | 87.8% |
| 480 px, the training size | 92.8% | 90.5% | 93.6% |

Retrying at 640 px when nothing is found at 480 px does not change precision or recall here. It
recovers two of the sample photos, where the plate is very small.

29 of the 130 test images closely resemble a training image (difference hash distance of 24 or less
out of 256). Without them, precision is 93.3% and recall is 89.5%.

To reproduce, download the dataset and run:

```bash
python benchmarks/detection.py license-plate-1/test --size 480
```

## Known weaknesses

- The training data is mostly Turkish passenger cars. Motorcycles, two-line plates and trucks have
  not been measured.
- The dataset has two classes that both mean "plate". They are merged before results are reported.
- Performance at night, in rain and with motion blur has not been measured.

## OCR

[`cct-xs-v2-global-model`](https://github.com/ankandrew/fast-plate-ocr) from fast-plate-ocr (MIT),
used unmodified. PlateLens reports the confidence of the weakest character, because one wrong
character makes the whole plate wrong.
