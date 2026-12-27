# Model card

## Detectors

| | Default: `yolo-v9-t-640` | Optional: `yolo11m` |
| --- | --- | --- |
| Source | [open-image-models](https://github.com/ankandrew/open-image-models), used unmodified | Trained in this project |
| ONNX file | 7.8 MB | 80.5 MB |
| Input | 640 px | 480 px, then 640 px if nothing is found |
| Training data | Not published by its authors | 908 images ([source](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1), CC BY 4.0) |
| License | MIT | AGPL-3.0 |

`yolo11m` was scheduled for 200 epochs at batch 16 and 480 px, with its best epoch at 148. It is also
in the repository as `weights/best.pt` (PyTorch, Git LFS). Select it with `--model yolo11m`.

**Intended use:** finding plates on cars photographed from the front or back, for parking, gates,
traffic counts and anonymising footage.

**Not suitable for:** fines, enforcement or any decision about a person without human review.

## Results on independent photos

Measured on the 882-image test split of
[Vehicle Registration Plates](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk)
(CC BY 4.0), with 902 plates, IoU 0.5 and confidence 0.25.

| Detector | Precision | Recall | Anonymising missed |
| --- | --- | --- | --- |
| **`yolo-v9-t-640` (default)** | 97.1% | 95.9% | 17 of 902 |
| `yolo11m` | 84.9% | 81.8% | 73 of 902 |

Counting only boxes with readable text, the default reaches 99.4% precision and 86.9% recall.

In a check of 200 of these images, none resembled a `yolo11m` training image. The training photos of
`yolo-v9-t-640` are not published, so an overlap cannot be ruled out and its figures may be too high.

**Anonymising** accepts confidence from 5%. With the default detector it hid at least 90% of the
plate area for 819 plates (91%), part of it for 66, and missed 17 (2%).

```bash
python benchmarks/independent.py outputs/independent
python benchmarks/detection.py outputs/independent --readable
python benchmarks/anonymization.py outputs/independent
```

Add `--model yolo11m` to measure the other detector.

## Random photos

As a second check, 36 photos came from Wikimedia Commons searches for car models, chosen with a
random seed. The plates were written down by eye before looking at the output. Of 19 legible plates,
the default read 15 exactly and `yolo11m` 11, both with the same OCR. The four failures were two
Chinese plates with `1` and `I` confused, one plate half hidden by a mirror, and one seen from a steep
angle. The sample is small, and the OCR confidence limit was raised from 35% to 50% after seeing it.

### Why the dataset's own test split is not used

It contains altered copies (rotated, noisy, combined) of the same photos as the training set. 122 of
its 130 images share a source photo with a training image, so it mostly measures memory. `yolo11m`
scores 92.8% precision and 90.5% recall there, well above the independent result.

### Street photos from Turkey

After those changes, 12 more photos were drawn at random from Commons categories of cars in Turkey. Of
11 plates written down by eye first, the default read 8 exactly, misread one, left one unread and
missed one. `yolo11m` read 3. The three failures were plates about 45 to 65 pixels wide.

## Robustness

The 16 legible sample photos, resized to 960 px and then made worse artificially:

| Condition | Read exactly | Read wrongly | Not read |
| --- | --- | --- | --- |
| Unchanged | 16 | 0 | 0 |
| Half the size | 16 | 0 | 0 |
| A third of the size | 12 | 1 | 3 |
| Dark (25% light) with noise | 16 | 0 | 0 |
| Very dark (10% light) with noise | 12 | 1 | 3 |
| Motion blur, 5 px | 14 | 0 | 2 |
| Motion blur, 9 px | 8 | 1 | 7 |
| Rotated 10 degrees | 16 | 0 | 0 |
| Rotated 20 degrees | 15 | 0 | 1 |
| JPEG quality 15 | 16 | 0 | 0 |

Motion blur does the most harm, so a short exposure matters more than extra light. Run
`python benchmarks/robustness.py` to reproduce the table.

## Known weaknesses

- The 908 training images of `yolo11m` come from only 322 source photos, mostly of American plates.
- On Chinese plates `1` is often read as `I`, and the province character is left out.
- Motorcycles, two-line plates and trucks have
  not been measured.
- `yolo11m` has two classes that both mean "plate". They are merged before results are reported.
- Real night, rain and motion footage has not been measured. The table above only simulates it.

## OCR

[`cct-xs-v2-global-model`](https://github.com/ankandrew/fast-plate-ocr) from fast-plate-ocr (MIT),
used unmodified. PlateLens reports the confidence of the weakest character, because one wrong
character makes the whole plate wrong.
