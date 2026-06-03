# License Plate Detection

YOLOv8 tabanlı Türk plaka tespit modeli. Roboflow üzerindeki 1297 görüntülük veri seti ile Google Colab'da eğitildi.

## Sonuç

![Tespit Sonucu](results/result.png)

## Dataset

- **Kaynak:** [Roboflow Universe — license-plate-w8chc](https://universe.roboflow.com/ev-dshfb/license-plate-w8chc/dataset/1)
- **Lisans:** CC BY 4.0
- **Görüntü sayısı:** 1297
- **Format:** YOLOv8 (640×640)
- **Sınıflar:** 2 (plaka bölgesi)

## Model

| Parametre | Değer |
|-----------|-------|
| Mimari | YOLOv8 |
| Ağırlık dosyası | `weights/best.pt` |
| Giriş boyutu | 640×640 |

Model ağırlığı (153 MB) Git LFS ile depolanmaktadır.

## Kurulum

```bash
pip install ultralytics opencv-python
```

## Kullanım

```bash
python detect.py goruntu.jpg
```

Tespit sonucu `output.jpg` olarak kaydedilir.

## Proje Yapısı

```
license-plate-detection/
├── weights/
│   └── best.pt        # Eğitilmiş model ağırlıkları (Git LFS)
├── results/
│   └── result.png     # Örnek tespit sonucu
├── data.yaml          # Veri seti konfigürasyonu
├── detect.py          # Çıkarım scripti
└── README.md
```
