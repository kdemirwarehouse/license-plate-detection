<div align="center">

<img src="src/platelens/web/icon.svg" width="88" alt="">

# PlateLens

**Fotoğraf ve videodaki plakaları bulur ve okur. Sıradan bir işlemci yeterlidir.**

<img src="docs/media/demo.gif" width="560" alt="PlateLens dört aracı tarıyor, plakaları okuyor ve sonuncusunu gizliyor">

[English](README.md)

</div>

PlateLens, çoğunlukla ABD plakalarıyla eğitilmiş bir YOLO11m dedektörünü 65'ten fazla ülkeyi kapsayan küçük
bir OCR modeliyle birleştirir. Okuduğu metni ülkenin plaka biçimine göre denetler. İsterseniz
plakaları okumak yerine gizler.

## Hızlı başlangıç

```bash
pip install "platelens[api] @ git+https://github.com/kdemirwarehouse/license-plate-detection"
platelens read araba.jpg
```

İlk çalıştırmada modeller iner (84 MB) ve dedektörün sağlama toplamı doğrulanır. PyTorch gerekmez.

| İş | Komut |
| --- | --- |
| Klasördeki fotoğrafları işaretleyip kaydet | `platelens read fotograflar/ -o cikti/` |
| JSON veya CSV al | `platelens read fotograflar/ --format json` |
| Videoyu oku, üç karede bir incele | `platelens read trafik.mp4 --every 3 -o cikti/` |
| Bütün plakaları gizle | `platelens anonymize fotograflar/ -o gizli/` |
| Web arayüzünü ve API'yi başlat | `platelens serve` |

```python
from platelens import PlateReader

for plate in PlateReader().read("araba.jpg"):
    print(plate.display, plate.country, plate.ocr_confidence)
```

## Doğruluk

**Plaka bulma**, [bağımsız bir veri setindeki](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk)
882 fotoğraf ve 902 plakada (IoU 0,5):

| Çıktı | Kesinlik | Duyarlılık |
| --- | --- | --- |
| Bütün kutular | %84,9 | %81,8 |
| Metni okunabilen kutular (`platelens read` bunları gösterir) | %99,5 | %79,9 |

Yani gösterdiği şey neredeyse her zaman bir plakadır, ama yaklaşık her beş plakadan birini kaçırır.
Bu sayılar plakayı bulmayla ilgilidir, metnin doğru okunup okunmadığını göstermez.

**Plaka okuma**, plakası okunabilen 16 örnek fotoğrafta:

| Sürüm | Tam doğru okunan |
| --- | --- |
| İlk sürüm (EasyOCR) | 16'da 4 |
| PlateLens 1.0 | 16'da 16 |

On altı fotoğraf değişikliğin işe yaradığını gösterir, sizin kameranızdaki başarıyı göstermez. Bu
fotoğraflar geliştirme sırasında da kullanıldı. Güvenmeden önce kendi görüntülerinizle ölçün.

En çok hareket bulanıklığı zorlar: 9 piksellik bulanıklıkta 16 plakadan yalnızca 6'sı tam okunur.
Öbür koşullar [model kartındadır](docs/MODEL_CARD.md#robustness).

Bir fotoğraf, ekran kartı olmadan Intel i7-13620H işlemcide 0,1 ile 0,4 saniye sürer.

## Türk plakaları

İl kodu 01 ile 81 arasında olmalı, rakam sayısı da harf sayısına uymalıdır. `O` ve `0` gibi benzer
karakterler yalnızca tek bir geçerli okuma varsa düzeltilir. İlk okuma `raw_text` alanında kalır.

## Gizlilik ve KVKK

Plaka bir kişiyi belirleyebildiği için kişisel veridir. API hiçbir görüntüyü saklamaz, gizleme
işlemi de geri alınamaz. Gizleme bazı plakaları kaçırır (aynı testte 902'de 73), bu yüzden
yayımlamadan önce sonucu kontrol edin. Kamuya açık alan görüntülerini işlemeden önce
[gizlilik rehberini](docs/PRIVACY.md) okuyun.

## Lisans

[AGPL-3.0](LICENSE). Ultralytics ile eğitilen dedektör bu lisansı gerektirir. Kaynakların tam
listesi ve teknik ayrıntılar [İngilizce README](README.md) dosyasındadır.
