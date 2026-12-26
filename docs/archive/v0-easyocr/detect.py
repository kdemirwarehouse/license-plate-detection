import cv2
import numpy as np
import sys
import logging
import re
import time
from pathlib import Path
from ultralytics import YOLO
import easyocr

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_PATH = "weights/best.pt"
OCR_CONF_THRESHOLD = 0.1
DETECTION_CONF = 0.3

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('plate_detector')


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def is_night_image(img: np.ndarray) -> bool:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    return mean_brightness < 80


def preprocess_plate(plate_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    if np.mean(gray) > 180:
        gray = cv2.bitwise_not(gray)

        # Gamma düzeltmesi — karanlık görüntülerde detayı artır
    gamma = 1.5
    lookup = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                       for i in np.arange(256)]).astype("uint8")
    gray = cv2.LUT(gray, lookup)


    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    denoised = cv2.bilateralFilter(enhanced, 11, 17, 17)

    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    return sharpened


def correct_skew(plate_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 100)

    if lines is None:
        return plate_img

    angles = []
    for rho, theta in lines[:, 0]:
        angle = np.degrees(theta) - 90
        if -45 <= angle <= 45:
            angles.append(angle)

    if not angles:
        return plate_img

    median_angle = np.median(angles)
    if abs(median_angle) < 1.0:
        return plate_img

    h, w = plate_img.shape[:2]
    center = (w // 2, h // 2)
    rot = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    corrected = cv2.warpAffine(
        plate_img, rot, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return corrected


# ---------------------------------------------------------------------------
# Text post-processing
# ---------------------------------------------------------------------------
def clean_ocr_text(raw: str) -> str:
    cleaned = re.sub(r'[^A-ZİĞÜŞÖÇ0-9\s\-]', '', raw.upper()).strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned

def fix_char_by_position(text: str) -> str:
    letter_to_digit = {'O': '0', 'B': '3', 'I': '1', 'S': '5', 
                       'Z': '2', 'G': '6', 'E': '8', 'A': '4'}
    digit_to_letter = {'0': 'O', '3': 'B', '1': 'I', '5': 'S', 
                       '2': 'Z', '6': 'G', '8': 'E'}
    
    parts = text.strip().split()
    if len(parts) == 3:
        il, harf, seri = parts
        il   = ''.join(letter_to_digit.get(c, c) for c in il)
        harf = ''.join(digit_to_letter.get(c, c) for c in harf)
        seri = ''.join(letter_to_digit.get(c, c) for c in seri)
        return f"{il} {harf} {seri}"
    
    return text

def apply_plate_format(text: str) -> str:
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Türk plaka: 34 FRK 052
    tr_match = re.match(
        r'^(\d{1,2})\s*([A-ZİĞÜŞÖÇ]{1,3})\s*(\d{2,4})$', text
    )
    if tr_match:
        il, harf, seri = tr_match.groups()
        return f"{il} {harf} {seri}"
    
    # Alman plaka duzeltmesi:
    de_match = re.match(
        r'^([A-Z]{1,3})\s*([A-Z]{1,2})\s*(\d{1,4})$', text
    )
    if de_match:
        stadt, kürzel, num = de_match.groups()
        return f"{stadt} {kürzel} {num}"
    
    return text

def pick_best_ocr(ocr_results):
    best = None
    best_score = -1

    for bbox, text, conf in ocr_results:
        pts = np.array(bbox)
        w = np.linalg.norm(pts[1] - pts[0])
        h = np.linalg.norm(pts[2] - pts[1])
        area = w * h

        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
        if len(cleaned) < 3:
            continue

        score = area * conf
        if score > best_score:
            best_score = score
            best = (bbox, text, conf)

    return best


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
class LicensePlateDetector:
    def __init__(self):
        logger.info("Loading YOLO model: %s", MODEL_PATH)
        self.detector = YOLO(MODEL_PATH)

        logger.info("Loading EasyOCR (Turkish)")
        self.reader = easyocr.Reader(
            ['tr'],
            gpu=False,
        )
        logger.info("Models loaded successfully")

    def process_image(self, image_path: str, output_path: str = "output.jpg"):
        img = cv2.imread(image_path)
        if img is None:
            logger.error("Cannot read image: %s", image_path)
            return

        orig_h, orig_w = img.shape[:2]
        logger.info("Image: %s (%dx%d)", image_path, orig_w, orig_h)

        if is_night_image(img):
            results = self.detector.predict(
                source=img,
                conf=0.25,
                imgsz=640,      
                verbose=False
            )
            logger.info("Gece modu aktif — conf eşiği 0.25")
        else:
            results = self.detector.predict(
                source=img,
                conf=0.25,
                imgsz=640,     
                verbose=False
            )
        detections = results[0].boxes

        if len(detections) > 1:
            confs = [box.conf[0].item() for box in detections]
            best_idx = confs.index(max(confs))
            detections = [detections[best_idx]]
            logger.info("Birden fazla tespit — en güvenilir seçildi (conf=%.2f)", max(confs))


        if len(detections) == 0:
            logger.warning("No license plates detected")
            cv2.imwrite(output_path, img)
            print(f"Saved → {output_path} (no plates found)")
            return

        logger.info("Detected %d plate(s)", len(detections))

        for i, box in enumerate(detections):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            det_conf = box.conf[0].item()
            logger.info("Plate %d: [%d,%d,%d,%d] conf=%.2f",
                        i + 1, x1, y1, x2, y2, det_conf)

            pad = int(min(orig_w, orig_h) * 0.02) + 5
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(orig_w, x2 + pad)
            y2p = min(orig_h, y2 + pad)

            plate_crop = img[y1p:y2p, x1p:x2p].copy()

            ph, pw = plate_crop.shape[:2]
            if pw < 200:
                scale = 200 / pw
                plate_crop = cv2.resize(
                    plate_crop,
                    (int(pw * scale), int(ph * scale)),
                    interpolation=cv2.INTER_CUBIC
                )
                logger.info("Plate %d upscale: %dx%d → %dx%d",
                            i+1, pw, ph, plate_crop.shape[1], plate_crop.shape[0])


            plate_crop = correct_skew(plate_crop)
            processed = preprocess_plate(plate_crop)

            plate_text = ""
            ocr_conf = 0.0
            start = time.time()

            try:
                ocr_results = self.reader.readtext(
                    processed,
                    paragraph=False,
                    allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789İĞÜŞÖÇ -',
                    width_ths=0.7,
                    decoder='beamsearch'
                )
                elapsed = time.time() - start

                logger.info("Ham OCR sonuçları: %s", ocr_results)

                if ocr_results:
                    best = pick_best_ocr(ocr_results)
                    if best is not None:
                        bbox, raw_text, ocr_conf = best
                        plate_text = clean_ocr_text(raw_text.upper())
                        plate_text = apply_plate_format(plate_text)
                        plate_text = fix_char_by_position(plate_text)

                        logger.info(
                            "Plate %d OCR: '%s' conf=%.2f (%.1fs)",
                            i + 1, plate_text, ocr_conf, elapsed,
                        )
                    else:
                        logger.warning(
                            "Plate %d: OCR valid text bulamadi (%.1fs)",
                            i + 1, elapsed,
                        )
                else:
                    logger.warning("Plate %d: OCR sonuc dondurmedi (%.1fs)",
                                   i + 1, elapsed)

            except Exception as e:
                logger.error("Plate %d OCR failed: %s", i + 1, e)

            color = (0, 255, 0) if ocr_conf >= 0.4 and plate_text else (0, 165, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            if plate_text:
                label = plate_text
            else:
                label = f"Plate {i+1}"

            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imwrite(output_path, img)
        print(f"Saved → {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python detect.py <image_path> [output_path]")
        sys.exit(1)

    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "output.jpg"

    detector = LicensePlateDetector()
    detector.process_image(image_path, output_path)


if __name__ == "__main__":
    main()
