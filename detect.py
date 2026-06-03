from ultralytics import YOLO
import cv2
import sys

MODEL_PATH = "weights/best.pt"

def detect(image_path: str, conf: float = 0.5):
    model = YOLO(MODEL_PATH)
    results = model.predict(source=image_path, conf=conf)

    img = cv2.imread(image_path)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{results[0].names[int(box.cls)]} {box.conf[0]:.2f}"
        cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    out_path = "output.jpg"
    cv2.imwrite(out_path, img)
    print(f"Saved → {out_path}")
    return results

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    detect(path)
