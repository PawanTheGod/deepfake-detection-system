import cv2
from pathlib import Path

BASE_DIR = Path(__file__).parent

FRAMES_DIR = BASE_DIR / "frames"
FACES_DIR = BASE_DIR / "faces"
MODEL_DIR = BASE_DIR / "face_model"

FACES_DIR.mkdir(parents=True, exist_ok=True)

PROTO = MODEL_DIR / "deploy.prototxt"
MODEL = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

net = cv2.dnn.readNetFromCaffe(str(PROTO), str(MODEL))

CONF_THRESHOLD = 0.6
FACE_SIZE = 224  # must match EfficientNet input

def main():
    saved = 0

    for img_path in sorted(FRAMES_DIR.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]

        blob = cv2.dnn.blobFromImage(
            img, 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )

        net.setInput(blob)
        detections = net.forward()

        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf < CONF_THRESHOLD:
                continue

            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            x1, y1, x2, y2 = box.astype(int)

            face = img[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face = cv2.resize(face, (FACE_SIZE, FACE_SIZE))

            out_path = FACES_DIR / f"face_{saved:05d}.jpg"
            cv2.imwrite(str(out_path), face)
            saved += 1

    print(f"✅ Extracted {saved} faces to {FACES_DIR}")

if __name__ == "__main__":
    main()
