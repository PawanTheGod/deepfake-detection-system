import cv2
import torch
import numpy as np
from pathlib import Path
from model import EfficientNetB0

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
MODEL_PATH = Path(__file__).resolve().parents[2] / "saved_models" / "efficientnet" / "efficientnet_b0_best.pt"
# ----------------------------------------


def preprocess_image(img_path):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    return img.unsqueeze(0)


def main(image_path):
    print("[INFO] Loading model...")
    model = EfficientNetB0().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    img = preprocess_image(image_path).to(DEVICE)

    with torch.no_grad():
        logit = model(img)
        prob = torch.sigmoid(logit).item()

    label = "FAKE" if prob > 0.5 else "REAL"

    print("================================")
    print(f"Image: {image_path}")
    print(f"Prediction: {label}")
    print(f"Fake probability: {prob:.4f}")
    print("================================")


if __name__ == "__main__":
    img_path = input("Enter image path: ").strip()
    main(img_path)
