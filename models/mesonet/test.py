import cv2
import torch
import numpy as np
from pathlib import Path
from model import MesoNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 128

def load_image(path):
    img = cv2.imread(str(path))
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img[:, :, ::-1] / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    return img.unsqueeze(0)

def main():
    ROOT = Path(__file__).resolve().parents[2]
    TEST_DIR = ROOT / "data" / "splits" / "test"

    model = MesoNet().to(DEVICE)
    model.load_state_dict(
        torch.load(ROOT / "saved_models" / "mesonet" / "mesonet.pt")
    )
    model.eval()

    print("\n--- REAL IMAGES ---")
    for img_path in list((TEST_DIR / "real").iterdir())[:5]:
        x = load_image(img_path).to(DEVICE)
        prob = model(x).item()
        print(f"{img_path.name} → fake_prob = {prob:.3f}")

    print("\n--- FAKE IMAGES ---")
    for img_path in list((TEST_DIR / "fake").iterdir())[:5]:
        x = load_image(img_path).to(DEVICE)
        prob = model(x).item()
        print(f"{img_path.name} → fake_prob = {prob:.3f}")

if __name__ == "__main__":
    main()
