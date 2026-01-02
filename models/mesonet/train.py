import os
import cv2
import torch
import numpy as np
from pathlib import Path
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from model import MesoNet

# =====================
# CONFIG
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 5

# =====================
# DATASET
# =====================

class DeepfakeDataset(Dataset):
    def __init__(self, root: Path, augment=False):
        self.samples = []
        self.augment = augment

        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.4),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.05,
                rotate_limit=10,
                p=0.4
            )
        ])

        for label, cls in enumerate(["real", "fake"]):
            folder = root / cls
            for img_path in folder.iterdir():
                if img_path.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                    self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        img = cv2.imread(str(path))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.augment:
            img = self.transform(image=img)["image"]

        img = img / 255.0
        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)

        return img, torch.tensor(label, dtype=torch.float32)

# =====================
# TRAINING
# =====================
def main():
    # Project root (deepfake-detection-system)
    ROOT = Path(__file__).resolve().parents[2]

    TRAIN_DIR = ROOT / "data" / "splits" / "train"
    VAL_DIR   = ROOT / "data" / "splits" / "val"
    SAVE_DIR  = ROOT / "saved_models" / "mesonet"

    print(f"[INFO] Using device: {DEVICE}")
    print(f"[INFO] Train data: {TRAIN_DIR}")
    print(f"[INFO] Val data:   {VAL_DIR}")

    train_ds = DeepfakeDataset(TRAIN_DIR, augment=True)
    val_ds   = DeepfakeDataset(VAL_DIR, augment=False)


    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )

    model = MesoNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCELoss()

    for epoch in range(EPOCHS):
        # ---- TRAIN ----
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE).unsqueeze(1)

            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        # ---- VALIDATE ----
        model.eval()
        preds_all, gt_all = [], []

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                preds = model(x).cpu().numpy().ravel()

                preds_all.extend((preds > 0.5).astype(int))
                gt_all.extend(y.numpy())

        acc = accuracy_score(gt_all, preds_all)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"loss={np.mean(losses):.4f} | "
            f"val_acc={acc:.3f}"
        )

    # ---- SAVE MODEL ----
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), SAVE_DIR / "mesonet.pt")
    print(f"✅ MesoNet saved at {SAVE_DIR / 'mesonet.pt'}")

# =====================
if __name__ == "__main__":
    main()
