import os
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from model import EfficientNetB0
import albumentations as A

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LR = 3e-4
# =========================================


class DeepfakeDataset(Dataset):
    def __init__(self, root: Path, augment=False):
        self.samples = []
        self.augment = augment

        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.4),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.Affine(scale=(0.95, 1.05), rotate=(-10, 10), p=0.4)
        ])

        for label, cls in enumerate(["real", "fake"]):
            folder = root / cls
            for img in folder.iterdir():
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    self.samples.append((img, label))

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


def main():
    ROOT = Path(__file__).resolve().parents[2]

    # 🔥 FFPP FRAMES
    TRAIN = ROOT / "ffpp_frames" / "train"
    VAL   = ROOT / "ffpp_frames" / "val"

    print(f"[INFO] Using device: {DEVICE}")
    print(f"[INFO] Train data: {TRAIN}")
    print(f"[INFO] Val data:   {VAL}")

    train_ds = DeepfakeDataset(TRAIN, augment=True)
    val_ds   = DeepfakeDataset(VAL, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, num_workers=2
    )

    # -------- Model --------
    model = EfficientNetB0().to(DEVICE)

    # 🔒 Freeze backbone
    for p in model.backbone.parameters():
        p.requires_grad = False

    # 🔓 Unfreeze last EfficientNet blocks
    for name, p in model.backbone.named_parameters():
        if "blocks.5" in name or "blocks.6" in name:
            p.requires_grad = True

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    criterion = torch.nn.BCEWithLogitsLoss()

    save_dir = ROOT / "saved_models" / "efficientnet"
    save_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0

    # -------- Training Loop --------
    for epoch in range(EPOCHS):
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(x)          # RAW logits
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        # -------- Validation --------
        model.eval()
        preds_all, gt_all = [], []

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                probs = torch.sigmoid(model(x)).cpu().numpy().ravel()
                preds_all.extend((probs > 0.5).astype(int))
                gt_all.extend(y.numpy())

        acc = accuracy_score(gt_all, preds_all)

        # 🔥 Save BEST model only
        if acc > best_acc:
            best_acc = acc
            torch.save(
                model.state_dict(),
                save_dir / "efficientnet_b0_best.pt"
            )

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"loss={np.mean(losses):.4f} | "
            f"val_acc={acc:.3f} | "
            f"best={best_acc:.3f}"
        )

    # Optional: save last epoch model
    torch.save(model.state_dict(), save_dir / "efficientnet_b0_last.pt")
    print("✅ Training complete. Best model saved.")


if __name__ == "__main__":
    main()
