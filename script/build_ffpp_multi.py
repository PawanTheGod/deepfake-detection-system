import json
import shutil
from pathlib import Path
from tqdm import tqdm

# ---------------- PATH SETUP ----------------
SCRIPT_DIR = Path(__file__).resolve()

PROJECT_ROOT = SCRIPT_DIR.parents[1]  
# -> C:\deepdetect brain\deepfake-detection-system

FFPP = PROJECT_ROOT / "FaceForensics-master" / "dataset"
OUTPUT = PROJECT_ROOT / "data" / "ffpp_multi"

print("FFPP dataset path:", FFPP)
print("Splits path:", FFPP / "splits")
# -------------------------------------------

REAL_DIR = FFPP / "images"

FAKE_DIRS = [
    FFPP / "DeepFakes",
    FFPP / "FaceSwapKowalski",
    FFPP / "FaceShifter",
    FFPP / "NeuralTextures",
    FFPP / "DeepFakeDetection"
]

SPLITS = {
    "train": FFPP / "splits" / "train.json",
    "val":   FFPP / "splits" / "val.json",
    "test":  FFPP / "splits" / "test.json"
}

IMG_EXTS = {".jpg", ".png", ".jpeg"}

# ----------------------------------------


def copy_images(src_dir, video_ids, dst_dir):
    for vid in video_ids:
        vid_dir = src_dir / vid
        if not vid_dir.exists():
            continue

        for img in vid_dir.iterdir():
            if img.suffix.lower() in IMG_EXTS:
                shutil.copy(img, dst_dir / f"{vid}_{img.name}")


def main():
    print("📦 Building FF++ multi-method dataset")

    for split, json_file in SPLITS.items():
        print(f"\n➡ Processing {split}")

        with open(json_file, "r") as f:
            video_ids = json.load(f)

        real_out = OUTPUT / split / "real"
        fake_out = OUTPUT / split / "fake"

        real_out.mkdir(parents=True, exist_ok=True)
        fake_out.mkdir(parents=True, exist_ok=True)

        # ---------- REAL ----------
        print("  • Copying REAL images")
        copy_images(REAL_DIR, video_ids, real_out)

        # ---------- FAKE ----------
        print("  • Copying FAKE images (all methods)")
        for fake_dir in FAKE_DIRS:
            copy_images(fake_dir, video_ids, fake_out)

    print("\n✅ ffpp_multi dataset built successfully")


if __name__ == "__main__":
    main()
