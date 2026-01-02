import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_IMAGES = {
    "FF++ REAL": [
        "ffpp_frames/test/real/001_frame_000.jpg",
        "ffpp_frames/test/real/013_frame_124.jpg",
        "ffpp_frames/val/real/032_frame_077.jpg",
    ],
    "FF++ FAKE": [
        "ffpp_frames/test/fake/000_003_frame_226.jpg",
        "ffpp_frames/val/fake/002_frame_041.jpg",
    ],
}

def run_test(label, images):
    print(f"\n================ {label} =================")
    for img in images:
        img_path = PROJECT_ROOT / img
        if not img_path.exists():
            print(f"[SKIP] Missing: {img}")
            continue

        print(f"\n▶ Testing: {img}")
        subprocess.run(
            ["python", "-m", "inference.predict_image", str(img_path)],
            cwd=PROJECT_ROOT
        )

def main():
    print("\n🚀 RUNNING FULL DEEPFAKE SYSTEM TEST")
    print("===================================")

    for label, images in TEST_IMAGES.items():
        run_test(label, images)

    print("\n✅ TEST RUN COMPLETE")

if __name__ == "__main__":
    main()
