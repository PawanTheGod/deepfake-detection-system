import cv2
from pathlib import Path

VIDEO_PATH = Path(__file__).parent / "input_videos" / "sample.mp4"
OUT_DIR = Path(__file__).parent / "frames"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FRAME_EVERY_N = 5  # extract 1 frame every 5 frames

def main():
    print(f"Video exists: {VIDEO_PATH.exists()}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    print(f"Video opened: {cap.isOpened()}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames reported by OpenCV: {total_frames}")

    frame_id = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % FRAME_EVERY_N == 0:
            out_path = OUT_DIR / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1

        frame_id += 1

    cap.release()
    print(f"✅ Extracted {saved} frames to {OUT_DIR}")

if __name__ == "__main__":
    main()
