import cv2
import torch
import numpy as np
from pathlib import Path
from model import EfficientNetB0

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
FRAME_STRIDE = 5   # take every 5th frame
MODEL_PATH = Path(__file__).resolve().parents[2] / "saved_models" / "efficientnet" / "efficientnet_b0_best.pt"
# ----------------------------------------


def preprocess_frame(frame):
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame / 255.0
    frame = torch.tensor(frame, dtype=torch.float32).permute(2, 0, 1)
    return frame.unsqueeze(0)


def predict_video(video_path):
    print("[INFO] Loading model...")
    model = EfficientNetB0().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    frame_probs = []
    frame_idx = 0

    print("[INFO] Processing video frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STRIDE == 0:
            input_tensor = preprocess_frame(frame).to(DEVICE)

            with torch.no_grad():
                logit = model(input_tensor)
                prob = torch.sigmoid(logit).item()
                frame_probs.append(prob)

        frame_idx += 1

    cap.release()

    if len(frame_probs) == 0:
        return None

    avg_prob = float(np.mean(frame_probs))
    verdict = "FAKE" if avg_prob > 0.5 else "REAL"

    return {
        "verdict": verdict,
        "fake_probability": round(avg_prob, 4),
        "frames_analyzed": len(frame_probs)
    }


if __name__ == "__main__":
    video_path = input("Enter video path: ").strip()
    result = predict_video(video_path)

    print("\n========== VIDEO RESULT ==========")
    print(f"Verdict           : {result['verdict']}")
    print(f"Fake Probability  : {result['fake_probability']}")
    print(f"Frames Analyzed   : {result['frames_analyzed']}")
    print("=================================")
