import os
import cv2
import torch
from collections import Counter

from inference.predict_image import main as predict_image

DATASET_PATH = r"C:\deepdetect brain\deepfake-detection-system\ffpp_frames\val"

labels = {
    "real": "REAL",
    "fake": "FAKE"
}

stats = {
    "total": 0,
    "correct": 0,
    "real_correct": 0,
    "fake_correct": 0,
    "real_total": 0,
    "fake_total": 0,
    "uncertain": 0
}

def evaluate_folder(folder, true_label):
    global stats

    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)
        if not img.lower().endswith((".jpg", ".png")):
            continue

        stats["total"] += 1
        if true_label == "REAL":
            stats["real_total"] += 1
        else:
            stats["fake_total"] += 1

        result = predict_image(img_path, silent=True)

        if result == "UNCERTAIN":
            stats["uncertain"] += 1
            continue

        if result == true_label:
            stats["correct"] += 1
            if true_label == "REAL":
                stats["real_correct"] += 1
            else:
                stats["fake_correct"] += 1

def main():
    print("\n[INFO] Evaluating FF++ validation dataset...\n")

    evaluate_folder(os.path.join(DATASET_PATH, "real"), "REAL")
    evaluate_folder(os.path.join(DATASET_PATH, "fake"), "FAKE")

    accuracy = (stats["correct"] / stats["total"]) * 100
    real_acc = (stats["real_correct"] / stats["real_total"]) * 100
    fake_acc = (stats["fake_correct"] / stats["fake_total"]) * 100

    print("========== DATASET EVALUATION ==========")
    print(f"Total Images      : {stats['total']}")
    print(f"Correct Predictions: {stats['correct']}")
    print(f"UNCERTAIN Outputs : {stats['uncertain']}")
    print("----------------------------------------")
    print(f"Overall Accuracy  : {accuracy:.2f}%")
    print(f"Real Accuracy     : {real_acc:.2f}%")
    print(f"Fake Accuracy     : {fake_acc:.2f}%")
    print("========================================")

if __name__ == "__main__":
    main()
