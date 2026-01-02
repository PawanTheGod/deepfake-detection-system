import sys
import cv2
import torch
import numpy as np
from pathlib import Path

from models.efficientnet.model import EfficientNetB0
from models.mesonet.model import MesoNet
from inference.face_quality import face_quality_check
from inference.ensembles import ensemble_decision

# ================= PATH FIX =================
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
# ===========================================

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =========================================

FACES_DIR = ROOT / "inference" / "faces"
RESULTS_DIR = ROOT / "inference" / "results"

EFF_MODEL_PATH = ROOT / "saved_models" / "efficientnet" / "efficientnet_b0_best.pt"
MESO_MODEL_PATH = ROOT / "saved_models" / "mesonet" / "mesonet.pt"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_eff(face_img):
    img = cv2.resize(face_img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    return img.unsqueeze(0)


def preprocess_meso(face_img):
    img = cv2.resize(face_img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    return img.unsqueeze(0)


def main():
    # ================= LOAD MODELS =================
    print("[INFO] Loading EfficientNet...")
    eff_model = EfficientNetB0().to(DEVICE)
    eff_model.load_state_dict(torch.load(EFF_MODEL_PATH, map_location=DEVICE))
    eff_model.eval()

    print("[INFO] Loading MesoNet...")
    meso_model = MesoNet().to(DEVICE)
    meso_model.load_state_dict(torch.load(MESO_MODEL_PATH, map_location=DEVICE))
    meso_model.eval()

    # ================= LOAD FACES =================
    face_paths = list(FACES_DIR.glob("*.jpg"))
    print(f"[INFO] Found {len(face_paths)} detected faces")

    if len(face_paths) == 0:
        print("❌ NO FACES FOUND — UNSUITABLE INPUT")
        return

    eff_probs = []
    meso_probs = []
    valid_faces = 0
    rejected_faces = 0

    # ================= INFERENCE =================
    with torch.no_grad():
        for face_path in face_paths:
            face_img = cv2.imread(str(face_path))

            ok, _ = face_quality_check(face_img)
            if not ok:
                rejected_faces += 1
                continue

            eff_img = preprocess_eff(face_img).to(DEVICE)
            meso_img = preprocess_meso(face_img).to(DEVICE)

            eff_prob = torch.sigmoid(eff_model(eff_img)).item()
            meso_prob = torch.sigmoid(meso_model(meso_img)).item()

            eff_probs.append(eff_prob)
            meso_probs.append(meso_prob)
            valid_faces += 1

    print(f"[DEBUG] Valid faces: {valid_faces}, Rejected faces: {rejected_faces}")

    # ================= FINAL DECISION =================
    final_result = ensemble_decision(
        eff_probs=eff_probs,
        meso_probs=meso_probs,
        valid_faces=valid_faces,
        rejected_faces=rejected_faces
    )

    # ================= SAVE REPORT =================
    report = RESULTS_DIR / "video_report.txt"
    with open(report, "w") as f:
        f.write(f"FINAL VERDICT: {final_result['verdict']}\n")
        f.write(f"CONFIDENCE   : {final_result['confidence']}\n\n")

        f.write("REASONS:\n")
        for r in final_result["reasons"]:
            f.write(f"- {r}\n")

        f.write("\nSTATISTICS:\n")
        f.write(f"- Faces detected : {len(face_paths)}\n")
        f.write(f"- Faces used     : {final_result['faces_used']}\n")
        f.write(f"- Faces rejected : {final_result['faces_rejected']}\n")
        f.write(f"- EfficientNet avg : {final_result.get('eff_avg', 'N/A')}\n")
        f.write(f"- MesoNet avg      : {final_result.get('meso_avg', 'N/A')}\n")
        f.write(f"- Ensemble prob    : {final_result.get('ensemble_fake_probability', 'N/A')}\n")

    # ================= CONSOLE =================
    print("\n================ FINAL DECISION ================")
    print(f"Verdict    : {final_result['verdict']}")
    print(f"Confidence : {final_result['confidence']}")
    for r in final_result["reasons"]:
        print(f" - {r}")
    print("================================================")
    print(f"📄 Report saved at: {report}")


if __name__ == "__main__":
    main()
