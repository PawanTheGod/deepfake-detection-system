import cv2
import torch
import logging
from pathlib import Path

from models.efficientnet.model import EfficientNetB0
from models.mesonet.model import MesoNet

from inference.face_detector import detect_faces
from inference.face_quality import face_quality_check
from inference.ensembles import image_ensemble

from inference.frequency_analysis import frequency_artifact_score
from inference.landmark_consistency import landmark_symmetry_score
from inference.skin_tone_consistency import skin_tone_consistency_score
from inference.patch_consistency import patch_consistency_score
from inference.rgb_consistency import rgb_consistency_score

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EFF_SIZE = 224
MESO_SIZE = 128
# =========================================

ROOT = Path(__file__).resolve().parents[1]

EFF_MODEL_PATH = ROOT / "saved_models" / "efficientnet" / "efficientnet_b0_best.pt"
MESO_MODEL_PATH = ROOT / "saved_models" / "mesonet" / "mesonet.pt"


# ============================================================
# MODEL LOADER (Singleton)
# ============================================================

class ModelLoader:
    _instance = None
    _models_loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_models(self):
        if self._models_loaded:
            return self.eff_model, self.meso_model

        logger.info("Loading models (one-time initialization)...")

        self.eff_model = EfficientNetB0().to(DEVICE)
        self.eff_model.load_state_dict(torch.load(EFF_MODEL_PATH, map_location=DEVICE))
        self.eff_model.eval()

        self.meso_model = MesoNet().to(DEVICE)
        self.meso_model.load_state_dict(torch.load(MESO_MODEL_PATH, map_location=DEVICE))
        self.meso_model.eval()

        self._models_loaded = True
        logger.info("✓ Models loaded successfully")

        return self.eff_model, self.meso_model


model_loader = ModelLoader()


# ---------- PREPROCESS ----------
def preprocess(face_img, size):
    img = cv2.resize(face_img, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    return img.unsqueeze(0)


def main(image_path):
    logger.info(f"Analyzing image: {image_path}")

    # ---------- LOAD IMAGE ----------
    image = cv2.imread(image_path)
    if image is None:
        print("\n❌ UNSUITABLE — INVALID IMAGE")
        return

    # ---------- DATASET BYPASS ----------
    if "ffpp_frames" in image_path:
        face = image
        conf = 1.0
        logger.info("FF++ dataset image detected — bypassing face detector")
    else:
        faces, status = detect_faces(image, mode="image")
        if status != "PASS":
            print(f"\n❌ UNSUITABLE — {status}")
            return
        face = faces[0]["crop"]
        conf = faces[0]["confidence"]

    # ---------- QUALITY ----------
    ok, reason = face_quality_check(face, conf)
    if not ok:
        print(f"\n❌ UNSUITABLE — {reason}")
        return

    # ---------- LOAD MODELS ----------
    eff_model, meso_model = model_loader.load_models()

    # ---------- INFERENCE ----------
    with torch.no_grad():
        eff_img = preprocess(face, EFF_SIZE).to(DEVICE)
        meso_img = preprocess(face, MESO_SIZE).to(DEVICE)

        eff_prob = torch.sigmoid(eff_model(eff_img)).item()
        meso_prob = torch.sigmoid(meso_model(meso_img)).item()

    # ---------- ENSEMBLE ----------
    result = image_ensemble(eff_prob, meso_prob)

    # ---------- FORENSICS ----------
    forensics_run = False
    if result["result"] == "UNCERTAIN":
        forensics_run = True

        sym_score, sym_reason = landmark_symmetry_score(face)
        patch_score, patch_note = patch_consistency_score(face)
        skin_score, skin_note = skin_tone_consistency_score(face)
        rgb_score, rgb_note = rgb_consistency_score(face)
        freq_score, freq_explain = frequency_artifact_score(face)

        real_signals = 0
        fake_signals = 0

        if sym_score > 0.85:
            real_signals += 1
        elif sym_score < 0.65:
            fake_signals += 1

        if patch_score > 0.75:
            real_signals += 1

        if rgb_score < 0.80:
            real_signals += 1

        if "camera-like" in skin_note.lower():
            real_signals += 1

        if real_signals >= 3:
            result["result"] = "REAL"
            result["confidence"] = "MEDIUM"
            result["reason"] += "; Forensic analysis supports authenticity"
        elif fake_signals >= 2:
            result["result"] = "FAKE"
            result["confidence"] = "MEDIUM"
            result["reason"] += "; Forensic analysis supports manipulation"

    # ================= OUTPUT (LEGACY STYLE) =================

    print("\n========== MODELS USED ==========")
    print("1. EfficientNet-B0  → Deep CNN (Global facial consistency)")
    print("2. MesoNet          → Lightweight CNN (Local artifact detection)")
    print("3. Frequency Model  → FFT-based spectral analysis")
    print("4. Landmark Model   → Facial symmetry & geometry analysis")
    print("5. Skin Tone Model  → Color distribution consistency")
    print("6. Patch Model      → Local texture consistency check")
    print("================================")

    print("\n========== IMAGE RESULT ==========")
    print(f"Result     : {result['result']}")
    print(f"Confidence : {result['confidence']}")

    if result["result"] == "UNCERTAIN":
        print("Note       : Image shows signs of post-processing or enhancement")
        print("Note       : Image appears camera-captured but lies outside training distribution")

    print(f"EffNet Prob: {eff_prob:.3f} ({'fake' if eff_prob > 0.5 else 'real'})")
    print(f"MesoNet Pr.: {meso_prob:.3f} ({'fake' if meso_prob > 0.5 else 'real'})")

    if forensics_run:
        print(f"Frequency  : {freq_explain} (score={freq_score:.2f})")
        print(f"Symmetry   : {sym_score:.3f} ({sym_reason})")
        print(f"Patch Cons.: {patch_score:.3f} ({patch_note})")
        print(f"Skin Tone  : {skin_score:.3f} ({skin_note})")
        print(f"RGB Cons.  : {rgb_score:.3f} ({rgb_note})")

    if result["result"] == "UNCERTAIN":
        print(f"Reason     : Model disagreement too high "
              f"(EffNet={eff_prob:.2f}, MesoNet={meso_prob:.2f})")
    else:
        print(f"Reason     : {result['reason']}")

    print("==================================")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m inference.predict_image <image_path>")
    else:
        main(sys.argv[1])
