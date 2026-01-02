import cv2
import numpy as np

# ---------- FINAL THRESHOLDS (FROZEN) ----------
# MODE = "STRICT"   # production / exam
MODE = "DEBUG"    # dataset testing

MIN_FACE_SIZE = 64
BLUR_THRESHOLD = 30.0
LOW_BRIGHTNESS = 25
HIGH_BRIGHTNESS = 235
MIN_CONFIDENCE = 0.4
if MODE == "DEBUG":
    BLUR_THRESHOLD = 15.0
else:
    BLUR_THRESHOLD = 30.0

# ----------------------------------------------


def variance_of_laplacian(image):
    return cv2.Laplacian(image, cv2.CV_64F).var()


def face_quality_check(face_img, confidence=1.0):
    """
    Phase-1 face quality gate

    Returns:
        (True, "PASS")
        (False, FAILURE_REASON)
    """

    if face_img is None:
        return False, "FAIL_NO_FACE"

    h, w = face_img.shape[:2]

    # 1️⃣ Resolution check
    if h < MIN_FACE_SIZE or w < MIN_FACE_SIZE:
        return False, "FAIL_LOW_RESOLUTION"

    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Blur check
    if variance_of_laplacian(gray) < BLUR_THRESHOLD:
        return False, "FAIL_BLURRY"

    # 3️⃣ Brightness check
    brightness = np.mean(gray)
    if brightness < LOW_BRIGHTNESS:
        return False, "FAIL_TOO_DARK"
    if brightness > HIGH_BRIGHTNESS:
        return False, "FAIL_TOO_BRIGHT"

    # 4️⃣ Detection confidence
    if confidence < MIN_CONFIDENCE:
        return False, "FAIL_LOW_CONFIDENCE"

    return True, "PASS"
