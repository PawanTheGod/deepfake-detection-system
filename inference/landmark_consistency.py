import cv2
import numpy as np

# OpenCV Haar cascade for landmarks is unreliable,
# so we use simple geometric symmetry on detected face.

def landmark_symmetry_score(face_img):
    """
    Computes left-right symmetry score using facial geometry.

    Returns:
        score (0–1): higher = more natural
        explanation (str)
    """

    if face_img is None:
        return 0.0, "No face image provided"

    h, w = face_img.shape[:2]

    # Convert to grayscale
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # Split face into left and right halves
    left = gray[:, :w // 2]
    right = gray[:, w // 2:]

    # Flip right half for comparison
    right_flipped = cv2.flip(right, 1)

    # Resize to match
    min_w = min(left.shape[1], right_flipped.shape[1])
    left = left[:, :min_w]
    right_flipped = right_flipped[:, :min_w]

    # Mean absolute difference
    diff = np.mean(np.abs(left.astype("float") - right_flipped.astype("float")))

    # Normalize difference to score
    score = 1.0 - np.clip(diff / 255.0, 0, 1)

    # Explanation
    if score > 0.85:
        explanation = "Natural facial asymmetry detected"
    elif score > 0.70:
        explanation = "Moderate facial symmetry"
    else:
        explanation = "Unnatural facial symmetry detected"

    return round(float(score), 3), explanation
