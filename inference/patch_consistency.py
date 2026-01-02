import cv2
import numpy as np

def patch_consistency_score(face):
    """
    Measures texture consistency across facial regions.
    Returns:
        score (0–1): higher = more camera-like
        explanation
    """

    h, w = face.shape[:2]

    # Define simple facial patches
    patches = [
        face[int(0.1*h):int(0.3*h), int(0.3*w):int(0.7*w)],  # forehead
        face[int(0.4*h):int(0.7*h), int(0.2*w):int(0.5*w)],  # left cheek
        face[int(0.4*h):int(0.7*h), int(0.5*w):int(0.8*w)],  # right cheek
        face[int(0.7*h):int(0.9*h), int(0.4*w):int(0.6*w)],  # chin
    ]

    variances = []
    for p in patches:
        if p.size == 0:
            continue
        gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
        variances.append(np.var(gray))

    if len(variances) < 2:
        return 0.5, "Insufficient facial regions"

    std = np.std(variances)
    score = np.exp(-std / 500.0)  # normalized

    if score > 0.75:
        note = "High patch consistency (camera-like)"
    elif score > 0.55:
        note = "Moderate patch consistency"
    else:
        note = "Patch inconsistency detected (GAN-like)"

    return round(float(score), 3), note
