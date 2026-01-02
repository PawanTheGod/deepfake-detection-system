import cv2
import numpy as np


def rgb_consistency_score(face_img):
    """
    RGB Channel Consistency Analysis

    Returns:
        score (float): 0–1 (higher = more GAN-like)
        note (str): human-readable explanation
    """

    # Convert to float
    img = face_img.astype(np.float32) / 255.0

    # Split channels
    R, G, B = cv2.split(img)

    # Flatten
    Rf = R.flatten()
    Gf = G.flatten()
    Bf = B.flatten()

    # Correlation helper
    def corr(a, b):
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return 0.0
        return np.corrcoef(a, b)[0, 1]

    rg = abs(corr(Rf, Gf))
    rb = abs(corr(Rf, Bf))
    gb = abs(corr(Gf, Bf))

    avg_corr = (rg + rb + gb) / 3.0

    # Interpretation
    if avg_corr > 0.92:
        note = "RGB channels overly correlated (GAN-like)"
    elif avg_corr < 0.80:
        note = "RGB channels show natural sensor variation (camera-like)"
    else:
        note = "RGB correlation inconclusive"

    return round(float(avg_corr), 3), note
