import cv2
import numpy as np

def skin_tone_consistency_score(face_img):
    """
    Measures natural skin color variation.
    GAN faces often show unnaturally uniform skin.
    """

    hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Skin variation mainly visible in saturation & value
    s_std = np.std(s)
    v_std = np.std(v)

    score = (s_std + v_std) / 2

    if score < 12:
        return score, "Unnaturally uniform skin texture"
    elif score < 25:
        return score, "Moderate natural skin variation"
    else:
        return score, "High natural skin variation (camera-like)"
