import cv2
import numpy as np

def frequency_artifact_score(face_img):
    """
    Computes high-frequency artifact strength using FFT.
    
    Returns:
        score (float)  : higher → more suspicious
        explanation (str)
    """

    # Convert to grayscale
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # Resize for consistency
    gray = cv2.resize(gray, (128, 128))

    # FFT
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    # Normalize
    magnitude = np.log1p(magnitude)

    # Frequency masks
    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2

    low_freq_radius = 15

    low_freq = magnitude[
        center_h - low_freq_radius:center_h + low_freq_radius,
        center_w - low_freq_radius:center_w + low_freq_radius
    ]

    high_freq = magnitude.copy()
    high_freq[
        center_h - low_freq_radius:center_h + low_freq_radius,
        center_w - low_freq_radius:center_w + low_freq_radius
    ] = 0

    # Energy ratios
    low_energy = np.mean(low_freq)
    high_energy = np.mean(high_freq)

    score = high_energy / (low_energy + 1e-6)

    # Interpretation
    if score > 1.5:
        explanation = "Strong high-frequency artifacts detected (GAN-like)"
    elif score > 1.2:
        explanation = "Moderate frequency anomalies detected"
    else:
        explanation = "No significant frequency anomalies"

    return round(float(score), 3), explanation
    