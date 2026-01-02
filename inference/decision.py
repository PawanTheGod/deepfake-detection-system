import numpy as np

def make_decision(
    avg_prob: float,
    face_probs: list,
    valid_faces: int,
    rejected_faces: int
):
    """
    Phase 2: Final explainable decision logic (FROZEN)

    This file decides:
    - REAL / FAKE / UNCERTAIN
    - Confidence level
    - Human-readable reasons

    It does NOT:
    - Detect faces
    - Judge model quality
    - Perform ensembling
    """

    reasons = []

    # ---------- SAFETY ----------
    if valid_faces == 0:
        return {
            "result": "UNSUITABLE",
            "confidence": "LOW",
            "probability": None,
            "reason": "No valid face available for deepfake analysis"
        }

    # ---------- QUALITY CONTEXT ----------
    if valid_faces < 3:
        reasons.append("Limited number of high-quality faces detected")

    if rejected_faces > valid_faces:
        reasons.append("Majority of detected faces failed quality checks")

    # ---------- STABILITY CHECK ----------
    prob_variance = np.var(face_probs) if len(face_probs) > 1 else 0.0
    if prob_variance > 0.05:
        reasons.append("Inconsistent fake probabilities across faces")

    # ---------- DECISION BANDS ----------
    if avg_prob < 0.35:
        result = "REAL"
        confidence = "HIGH" if avg_prob < 0.25 else "MEDIUM"
        reasons.append("No significant facial manipulation artifacts detected")

    elif avg_prob > 0.65:
        result = "FAKE"
        confidence = "HIGH" if avg_prob > 0.75 else "MEDIUM"
        reasons.append("Facial manipulation artifacts detected consistently")

    else:
        result = "UNCERTAIN"
        confidence = "LOW"
        reasons.append("Model confidence lies in unsafe decision range")

    return {
        "result": result,
        "confidence": confidence,
        "probability": round(float(avg_prob), 4),
        "reason": "; ".join(reasons),
        "faces_used": valid_faces,
        "faces_rejected": rejected_faces
    }
