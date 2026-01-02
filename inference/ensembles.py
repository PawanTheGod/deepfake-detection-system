import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# OPTIMIZED ENSEMBLE BASED ON EVALUATION RESULTS
# ============================================================
#
# EfficientNet Performance:
#   - Accuracy: 83.4%
#   - ROC AUC: 0.91 (EXCELLENT)
#   - Reliable and trustworthy
#
# MesoNet Performance:
#   - Accuracy: 54.9%
#   - ROC AUC: 0.58 (POOR - barely better than random)
#   - False Positive Rate: 34.5% (VERY HIGH)
#   - Conclusion: Use only as weak supporting signal
#
# Strategy:
#   1. Trust EfficientNet as PRIMARY decision maker
#   2. Use MesoNet ONLY for extreme confirmation
#   3. Suppress MesoNet false positives aggressively
# ============================================================


def image_ensemble(eff_prob: float, meso_prob: float):
    """
    Optimized image-level ensemble (Data-driven thresholds)
    
    Strategy:
    - EfficientNet is the PRIMARY signal (83.4% accuracy)
    - MesoNet is IGNORED unless extreme (54.9% accuracy, unreliable)
    - Clear decisions for presentation-ready results
    
    Args:
        eff_prob: EfficientNet probability (0=real, 1=fake)
        meso_prob: MesoNet probability (0=real, 1=fake)
    
    Returns:
        dict with result, confidence, and reasoning
    """
    
    if eff_prob is None or meso_prob is None:
        logger.warning("Model inference failed")
        return {
            "result": "UNSUITABLE",
            "confidence": "LOW",
            "reason": "Model inference failed"
        }
    
    # ============================================================
    # DECISION TREE (EfficientNet-Centric)
    # ============================================================
    
    # 1. STRONG REAL SIGNAL (EfficientNet confident it's real)
    if eff_prob < 0.15:
        return {
            "result": "REAL",
            "confidence": "HIGH",
            "eff_prob": round(float(eff_prob), 4),
            "meso_prob": round(float(meso_prob), 4),
            "reason": "EfficientNet shows strong authentic facial patterns"
        }
    
    # 2. STRONG FAKE SIGNAL (EfficientNet confident it's fake)
    if eff_prob > 0.85:
        return {
            "result": "FAKE",
            "confidence": "HIGH",
            "eff_prob": round(float(eff_prob), 4),
            "meso_prob": round(float(meso_prob), 4),
            "reason": "EfficientNet detected strong manipulation artifacts"
        }
    
    # 3. CLEAR REAL (EfficientNet leans real)
    if eff_prob < 0.35:
        # Check if MesoNet EXTREMELY disagrees (rare but check)
        if meso_prob > 0.95:
            # MesoNet is screaming fake, but it has high FP rate
            # Still trust EfficientNet but lower confidence
            return {
                "result": "REAL",
                "confidence": "MEDIUM",
                "eff_prob": round(float(eff_prob), 4),
                "meso_prob": round(float(meso_prob), 4),
                "reason": "EfficientNet indicates real; MesoNet false positive likely"
            }
        else:
            return {
                "result": "REAL",
                "confidence": "HIGH",
                "eff_prob": round(float(eff_prob), 4),
                "meso_prob": round(float(meso_prob), 4),
                "reason": "EfficientNet shows authentic facial characteristics"
            }
    
    # 4. CLEAR FAKE (EfficientNet leans fake)
    if eff_prob > 0.65:
        # Check if MesoNet agrees (adds confidence)
        if meso_prob > 0.70:
            return {
                "result": "FAKE",
                "confidence": "HIGH",
                "eff_prob": round(float(eff_prob), 4),
                "meso_prob": round(float(meso_prob), 4),
                "reason": "Both models detected manipulation patterns"
            }
        else:
            return {
                "result": "FAKE",
                "confidence": "MEDIUM",
                "eff_prob": round(float(eff_prob), 4),
                "meso_prob": round(float(meso_prob), 4),
                "reason": "EfficientNet detected manipulation artifacts"
            }
    
    # 5. UNCERTAIN ZONE (0.35 <= eff_prob <= 0.65)
    # This is where forensic analysis should help
    logger.info(f"Uncertain case: eff={eff_prob:.3f}, meso={meso_prob:.3f}")
    
    return {
        "result": "UNCERTAIN",
        "confidence": "LOW",
        "eff_prob": round(float(eff_prob), 4),
        "meso_prob": round(float(meso_prob), 4),
        "reason": "CNN evidence inconclusive; forensic analysis recommended"
    }


# ============================================================
# VIDEO-LEVEL ENSEMBLE (Optimized)
# ============================================================

def ensemble_decision(
    eff_probs: list,
    meso_probs: list,
    valid_faces: int,
    rejected_faces: int
):
    """
    Optimized video-level ensemble (Data-driven)
    
    Strategy: Same as image ensemble but aggregated across frames
    """
    
    reasons = []
    
    # Basic safety
    if valid_faces < 1:
        logger.warning("No valid faces for ensemble decision")
        return {
            "verdict": "UNCERTAIN",
            "confidence": "LOW",
            "reasons": ["No valid faces passed quality checks"],
            "faces_used": valid_faces,
            "faces_rejected": rejected_faces
        }
    
    eff_avg = float(np.mean(eff_probs))
    meso_avg = float(np.mean(meso_probs))
    
    logger.info(f"Video ensemble: eff_avg={eff_avg:.3f}, meso_avg={meso_avg:.3f}, faces={valid_faces}")
    
    # Decision based on EfficientNet primarily
    if eff_avg < 0.20:
        verdict = "REAL"
        confidence = "HIGH"
        reasons.append("Consistent authentic patterns across frames")
    
    elif eff_avg > 0.80:
        verdict = "FAKE"
        confidence = "HIGH"
        reasons.append("Consistent manipulation patterns across frames")
    
    elif eff_avg < 0.40:
        verdict = "REAL"
        confidence = "MEDIUM"
        reasons.append("Predominantly authentic facial characteristics")
    
    elif eff_avg > 0.60:
        # Check MesoNet for confirmation
        if meso_avg > 0.70:
            verdict = "FAKE"
            confidence = "HIGH"
            reasons.append("Both models indicate manipulation")
        else:
            verdict = "FAKE"
            confidence = "MEDIUM"
            reasons.append("EfficientNet indicates manipulation")
    
    else:
        verdict = "UNCERTAIN"
        confidence = "LOW"
        reasons.append("Insufficient evidence for confident classification")
    
    # Adjust confidence based on sample size
    if valid_faces < 3:
        if confidence == "HIGH":
            confidence = "MEDIUM"
        reasons.append(f"Limited frames analyzed ({valid_faces})")
    
    reasons.append(f"EfficientNet avg: {eff_avg:.3f}")
    reasons.append(f"MesoNet avg: {meso_avg:.3f}")
    
    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasons": reasons,
        "eff_avg": round(eff_avg, 4),
        "meso_avg": round(meso_avg, 4),
        "faces_used": valid_faces,
        "faces_rejected": rejected_faces
    }
