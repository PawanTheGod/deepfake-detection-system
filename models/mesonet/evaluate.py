import os
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_curve, auc
)
from .model import MesoNet

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 128  # MesoNet uses 128x128
BATCH_SIZE = 32
# =========================================


class DeepfakeDataset(Dataset):
    """Simple dataset for evaluation (no augmentation)"""
    def __init__(self, root: Path):
        self.samples = []
        
        for label, cls in enumerate(["real", "fake"]):
            folder = root / cls
            if not folder.exists():
                continue
            for img in folder.iterdir():
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    self.samples.append((img, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        
        img = cv2.imread(str(path))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
        
        return img, torch.tensor(label, dtype=torch.float32)


def find_optimal_threshold(y_true, y_probs):
    """Find optimal threshold using Youden's J statistic"""
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    
    # Youden's J statistic
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    return optimal_threshold, fpr, tpr, thresholds


def evaluate_model():
    ROOT = Path(__file__).resolve().parents[2]
    TEST_DIR = ROOT / "ffpp_frames" / "test"
    MODEL_PATH = ROOT / "saved_models" / "mesonet" / "mesonet.pt"
    
    print("=" * 60)
    print("MesoNet Model Evaluation")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Test Data: {TEST_DIR}")
    print(f"Model: {MODEL_PATH}")
    print()
    
    # Check if model exists
    if not MODEL_PATH.exists():
        print(f"❌ Model not found at {MODEL_PATH}")
        print("Please train the model first using train.py")
        return
    
    # Check if test data exists
    if not TEST_DIR.exists():
        print(f"❌ Test data not found at {TEST_DIR}")
        return
    
    # Load dataset
    print("[1/5] Loading test dataset...")
    test_ds = DeepfakeDataset(TEST_DIR)
    
    if len(test_ds) == 0:
        print("❌ No test samples found!")
        return
    
    print(f"✓ Loaded {len(test_ds)} test samples")
    
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )
    
    # Load model
    print("\n[2/5] Loading model...")
    model = MesoNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✓ Model loaded successfully")
    
    # Run inference
    print("\n[3/5] Running inference on test set...")
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x = x.to(DEVICE)
            
            # Get probabilities (model outputs sigmoid already)
            probs = model(x).cpu().numpy().ravel()
            
            all_probs.extend(probs)
            all_labels.extend(y.numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {(batch_idx + 1) * BATCH_SIZE}/{len(test_ds)} samples")
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    print(f"✓ Inference complete")
    
    # Find optimal threshold
    print("\n[4/5] Finding optimal threshold...")
    optimal_threshold, fpr, tpr, thresholds = find_optimal_threshold(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    print(f"✓ Optimal threshold: {optimal_threshold:.4f}")
    print(f"✓ ROC AUC: {roc_auc:.4f}")
    
    # Evaluate with default threshold (0.5)
    print("\n[5/5] Calculating metrics...")
    print("\n" + "=" * 60)
    print("RESULTS WITH DEFAULT THRESHOLD (0.5)")
    print("=" * 60)
    
    preds_default = (all_probs > 0.5).astype(int)
    
    acc_default = accuracy_score(all_labels, preds_default)
    prec_default = precision_score(all_labels, preds_default)
    rec_default = recall_score(all_labels, preds_default)
    f1_default = f1_score(all_labels, preds_default)
    cm_default = confusion_matrix(all_labels, preds_default)
    
    print(f"Accuracy:  {acc_default:.4f} ({acc_default*100:.2f}%)")
    print(f"Precision: {prec_default:.4f}")
    print(f"Recall:    {rec_default:.4f}")
    print(f"F1-Score:  {f1_default:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Real    Fake")
    print(f"Actual Real   {cm_default[0][0]:4d}    {cm_default[0][1]:4d}")
    print(f"       Fake   {cm_default[1][0]:4d}    {cm_default[1][1]:4d}")
    
    # Evaluate with optimal threshold
    print("\n" + "=" * 60)
    print(f"RESULTS WITH OPTIMAL THRESHOLD ({optimal_threshold:.4f})")
    print("=" * 60)
    
    preds_optimal = (all_probs > optimal_threshold).astype(int)
    
    acc_optimal = accuracy_score(all_labels, preds_optimal)
    prec_optimal = precision_score(all_labels, preds_optimal)
    rec_optimal = recall_score(all_labels, preds_optimal)
    f1_optimal = f1_score(all_labels, preds_optimal)
    cm_optimal = confusion_matrix(all_labels, preds_optimal)
    
    print(f"Accuracy:  {acc_optimal:.4f} ({acc_optimal*100:.2f}%)")
    print(f"Precision: {prec_optimal:.4f}")
    print(f"Recall:    {rec_optimal:.4f}")
    print(f"F1-Score:  {f1_optimal:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Real    Fake")
    print(f"Actual Real   {cm_optimal[0][0]:4d}    {cm_optimal[0][1]:4d}")
    print(f"       Fake   {cm_optimal[1][0]:4d}    {cm_optimal[1][1]:4d}")
    
    # Additional insights
    print("\n" + "=" * 60)
    print("THRESHOLD RECOMMENDATIONS")
    print("=" * 60)
    
    # Find thresholds for high confidence
    real_probs = all_probs[all_labels == 0]  # Real images
    fake_probs = all_probs[all_labels == 1]  # Fake images
    
    real_25th = np.percentile(real_probs, 25)
    real_75th = np.percentile(real_probs, 75)
    fake_25th = np.percentile(fake_probs, 25)
    fake_75th = np.percentile(fake_probs, 75)
    
    print(f"\nReal images probability distribution:")
    print(f"  25th percentile: {real_25th:.4f}")
    print(f"  Median:          {np.median(real_probs):.4f}")
    print(f"  75th percentile: {real_75th:.4f}")
    
    print(f"\nFake images probability distribution:")
    print(f"  25th percentile: {fake_25th:.4f}")
    print(f"  Median:          {np.median(fake_probs):.4f}")
    print(f"  75th percentile: {fake_75th:.4f}")
    
    print(f"\n📊 SUGGESTED THRESHOLDS FOR ENSEMBLE:")
    print(f"  HIGH confidence REAL: prob < {real_75th:.3f}")
    print(f"  HIGH confidence FAKE: prob > {fake_25th:.3f}")
    print(f"  Optimal decision:     prob > {optimal_threshold:.3f}")
    
    # Check for false positive tendency
    false_positives = cm_optimal[0][1]  # Real classified as Fake
    total_real = cm_optimal[0][0] + cm_optimal[0][1]
    fp_rate = false_positives / total_real if total_real > 0 else 0
    
    print(f"\n⚠️  FALSE POSITIVE ANALYSIS:")
    print(f"  False Positive Rate: {fp_rate:.2%}")
    if fp_rate > 0.15:
        print(f"  ⚠️  MesoNet shows high false positive tendency!")
        print(f"  Recommendation: Use suppression in ensemble (prob > 0.90)")
    
    # Save results
    results_dir = ROOT / "models" / "mesonet"
    results_file = results_dir / "evaluation_results.txt"
    
    with open(results_file, 'w') as f:
        f.write("MesoNet Evaluation Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Test samples: {len(test_ds)}\n")
        f.write(f"ROC AUC: {roc_auc:.4f}\n\n")
        f.write(f"Default threshold (0.5):\n")
        f.write(f"  Accuracy: {acc_default:.4f}\n")
        f.write(f"  Precision: {prec_default:.4f}\n")
        f.write(f"  Recall: {rec_default:.4f}\n")
        f.write(f"  F1-Score: {f1_default:.4f}\n\n")
        f.write(f"Optimal threshold ({optimal_threshold:.4f}):\n")
        f.write(f"  Accuracy: {acc_optimal:.4f}\n")
        f.write(f"  Precision: {prec_optimal:.4f}\n")
        f.write(f"  Recall: {rec_optimal:.4f}\n")
        f.write(f"  F1-Score: {f1_optimal:.4f}\n\n")
        f.write(f"False Positive Rate: {fp_rate:.2%}\n\n")
        f.write(f"Suggested thresholds:\n")
        f.write(f"  HIGH confidence REAL: < {real_75th:.3f}\n")
        f.write(f"  HIGH confidence FAKE: > {fake_25th:.3f}\n")
    
    print(f"\n✓ Results saved to {results_file}")
    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_model()
