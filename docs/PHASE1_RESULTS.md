# Phase 1: Baseline Model Training - Results & Takeaways

## Overview
Phase 1 establishes reproducible baseline models for the GastroVision dataset, serving as the foundation for ensemble comparison in subsequent phases.

**Training Date:** January 3, 2026  
**Total Training Time:** ~1.5 hours (RTX 3090 Ti)

---

## Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Random Seed** | 42 | Fixed for reproducibility |
| **Epochs** | 50 | Matches original paper |
| **Batch Size** | 32 | Matches original paper |
| **Learning Rate** | 0.0001 | Matches original paper |
| **Optimizer** | Adam | weight_decay=1e-4 |
| **Scheduler** | ReduceLROnPlateau | patience=4 |
| **Classifier** | Linear + LogSoftmax | Matches original paper |
| **Loss Function** | NLLLoss | Matches original paper |
| **Normalization** | [0.4762, 0.3054, 0.2368] | GastroVision-specific |

---

## Results Summary

### Test Set Performance (n=1,586 images)

| Model | Test Accuracy | F1 Macro | F1 Weighted | MCC | Rank |
|-------|---------------|----------|-------------|-----|------|
| **DenseNet-169** 🥇 | **82.72%** | **0.6378** | 0.8062 | **0.8062** | 1 |
| DenseNet-121 🥈 | 82.16% | 0.6283 | 0.7999 | 0.7999 | 2 |
| ResNet-50 | 81.97% | 0.6088 | 0.7979 | 0.7979 | 3 |
| ResNet-152 | 81.65% | 0.6216 | 0.7945 | 0.7945 | 4 |
| EfficientNet-B0 | 80.71% | 0.6046 | 0.7837 | 0.7837 | 5 |

### Validation Set Performance

| Model | Val Accuracy | Val F1 |
|-------|--------------|--------|
| DenseNet-121 | 83.87% | 0.6283 |
| DenseNet-169 | 82.67% | 0.6378 |
| ResNet-50 | 82.10% | 0.6088 |
| ResNet-152 | 81.85% | 0.6177 |
| EfficientNet-B0 | 81.03% | 0.6503 |

---

## Key Takeaways

### 1. Best Individual Model: DenseNet-169
- Achieves highest test accuracy (82.72%) and F1 macro (0.6378)
- DenseNet architectures outperform ResNets on this dataset
- Dense connections may help with fine-grained medical image features

### 2. Model Capacity vs Performance
- **Larger ≠ Better**: ResNet-152 (58M params) underperforms ResNet-50 (25M params)
- **DenseNet efficiency**: DenseNet-169 (14M params) beats ResNet-152 (58M params)
- Suggests GastroVision benefits from feature reuse over raw depth

### 3. Class Imbalance Impact
- F1 Macro (0.60-0.64) significantly lower than Accuracy (80-83%)
- Indicates poor performance on minority classes
- **Key opportunity for ensembles**: combining models may improve minority class predictions

### 4. Reproducibility Achieved
- All models trained with SEED=42
- Results are deterministic and reproducible
- Serves as valid baseline for ensemble comparison

### 5. Model Agreement Analysis
All models cluster within ~2% accuracy, suggesting:
- Dataset difficulty is consistent across architectures
- Room for improvement through ensemble diversity
- Similar error patterns may exist (opportunity for diverse ensembles)

---

## Comparison to Original Paper

| Metric | Our Results | Paper Results* | Difference |
|--------|-------------|----------------|------------|
| Best Accuracy | 82.72% (DenseNet-169) | ~84% (DenseNet-121) | -1.3% |
| Best F1 Macro | 0.6378 | ~0.65 | -0.01 |

*Paper results estimated from figures; exact numbers not published.

**Reasons for slight differences:**
1. Different random initialization (paper didn't specify seed)
2. Different PyTorch version (2.5 vs ~1.x)
3. Different pretrained weights (IMAGENET1K_V1 vs their downloaded weights)

---

## Files Generated

### Checkpoints (`ensemble_framework/checkpoints/phase1/`)
- `densenet121_best.pth`
- `densenet169_best.pth`
- `resnet50_best.pth`
- `resnet152_best.pth`
- `efficientnet_b0_best.pth`

### Predictions (`ensemble_framework/results/phase1/`)
- `{model}_test_probs.npy` - Probability outputs (22 classes)
- `{model}_test_preds.npy` - Class predictions
- `{model}_test_labels.npy` - Ground truth labels
- `phase1_results.json` - Summary metrics
- `class_names.json` - Class name mapping

---

## Next Steps: Phase 2 (Ensemble Methods)

With 5 trained baseline models, we can now test ensemble strategies:

1. **Voting Ensembles**
   - Hard voting (majority class)
   - Soft voting (average probabilities)
   - Weighted voting (accuracy-based weights)

2. **Stacking Ensemble**
   - Train meta-learner on base model predictions
   - Options: Logistic Regression, XGBoost, Neural Network

3. **Performance Targets**
   - Beat best baseline (82.72% accuracy)
   - Improve F1 Macro (>0.65) for better minority class handling

---

## Reproducibility Instructions

```bash
# To reproduce these exact results:
cd d:\gastro-ensampling
python ensemble_framework/train_phase1.py

# Requirements:
# - SEED=42 (hardcoded)
# - PyTorch 2.5+ with CUDA 12.1
# - GastroVision dataset organized in data/organized/
```

---

*Document generated: January 3, 2026*
