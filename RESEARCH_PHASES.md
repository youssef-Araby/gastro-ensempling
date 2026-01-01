# Research Phases: GastroVision Ensemble Learning Project
# =========================================================
# A systematic approach to building a general medical image classification model
# using ensemble deep learning techniques.

## Recommended Approach to Get Great Results

### Phase 1: Baseline Comparison
Train the original GastroVision paper models individually:
- DenseNet-121, DenseNet-169
- ResNet-50, ResNet-152
- EfficientNet-B0

### Phase 2: Ensemble on Baseline Models
Apply ensemble techniques:
- Voting (Hard, Soft, Weighted) - Quick, often effective
- Bagging - Reduces variance, good for overfitting
- Stacking - Often best results, uses meta-learner
- Boosting - Focuses on hard samples

### Phase 3: Advanced Backbones
Replace backbones with modern architectures:
- EfficientNetV2-S/M - Better accuracy/speed tradeoff
- ConvNeXt-Tiny/Small - Modern CNN, competitive with transformers
- Swin Transformer - State-of-the-art vision transformer
- ViT - Pure transformer approach
- MaxViT - Hybrid attention mechanism

### Phase 4: Ensemble on Advanced Models
Combine advanced models with ensemble techniques

### Phase 5: Hybrid Ensemble
Mix best baseline + advanced models for final ensemble

## Key Techniques for Best Results
- Class Imbalance Handling: Weighted sampling, class-weighted loss
- Data Augmentation: Mixup, CutMix, RandAugment
- Test-Time Augmentation (TTA): Multiple predictions averaged
- Diversity in Ensemble: Use different architectures (CNN + Transformer)
- Stacking with Strong Meta-Learner: XGBoost or MLP as meta-learner
