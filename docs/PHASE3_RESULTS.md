# Phase 3 Results: Advanced Model Training

## Overview

**Phase 3 Status**: ✅ COMPLETE  
**Date**: January 3, 2026  
**Duration**: ~74 minutes total  
**Hardware**: NVIDIA GeForce RTX 3090 Ti (25.8 GB VRAM), AMD Ryzen 9900X

### Objective
Train 6 advanced transformer and modern CNN architectures on the GastroVision dataset to evaluate their performance against Phase 1 baseline models and Phase 2 ensemble methods.

---

## Results Summary

### Test Set Performance (Ranked by Accuracy)

| Rank | Model | Test Acc | F1 Macro | MCC | Params | Train Time |
|------|-------|----------|----------|-----|--------|------------|
| 🥇 1 | **ConvNeXt-Small** | **83.73%** | **0.6804** | **0.8180** | 49.5M | 10.6 min |
| 🥈 2 | **EfficientNetV2-S** | **83.73%** | 0.6483 | 0.8179 | 20.2M | 17.7 min |
| 3 | Swin-T | 83.17% | 0.6292 | 0.8114 | 27.5M | 8.9 min |
| 4 | ConvNeXt-Tiny | 83.10% | 0.6232 | 0.8106 | 27.8M | 6.9 min |
| 5 | Swin-S | 82.91% | 0.6510 | 0.8087 | 48.9M | 15.7 min |
| 6 | ViT-B/16 | 81.15% | 0.5962 | 0.7885 | 85.8M | 14.2 min |

### Key Findings

1. **🏆 NEW BEST MODEL: ConvNeXt-Small**
   - Test Accuracy: 83.73% (ties with EfficientNetV2-S)
   - F1 Macro: 0.6804 (**best in Phase 3**)
   - MCC: 0.8180

2. **EfficientNetV2-S Shows Strong Performance**
   - Same accuracy as ConvNeXt-Small
   - Most efficient (20.2M params, smallest model)
   - Best for deployment with limited resources

3. **Vision Transformers Underperformed**
   - ViT-B/16: Worst performer (81.15%)
   - Swin transformers performed moderately
   - Likely needs more data or longer training for medical images

---

## Comparison with Previous Phases

### Phase 1 Baseline (Best: DenseNet-169)
| Metric | DenseNet-169 | ConvNeXt-Small | Improvement |
|--------|--------------|----------------|-------------|
| Accuracy | 82.72% | **83.73%** | **+1.01%** |
| F1 Macro | 0.6378 | **0.6804** | **+0.0426** |
| MCC | 0.8062 | **0.8180** | **+0.0118** |

### Phase 2 Ensemble (Best: Hard Voting)
| Metric | Hard Voting | ConvNeXt-Small | Comparison |
|--------|-------------|----------------|------------|
| Accuracy | 83.86% | 83.73% | -0.13% |
| F1 Macro | 0.6466 | **0.6804** | **+0.0338** |
| MCC | 0.8191 | 0.8180 | -0.0011 |

### Key Insight
**ConvNeXt-Small achieves the best F1 Macro score (0.6804) across ALL phases**, even surpassing the Phase 2 ensembles. While Hard Voting has slightly better accuracy, ConvNeXt-Small's F1 improvement is more significant for medical image classification where class balance matters.

---

## Detailed Model Analysis

### 1. ConvNeXt-Small (🥇 Best Phase 3)
```
Parameters: 49,471,606
Architecture: Modernized ConvNet with transformer-inspired design
Training Time: 10.6 minutes
Batch Size: 64
```
- **Strengths**: Best balance of accuracy and F1
- **Best Val Acc**: 82.99% (Epoch 12)
- **Convergence**: Stable, ~12s/epoch

### 2. EfficientNetV2-S (🥈 Runner-up)
```
Parameters: 20,205,670 (most efficient!)
Architecture: Compound-scaled CNN with Fused-MBConv
Training Time: 17.7 minutes
Batch Size: 32 (384x384 input)
```
- **Strengths**: Highest accuracy with fewest parameters
- **Best Val Acc**: 83.55% (Epoch 17)
- **Convergence**: Longer due to larger input size

### 3. Swin-T (Transformer)
```
Parameters: 27,536,272
Architecture: Shifted Window Transformer
Training Time: 8.9 minutes
Batch Size: 64
```
- **Best Val Acc**: 84.12% (highest validation!)
- **Note**: Val-test gap suggests slight overfitting

### 4. ConvNeXt-Tiny
```
Parameters: 27,837,046
Training Time: 6.9 minutes (fastest!)
```
- Best for quick experiments
- Solid baseline performance

### 5. Swin-S (Larger Transformer)
```
Parameters: 48,854,176
Training Time: 15.7 minutes
Batch Size: 32
```
- Surprisingly lower than Swin-T
- May need more data/epochs

### 6. ViT-B/16 (Pure Transformer)
```
Parameters: 85,815,574 (largest!)
Training Time: 14.2 minutes
Input Size: 384x384
```
- **Underperformed significantly**
- Pure transformers need more data
- Consider ViT-S or more aggressive augmentation

---

## Training Configuration

```python
# Optimizer
optimizer = AdamW(lr=0.0001, weight_decay=0.01)

# Scheduler
scheduler = CosineAnnealingLR(T_max=50)

# Loss Function
criterion = NLLLoss()  # with LogSoftmax output

# Hardware Optimization
- Mixed Precision (FP16)
- TF32 enabled
- Batch Size: 64 (default), 32 (large models)
- DataLoader: 8 workers, pin_memory, persistent_workers
```

---

## Recommendations for Phase 4

### Ensemble Strategy
1. **Include ConvNeXt-Small** as primary advanced model
2. **Include EfficientNetV2-S** for diversity
3. **Consider excluding ViT-B/16** (underperformed)

### Suggested Phase 4 Combinations
```python
# Option 1: Best of each phase
ensemble_1 = [DenseNet169, ConvNeXt_Small, EfficientNetV2_S]

# Option 2: F1-optimized
ensemble_2 = [ConvNeXt_Small, Swin_T, ResNet152]

# Option 3: Accuracy-optimized  
ensemble_3 = [ConvNeXt_Small, EfficientNetV2_S, DenseNet169]
```

---

## Files Generated

```
ensemble_framework/
├── results/phase3/
│   ├── phase3_results.json          # Full metrics
│   ├── convnext_tiny_test_probs.npy # Probability predictions
│   ├── convnext_tiny_test_preds.npy # Class predictions
│   ├── convnext_tiny_test_labels.npy
│   ├── convnext_small_test_probs.npy
│   ├── convnext_small_test_preds.npy
│   ├── convnext_small_test_labels.npy
│   ├── swin_t_test_probs.npy
│   ├── swin_t_test_preds.npy
│   ├── swin_t_test_labels.npy
│   ├── swin_s_test_probs.npy
│   ├── swin_s_test_preds.npy
│   ├── swin_s_test_labels.npy
│   ├── vit_b_16_test_probs.npy
│   ├── vit_b_16_test_preds.npy
│   ├── vit_b_16_test_labels.npy
│   ├── efficientnet_v2_s_test_probs.npy
│   ├── efficientnet_v2_s_test_preds.npy
│   └── efficientnet_v2_s_test_labels.npy
├── models/phase3/
│   ├── convnext_tiny_best.pth
│   ├── convnext_small_best.pth
│   ├── swin_t_best.pth
│   ├── swin_s_best.pth
│   ├── vit_b_16_best.pth
│   └── efficientnet_v2_s_best.pth
```

---

## Conclusion

Phase 3 successfully demonstrated that modern architectures can outperform traditional CNNs on the GastroVision dataset:

| Achievement | Details |
|-------------|---------|
| ✅ Best F1 Score | ConvNeXt-Small: 0.6804 (surpasses all previous results) |
| ✅ Efficient Model | EfficientNetV2-S: 83.73% acc with only 20M params |
| ✅ Hardware Utilization | Full RTX 3090 Ti utilization with mixed precision |
| ⚠️ Transformers Limited | ViT-B/16 underperformed, needs more data |

**Next Step**: Phase 4 will combine the best Phase 1 baselines with Phase 3 advanced models in ensemble methods to potentially exceed 84% accuracy.
