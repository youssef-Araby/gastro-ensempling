# Phase 3: Advanced Models Training

## Overview

Phase 3 trains modern transformer-based and advanced CNN architectures to compare against Phase 1 baselines. These models often achieve state-of-the-art results on image classification.

**Goal:** Train advanced models that may exceed Phase 1 baseline performance, preparing for Phase 4-5 hybrid ensembles.

---

## Models to Train

### 1. ConvNeXt (Modernized CNN)
- **Architecture**: CNN with transformer-inspired design
- **Why**: Bridge between CNNs and Transformers, very efficient
- **Variants**: ConvNeXt-Tiny, ConvNeXt-Small

### 2. Swin Transformer
- **Architecture**: Hierarchical Vision Transformer with shifted windows
- **Why**: State-of-the-art on many vision benchmarks
- **Variants**: Swin-Tiny, Swin-Small

### 3. Vision Transformer (ViT)
- **Architecture**: Pure transformer architecture for images
- **Why**: Foundational transformer model for vision
- **Variants**: ViT-B/16 (Base, patch size 16)

### 4. EfficientNetV2
- **Architecture**: Optimized EfficientNet with progressive learning
- **Why**: Better accuracy/efficiency than EfficientNet-B0
- **Variants**: EfficientNetV2-S (Small)

---

## Hardware Optimization (RTX 3090 Ti)

| Setting | Value | Rationale |
|---------|-------|-----------|
| Batch Size | 64 | 24GB VRAM allows larger batches |
| Mixed Precision | FP16 | 2x speedup on Ampere GPUs |
| Num Workers | 8 | Ryzen 9900X has many threads |
| Pin Memory | True | Faster CPU→GPU transfer |
| cudnn.benchmark | True | Optimize convolutions |
| Persistent Workers | True | Avoid worker respawn overhead |
| Prefetch Factor | 4 | Pre-load batches |

### Expected Training Time
- ~3-5 minutes per epoch with batch_size=64
- 50 epochs × 5 models × 3-5 min = ~12-20 hours total

---

## Training Configuration

```python
PHASE3_CONFIG = {
    "batch_size": 64,          # Increased for RTX 3090 Ti
    "learning_rate": 0.0001,   # Same as Phase 1
    "num_epochs": 50,          # Same as Phase 1
    "optimizer": "AdamW",      # Better for transformers
    "weight_decay": 0.01,      # Regularization for transformers
    "input_size": 224,         # Standard for most models
    "mixed_precision": True,   # FP16 training
}
```

---

## Models Selection

| Model | Parameters | Input Size | Expected Accuracy |
|-------|------------|------------|-------------------|
| ConvNeXt-Tiny | 28M | 224 | 83-85% |
| ConvNeXt-Small | 50M | 224 | 84-86% |
| Swin-Tiny | 28M | 224 | 83-85% |
| Swin-Small | 50M | 224 | 84-86% |
| ViT-B/16 | 86M | 224 | 82-84% |
| EfficientNetV2-S | 22M | 384 | 84-86% |

---

## Success Criteria

Phase 3 is successful if:
1. ✅ At least one advanced model beats DenseNet-169 (82.72%)
2. ✅ Models train without OOM errors
3. ✅ Results are reproducible (SEED=42)

---

## Files to Create

```
ensemble_framework/
├── train_phase3.py              # Main Phase 3 training script
├── checkpoints/phase3/          # Saved model weights
└── results/phase3/
    ├── phase3_results.json      # All metrics
    └── {model}_test_*.npy       # Predictions for Phase 4
```

---

## Implementation Plan

1. **Configure models** with proper classifier heads (Linear + LogSoftmax)
2. **Enable mixed precision** training with GradScaler
3. **Use optimized data loading** with all hardware features
4. **Train each model** for 50 epochs
5. **Save predictions** for Phase 4 ensemble
6. **Compare results** to Phase 1 baselines
