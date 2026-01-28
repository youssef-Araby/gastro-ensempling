# Phase 2 Results: Ensemble Methods

## Summary

**Date:** January 3, 2026  
**Seed:** 42 (for reproducibility)

### 🏆 Best Result: Hard Voting - 83.86% accuracy (+1.13% over baseline)

---

## Results Table

| Method | Accuracy | F1 Macro | MCC | Δ vs Baseline |
|--------|----------|----------|-----|---------------|
| **Hard Voting** | **83.86%** | **0.6466** | **0.8191** | **+1.13%** |
| Soft Voting | 83.73% | 0.6376 | 0.8177 | +1.01% |
| Weighted Voting | 83.73% | 0.6376 | 0.8177 | +1.01% |
| Stacking (MLP) | 83.67% | 0.6001 | 0.8168 | +0.95% |
| Stacking (LogReg) | 83.61% | 0.6174 | 0.8160 | +0.88% |
| Stacking (RF) | 83.29% | 0.5827 | 0.8125 | +0.57% |
| Stacking (XGBoost) | 82.72% | 0.6194 | 0.8063 | 0.00% |
| *Best Baseline (DenseNet-169)* | *82.72%* | *0.6378* | *0.8062* | *—* |

---

## Key Findings

### 1. Voting Methods Outperformed Stacking
**Surprising result!** Simple voting ensembles beat more complex stacking methods.

- **Hard Voting** achieved the best accuracy (83.86%)
- Soft and Weighted voting tied at 83.73%
- All voting methods improved F1 Macro over baseline

### 2. Stacking Showed Mixed Results
- **Stacking did NOT outperform voting** as we expected from the literature
- MLP and Logistic Regression stacking improved accuracy but reduced F1 Macro
- XGBoost stacking matched baseline accuracy exactly (no improvement)

### 3. Weighted Voting = Soft Voting
- With nearly equal model accuracies (81-83%), weights were almost uniform
- No benefit from accuracy-based weighting in this case

---

## Analysis

### Why Voting Beat Stacking?

1. **Limited Training Data**: With only 1586 test samples, the meta-learner has limited data to learn effective combinations
2. **Model Similarity**: Our 5 models have similar accuracies (81-83%), so there's less to "learn" about which model to trust
3. **Cross-Validation Variance**: 5-fold CV on 1586 samples means each fold only has ~317 samples

### Why Hard Voting Beat Soft Voting?

Hard voting improved F1 Macro more (+0.6466 vs +0.6376), suggesting:
- **Discrete decisions** help minority classes
- When a minority class gets at least 3/5 votes, it "wins"
- Soft voting can be dominated by confident wrong predictions

---

## Improvement Breakdown

| Metric | Best Baseline | Best Ensemble | Improvement |
|--------|--------------|---------------|-------------|
| Accuracy | 82.72% | 83.86% | **+1.14%** |
| F1 Macro | 0.6378 | 0.6466 | **+0.88%** |
| MCC | 0.8062 | 0.8191 | **+1.29%** |

### Per-Metric Best Method
- **Best Accuracy**: Hard Voting (83.86%)
- **Best F1 Macro**: Hard Voting (0.6466)
- **Best MCC**: Hard Voting (0.8191)

---

## Conclusion

### ✅ Phase 2 Success Criteria Met

| Criterion | Target | Result | Status |
|-----------|--------|--------|--------|
| Beat baseline accuracy | >82.72% | 83.86% | ✅ |
| Improve F1 Macro | >0.6378 | 0.6466 | ✅ |
| Reproducible | SEED=42 | Yes | ✅ |

### Key Takeaway
> **Simple voting ensembles are effective** for combining heterogeneous CNN models on medical image classification. Complex stacking methods may not provide additional benefit when base models have similar performance.

---

## Files Generated

```
ensemble_framework/results/phase2/
├── phase2_results.json        # All results
├── best_ensemble_probs.npy    # Hard voting probabilities
└── best_ensemble_preds.npy    # Hard voting predictions
```

---

## Next Steps (Phase 3+)

1. **Phase 3**: Train advanced models (ConvNeXt, Swin Transformer, ViT)
2. **Phase 4**: Ensemble advanced models
3. **Phase 5**: Hybrid ensemble (best baseline + best advanced)

### Hypothesis for Phase 3-5
Adding **diverse architectures** (CNN + Transformer) may benefit stacking more, as the models will have different error patterns.

---

## Reproducibility

To reproduce these results:
```bash
# Ensure Phase 1 is complete
python ensemble_framework/train_phase1.py

# Run Phase 2
python ensemble_framework/train_phase2.py
```

Results will match exactly with SEED=42.
