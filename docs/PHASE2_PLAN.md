# Phase 2: Ensemble Methods

## Overview

Phase 2 takes the 5 trained baseline models from Phase 1 and combines them using ensemble techniques to (hopefully) exceed the best individual model's performance.

**Goal:** Beat DenseNet-169's 82.72% accuracy and 0.6378 F1 Macro

---

## What is Ensemble Learning?

Ensemble learning combines multiple models to make better predictions than any single model. The key insight is that **different models make different errors**, so combining them can cancel out individual mistakes.

### Why It Works for GastroVision:
1. **Model Diversity**: Our 5 models have different architectures (DenseNet, ResNet, EfficientNet)
2. **Similar Performance**: All models are within ~2% accuracy (no dominant model)
3. **Class Imbalance**: Ensembles can improve minority class predictions by leveraging different models' strengths

---

## Ensemble Methods to Implement

### 1. Voting Ensembles (No Training Required)

Uses existing model predictions - just combines them differently.

#### a) Hard Voting (Majority Vote)
```
Model 1 predicts: Class A
Model 2 predicts: Class B  
Model 3 predicts: Class A
Model 4 predicts: Class A
Model 5 predicts: Class B

Hard Vote Result: Class A (3 votes vs 2)
```

#### b) Soft Voting (Average Probabilities)
```
Average the probability outputs from all models, then pick highest.
More nuanced than hard voting - considers model confidence.
```

#### c) Weighted Soft Voting
```
Weight better models more heavily:
- DenseNet-169: weight 1.2 (best accuracy)
- DenseNet-121: weight 1.1
- ResNet-50: weight 1.0
- ResNet-152: weight 1.0
- EfficientNet-B0: weight 0.9 (lowest accuracy)
```

### 2. Stacking Ensemble (Requires Training)

Train a "meta-learner" on top of base model predictions.

```
Step 1: Get probability outputs from all 5 models (22 classes × 5 = 110 features)
Step 2: Train a simple classifier (Logistic Regression, XGBoost) on these features
Step 3: Meta-learner learns which models to trust for which classes
```

**Why Stacking Could Be Best:**
- Can learn that DenseNet-169 is better for class X, but ResNet-50 is better for class Y
- Handles class imbalance by learning model strengths per class

---

## Implementation Plan

### Phase 2A: Voting Ensembles
1. Load saved probability predictions from Phase 1
2. Implement hard voting, soft voting, weighted voting
3. Evaluate on test set
4. Compare to best baseline

### Phase 2B: Stacking Ensemble
1. Use validation set to train meta-learner (prevent data leakage)
2. Try different meta-learners:
   - Logistic Regression (simple, interpretable)
   - XGBoost (handles feature interactions)
   - Small Neural Network (if others don't work well)
3. Evaluate on test set

---

## Expected Outcomes

| Method | Expected Accuracy | Reasoning |
|--------|-------------------|-----------|
| Hard Voting | 82-83% | Simple majority may not improve much |
| Soft Voting | 83-84% | Probability averaging usually better |
| Weighted Voting | 83-84% | Slight improvement from weighting |
| **Stacking** | **84-86%** | Best expected - learns model strengths |

---

## Success Criteria

Phase 2 is successful if:
1. ✅ Any ensemble beats 82.72% (best baseline)
2. ✅ F1 Macro improves (>0.64 for better minority class handling)
3. ✅ Results are reproducible (SEED=42)

---

## Files to Create

```
ensemble_framework/
├── train_phase2.py          # Main Phase 2 script
├── results/phase2/
│   ├── voting_results.json   # Voting ensemble metrics
│   ├── stacking_results.json # Stacking ensemble metrics
│   └── phase2_summary.json   # Overall Phase 2 summary
```

---

## Code Preview

```python
# Soft Voting Example
def soft_voting(prob_list):
    """Average probabilities from multiple models."""
    avg_probs = np.mean(prob_list, axis=0)  # Shape: (n_samples, n_classes)
    predictions = np.argmax(avg_probs, axis=1)
    return predictions, avg_probs

# Stacking Example  
def train_stacking(val_probs, val_labels):
    """Train meta-learner on validation predictions."""
    # Concatenate all model probabilities as features
    X = np.concatenate(val_probs, axis=1)  # (n_samples, 110 features)
    
    # Train simple meta-learner
    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(X, val_labels)
    
    return meta_model
```

---

*Ready to implement when you confirm!*
