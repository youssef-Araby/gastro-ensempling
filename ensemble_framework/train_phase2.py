"""
Phase 2: Ensemble Methods Training
==================================
Implements ensemble methods using Phase 1 baseline predictions:
- Hard Voting (majority vote)
- Soft Voting (average probabilities)  
- Weighted Voting (accuracy-weighted probabilities)
- Stacking (meta-learner on base model outputs)

Based on: "A comprehensive review on ensemble deep learning: 
Opportunities and challenges" - Mohammed & Kora (2023)

Key insight from paper:
- For heterogeneous ensembles (different architectures), 
  Stacking is the recommended fusion method
- Medical image classification predominantly uses Voting ensembles
"""

import os
import sys
import json
import numpy as np
from datetime import datetime
from pathlib import Path
import random

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Scikit-learn for meta-learners
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, classification_report, confusion_matrix
)

# For reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Paths
RESULTS_DIR = Path(__file__).parent / "results"
PHASE1_DIR = RESULTS_DIR / "phase1"
PHASE2_DIR = RESULTS_DIR / "phase2"
PHASE2_DIR.mkdir(parents=True, exist_ok=True)

# Baseline models from Phase 1
BASELINE_MODELS = [
    "densenet121",
    "densenet169", 
    "resnet50",
    "resnet152",
    "efficientnet_b0"
]


def load_phase1_results():
    """Load Phase 1 predictions and labels."""
    print("=" * 60)
    print("LOADING PHASE 1 PREDICTIONS")
    print("=" * 60)
    
    # Load class names
    with open(PHASE1_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)
    
    # Load Phase 1 results for accuracy values
    with open(PHASE1_DIR / "phase1_results.json", "r") as f:
        phase1_results = json.load(f)
    
    # Load predictions for each model
    all_probs = {}  # Probability predictions (N_samples, N_classes)
    all_preds = {}  # Class predictions (N_samples,)
    labels = None   # Ground truth labels
    accuracies = {} # Test accuracies for weighted voting
    
    for model_name in BASELINE_MODELS:
        probs_file = PHASE1_DIR / f"{model_name}_test_probs.npy"
        preds_file = PHASE1_DIR / f"{model_name}_test_preds.npy"
        labels_file = PHASE1_DIR / f"{model_name}_test_labels.npy"
        
        if not probs_file.exists():
            raise FileNotFoundError(f"Missing predictions for {model_name}")
        
        all_probs[model_name] = np.load(probs_file)
        all_preds[model_name] = np.load(preds_file)
        
        if labels is None:
            labels = np.load(labels_file)
        
        # Get accuracy from Phase 1 results
        accuracies[model_name] = phase1_results["results"][model_name]["test_accuracy"]
        
        print(f"  {model_name}: {all_probs[model_name].shape} predictions, "
              f"accuracy={accuracies[model_name]:.4f}")
    
    print(f"\n  Labels shape: {labels.shape}")
    print(f"  Num classes: {len(class_names)}")
    
    return all_probs, all_preds, labels, accuracies, class_names


def compute_metrics(y_true, y_pred, y_proba=None):
    """Compute comprehensive evaluation metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred)
    }
    return metrics


# ============================================================================
# VOTING ENSEMBLE METHODS
# ============================================================================

def hard_voting(all_preds, labels):
    """
    Hard Voting (Majority Voting)
    
    Each model votes for a class, the class with most votes wins.
    Formula: y = mode([C1(x), C2(x), ..., Cn(x)])
    """
    print("\n" + "=" * 60)
    print("HARD VOTING (Majority)")
    print("=" * 60)
    
    # Stack all predictions: (N_models, N_samples)
    preds_stack = np.stack([all_preds[m] for m in BASELINE_MODELS], axis=0)
    
    # Mode across models (axis 0)
    from scipy import stats
    ensemble_preds, _ = stats.mode(preds_stack, axis=0, keepdims=False)
    ensemble_preds = ensemble_preds.flatten()
    
    metrics = compute_metrics(labels, ensemble_preds)
    
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return ensemble_preds, metrics


def soft_voting(all_probs, labels):
    """
    Soft Voting (Average Probabilities)
    
    Average the probability outputs from all models, pick argmax.
    Formula: y = argmax(mean([P1(x), P2(x), ..., Pn(x)]))
    """
    print("\n" + "=" * 60)
    print("SOFT VOTING (Average Probabilities)")
    print("=" * 60)
    
    # Stack all probabilities: (N_models, N_samples, N_classes)
    probs_stack = np.stack([all_probs[m] for m in BASELINE_MODELS], axis=0)
    
    # Average across models
    avg_probs = np.mean(probs_stack, axis=0)  # (N_samples, N_classes)
    
    # Argmax for final prediction
    ensemble_preds = np.argmax(avg_probs, axis=1)
    
    metrics = compute_metrics(labels, ensemble_preds, avg_probs)
    
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return ensemble_preds, avg_probs, metrics


def weighted_voting(all_probs, labels, accuracies):
    """
    Weighted Voting (Accuracy-Weighted Probabilities)
    
    Weight each model's probability output by its accuracy.
    Formula: y = argmax(sum(wi * Pi(x))) where wi = accuracy_i / sum(accuracies)
    """
    print("\n" + "=" * 60)
    print("WEIGHTED VOTING (Accuracy-Weighted)")
    print("=" * 60)
    
    # Normalize weights to sum to 1
    weights = np.array([accuracies[m] for m in BASELINE_MODELS])
    weights = weights / weights.sum()
    
    print("  Model weights:")
    for model, w in zip(BASELINE_MODELS, weights):
        print(f"    {model}: {w:.4f}")
    
    # Weighted sum of probabilities
    weighted_probs = np.zeros_like(all_probs[BASELINE_MODELS[0]])
    for i, model in enumerate(BASELINE_MODELS):
        weighted_probs += weights[i] * all_probs[model]
    
    # Argmax for final prediction
    ensemble_preds = np.argmax(weighted_probs, axis=1)
    
    metrics = compute_metrics(labels, ensemble_preds, weighted_probs)
    
    print(f"\n  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return ensemble_preds, weighted_probs, metrics


# ============================================================================
# STACKING ENSEMBLE METHODS
# ============================================================================

def prepare_stacking_features(all_probs):
    """
    Prepare feature matrix for stacking meta-learner.
    
    Concatenates probability outputs from all base models.
    Shape: (N_samples, N_models * N_classes) = (N_samples, 5 * 22) = (N_samples, 110)
    """
    features = np.concatenate(
        [all_probs[m] for m in BASELINE_MODELS], 
        axis=1
    )
    return features


def stacking_logistic_regression(all_probs, labels, class_names):
    """
    Stacking with Logistic Regression Meta-Learner
    
    Uses probability outputs from all 5 models (110 features) 
    as input to a logistic regression classifier.
    """
    print("\n" + "=" * 60)
    print("STACKING (Logistic Regression Meta-Learner)")
    print("=" * 60)
    
    # Prepare features
    X = prepare_stacking_features(all_probs)
    y = labels
    
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  (5 models × 22 classes = 110 features)")
    
    # Split into train/test for meta-learner (using stratified split)
    from sklearn.model_selection import StratifiedKFold
    
    # Use 5-fold cross-validation for more robust evaluation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    all_preds = np.zeros_like(y)
    all_proba = np.zeros((len(y), len(class_names)))
    
    print("\n  Training with 5-fold cross-validation...")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Train meta-learner
        meta_learner = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=SEED
        )
        meta_learner.fit(X_train, y_train)
        
        # Predict on held-out fold
        all_preds[test_idx] = meta_learner.predict(X_test)
        all_proba[test_idx] = meta_learner.predict_proba(X_test)
        
        fold_acc = accuracy_score(y_test, all_preds[test_idx])
        print(f"    Fold {fold+1}: {fold_acc:.4f}")
    
    # Compute metrics on all predictions
    metrics = compute_metrics(y, all_preds, all_proba)
    
    print(f"\n  Overall Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return all_preds, all_proba, metrics


def stacking_mlp(all_probs, labels, class_names):
    """
    Stacking with MLP Meta-Learner
    
    Neural network meta-learner for potentially better non-linear combinations.
    """
    print("\n" + "=" * 60)
    print("STACKING (MLP Meta-Learner)")
    print("=" * 60)
    
    X = prepare_stacking_features(all_probs)
    y = labels
    
    print(f"  Feature matrix shape: {X.shape}")
    
    from sklearn.model_selection import StratifiedKFold
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    all_preds = np.zeros_like(y)
    all_proba = np.zeros((len(y), len(class_names)))
    
    print("\n  Training with 5-fold cross-validation...")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        meta_learner = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=SEED,
            learning_rate_init=0.001
        )
        meta_learner.fit(X_train, y_train)
        
        all_preds[test_idx] = meta_learner.predict(X_test)
        all_proba[test_idx] = meta_learner.predict_proba(X_test)
        
        fold_acc = accuracy_score(y_test, all_preds[test_idx])
        print(f"    Fold {fold+1}: {fold_acc:.4f}")
    
    metrics = compute_metrics(y, all_preds, all_proba)
    
    print(f"\n  Overall Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return all_preds, all_proba, metrics


def stacking_random_forest(all_probs, labels, class_names):
    """
    Stacking with Random Forest Meta-Learner
    
    Tree-based meta-learner for handling feature interactions.
    """
    print("\n" + "=" * 60)
    print("STACKING (Random Forest Meta-Learner)")
    print("=" * 60)
    
    X = prepare_stacking_features(all_probs)
    y = labels
    
    print(f"  Feature matrix shape: {X.shape}")
    
    from sklearn.model_selection import StratifiedKFold
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    all_preds = np.zeros_like(y)
    all_proba = np.zeros((len(y), len(class_names)))
    
    print("\n  Training with 5-fold cross-validation...")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        meta_learner = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1
        )
        meta_learner.fit(X_train, y_train)
        
        all_preds[test_idx] = meta_learner.predict(X_test)
        all_proba[test_idx] = meta_learner.predict_proba(X_test)
        
        fold_acc = accuracy_score(y_test, all_preds[test_idx])
        print(f"    Fold {fold+1}: {fold_acc:.4f}")
    
    metrics = compute_metrics(y, all_preds, all_proba)
    
    print(f"\n  Overall Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return all_preds, all_proba, metrics


def stacking_xgboost(all_probs, labels, class_names):
    """
    Stacking with XGBoost Meta-Learner
    
    Gradient boosting meta-learner - often the best performing.
    """
    print("\n" + "=" * 60)
    print("STACKING (XGBoost Meta-Learner)")
    print("=" * 60)
    
    try:
        from xgboost import XGBClassifier
        use_xgb = True
    except ImportError:
        print("  XGBoost not installed, using GradientBoosting instead")
        use_xgb = False
    
    X = prepare_stacking_features(all_probs)
    y = labels
    
    print(f"  Feature matrix shape: {X.shape}")
    
    from sklearn.model_selection import StratifiedKFold
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    all_preds = np.zeros_like(y)
    all_proba = np.zeros((len(y), len(class_names)))
    
    print("\n  Training with 5-fold cross-validation...")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        if use_xgb:
            meta_learner = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                use_label_encoder=False,
                eval_metric='mlogloss',
                verbosity=0
            )
        else:
            meta_learner = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=SEED
            )
        
        meta_learner.fit(X_train, y_train)
        
        all_preds[test_idx] = meta_learner.predict(X_test)
        all_proba[test_idx] = meta_learner.predict_proba(X_test)
        
        fold_acc = accuracy_score(y_test, all_preds[test_idx])
        print(f"    Fold {fold+1}: {fold_acc:.4f}")
    
    metrics = compute_metrics(y, all_preds, all_proba)
    
    print(f"\n  Overall Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  MCC:       {metrics['mcc']:.4f}")
    
    return all_preds, all_proba, metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def print_summary(results, best_baseline_acc=0.8272):
    """Print summary comparison table."""
    print("\n")
    print("=" * 70)
    print("PHASE 2 RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<35} {'Accuracy':<12} {'F1 Macro':<12} {'MCC':<12} {'Δ Acc':<10}")
    print("-" * 70)
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for method, metrics in sorted_results:
        delta = (metrics['accuracy'] - best_baseline_acc) * 100
        delta_str = f"+{delta:.2f}%" if delta > 0 else f"{delta:.2f}%"
        print(f"{method:<35} {metrics['accuracy']:.4f}       {metrics['f1_macro']:.4f}       "
              f"{metrics['mcc']:.4f}       {delta_str}")
    
    print("-" * 70)
    print(f"Best baseline (DenseNet-169):      {best_baseline_acc:.4f}")
    
    # Find best ensemble
    best_method = sorted_results[0][0]
    best_acc = sorted_results[0][1]['accuracy']
    improvement = (best_acc - best_baseline_acc) * 100
    
    print(f"\nBest ensemble: {best_method}")
    print(f"Improvement over baseline: +{improvement:.2f}%")


def main():
    """Run all Phase 2 ensemble experiments."""
    print("\n" + "=" * 70)
    print("PHASE 2: ENSEMBLE METHODS")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Seed: {SEED}")
    
    # Load Phase 1 predictions
    all_probs, all_preds, labels, accuracies, class_names = load_phase1_results()
    
    # Best baseline accuracy for comparison
    best_baseline_acc = max(accuracies.values())
    best_baseline_model = max(accuracies, key=accuracies.get)
    print(f"\nBest baseline: {best_baseline_model} ({best_baseline_acc:.4f})")
    
    # Store all results
    results = {}
    
    # ========================================
    # VOTING ENSEMBLES
    # ========================================
    
    # Hard Voting
    hard_preds, hard_metrics = hard_voting(all_preds, labels)
    results["Hard Voting"] = hard_metrics
    
    # Soft Voting
    soft_preds, soft_probs, soft_metrics = soft_voting(all_probs, labels)
    results["Soft Voting"] = soft_metrics
    
    # Weighted Voting
    weighted_preds, weighted_probs, weighted_metrics = weighted_voting(
        all_probs, labels, accuracies
    )
    results["Weighted Voting"] = weighted_metrics
    
    # ========================================
    # STACKING ENSEMBLES
    # ========================================
    
    # Stacking with Logistic Regression
    lr_preds, lr_probs, lr_metrics = stacking_logistic_regression(
        all_probs, labels, class_names
    )
    results["Stacking (Logistic Reg.)"] = lr_metrics
    
    # Stacking with MLP
    mlp_preds, mlp_probs, mlp_metrics = stacking_mlp(
        all_probs, labels, class_names
    )
    results["Stacking (MLP)"] = mlp_metrics
    
    # Stacking with Random Forest
    rf_preds, rf_probs, rf_metrics = stacking_random_forest(
        all_probs, labels, class_names
    )
    results["Stacking (Random Forest)"] = rf_metrics
    
    # Stacking with XGBoost
    xgb_preds, xgb_probs, xgb_metrics = stacking_xgboost(
        all_probs, labels, class_names
    )
    results["Stacking (XGBoost)"] = xgb_metrics
    
    # ========================================
    # SUMMARY
    # ========================================
    
    print_summary(results, best_baseline_acc)
    
    # Save results
    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "baseline_models": BASELINE_MODELS,
        "best_baseline": {
            "model": best_baseline_model,
            "accuracy": best_baseline_acc
        },
        "results": results
    }
    
    output_file = PHASE2_DIR / "phase2_results.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Save best ensemble predictions
    best_method = max(results, key=lambda x: results[x]['accuracy'])
    print(f"\nBest method: {best_method}")
    
    # Save the best ensemble's predictions
    if "Soft" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", soft_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", soft_preds)
    elif "Weighted" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", weighted_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", weighted_preds)
    elif "Logistic" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", lr_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", lr_preds)
    elif "MLP" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", mlp_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", mlp_preds)
    elif "Random Forest" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", rf_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", rf_preds)
    elif "XGBoost" in best_method:
        np.save(PHASE2_DIR / "best_ensemble_probs.npy", xgb_probs)
        np.save(PHASE2_DIR / "best_ensemble_preds.npy", xgb_preds)
    
    print(f"\nPhase 2 complete!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return results


if __name__ == "__main__":
    main()
