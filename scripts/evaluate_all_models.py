"""Evaluate all Phase 1 models and display results."""
import numpy as np
import json
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef

RESULTS_DIR = r'd:\gastro-ensampling\ensemble_framework\results\phase1'
models = ['densenet121', 'densenet169', 'resnet50', 'resnet152', 'efficientnet_b0']

print('=' * 75)
print('PHASE 1 BASELINE RESULTS - ALL MODELS')
print('=' * 75)
print(f"{'Model':<20} {'Test Acc':<12} {'F1 Macro':<12} {'F1 Weighted':<14} {'MCC':<12}")
print('-' * 75)

all_results = {}
for model in models:
    try:
        preds = np.load(f'{RESULTS_DIR}/{model}_test_preds.npy')
        labels = np.load(f'{RESULTS_DIR}/{model}_test_labels.npy')
        
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average='macro')
        f1_weighted = f1_score(labels, preds, average='weighted')
        mcc = matthews_corrcoef(labels, preds)
        prec = precision_score(labels, preds, average='macro')
        rec = recall_score(labels, preds, average='macro')
        
        print(f"{model:<20} {acc:<12.4f} {f1_macro:<12.4f} {f1_weighted:<14.4f} {mcc:<12.4f}")
        
        all_results[model] = {
            'test_accuracy': float(acc),
            'test_f1_macro': float(f1_macro),
            'test_f1_weighted': float(f1_weighted),
            'test_precision': float(prec),
            'test_recall': float(rec),
            'test_mcc': float(mcc)
        }
    except Exception as e:
        print(f"{model:<20} ERROR: {e}")

print('-' * 75)

# Find best models by different metrics
best_acc = max(all_results.items(), key=lambda x: x[1]['test_accuracy'])
best_f1 = max(all_results.items(), key=lambda x: x[1]['test_f1_macro'])
best_mcc = max(all_results.items(), key=lambda x: x[1]['test_mcc'])

print(f"\nBest by Accuracy:  {best_acc[0]} ({best_acc[1]['test_accuracy']:.4f})")
print(f"Best by F1 Macro:  {best_f1[0]} ({best_f1[1]['test_f1_macro']:.4f})")
print(f"Best by MCC:       {best_mcc[0]} ({best_mcc[1]['test_mcc']:.4f})")

# Update the results JSON with all models
results_file = f'{RESULTS_DIR}/phase1_results.json'
try:
    with open(results_file, 'r') as f:
        existing = json.load(f)
except:
    existing = {'results': {}}

existing['results'] = all_results
with open(results_file, 'w') as f:
    json.dump(existing, f, indent=2)

print(f"\n✓ Results saved to {results_file}")
