# GastroVision Ensemble Learning Framework - AI Instructions

## Project Overview
Medical image classification framework for gastrointestinal endoscopy images using ensemble deep learning. Implements a 5-phase research approach from baseline models to hybrid ensembles. **Built on top of the original GastroVision paper** (source code in `GastroVision/Source/`).

## Current Status
- **Phase 1**: ✅ COMPLETE - All 5 baseline models trained with SEED=42
- **Phase 2**: ✅ COMPLETE - Ensemble methods (Voting, Stacking)
- Best baseline: DenseNet-169 (82.72% accuracy, 0.6378 F1 Macro)
- Best ensemble: Hard Voting (83.86% accuracy, 0.6466 F1 Macro) → **+1.14%**

## Architecture & Data Flow

```
├── ensemble_framework/
│   ├── train_phase1.py     # Phase 1: Baseline training (COMPLETE)
│   ├── train_phase2.py     # Phase 2: Ensemble methods (TODO)
│   ├── config.py           # Central config: models, hyperparams, phases
│   ├── organize_data.py    # Raw data → train/val/test splits
│   ├── models/
│   │   ├── model_factory.py     # Creates all backbones
│   │   └── ensemble_methods.py  # Voting, Stacking implementations
│   ├── data/
│   │   └── data_utils.py        # DataLoaders, transforms
│   ├── checkpoints/phase1/      # Trained model weights (.pth)
│   └── results/phase1/          # Predictions (.npy) and metrics
├── scripts/                     # Utility scripts
├── docs/                        # Documentation (PHASE1_RESULTS.md)
└── GastroVision/               # Original paper code (reference)
```

## Critical Patterns

### Reproducibility (IMPORTANT)
All training uses SEED=42 for reproducibility:
```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
```

### Model Classifier Heads (matches paper)
All models use `Linear + LogSoftmax` classifier with `NLLLoss`:
```python
nn.Sequential(nn.Linear(in_features, 22), nn.LogSoftmax(dim=1))
```
- `CLASS_NAMES` contains 22 classes (filtered to >5 samples from original 27)

### Excluded Classes (from original 27)
These 5 classes have ≤5 samples and are excluded from training:
- Angiectasia
- Erythema
- Esophageal varices
- Resection margins
- Ulcer

### Transforms Pattern
Uses **original GastroVision paper settings** for fair comparison:
- Normalization: `mean=[0.4762, 0.3054, 0.2368], std=[0.3345, 0.2407, 0.2164]` (dataset-specific)
- Training: Resize(224) → RandomRotation(15) → RandomHorizontalFlip → Normalize
- Validation: Resize(224) → Normalize (NO augmentation)

### Training Configuration (matches original paper)
- Learning rate: 0.0001
- Optimizer: AdamW (paper used Adam)
- Epochs: 50 (GPU) / 10 (CPU testing)
- Batch size: 32 (GPU) / 8 (CPU)
- **Added improvements**: WeightedRandomSampler, early stopping, LR scheduler

## Development Workflow

### Data Setup (one-time)
```bash
# Download data from https://osf.io/84e7f/ to data/Gastrovision-data/
python ensemble_framework/organize_data.py
# Creates data/organized/{train,val,test}/<class_folders>/
```

### Training Commands
```bash
# Quick test (CPU, 10 epochs) - use train_phase1.py
python ensemble_framework/train_phase1.py

# Full experiments - use run_experiments.py
python ensemble_framework/run_experiments.py --phase 1  # Baseline models
python ensemble_framework/run_experiments.py --phase 2  # Ensemble baseline
```

### Key Config Locations
- Hyperparameters: `TRAINING_CONFIG` in [config.py](ensemble_framework/config.py#L156-L170)
- Model definitions: `BASELINE_MODELS`, `ADVANCED_MODELS` dicts in config.py
- Research phases: `EXPERIMENT_PHASES` dict in config.py

## Conventions

### Results & Checkpoints
- Checkpoints: `checkpoints/phase{N}/{model}_best.pth`
- Results: `results/phase{N}/phase{N}_results.json`
- Predictions saved as `.npy` files: `{model}_test_probs.npy`, `{model}_test_preds.npy`

### Metrics Priority
For medical imaging, use these metrics (not just accuracy):
1. **MCC** (Matthews Correlation Coefficient) - handles imbalance
2. **F1 Macro** - equal weight to all classes
3. **AUC-ROC** - requires probability outputs

### Phase Progression
1. Phase 1: Train baseline models individually (DenseNet-121/169, ResNet-50/152, EfficientNet-B0)
2. Phase 2: Ensemble baselines (Voting → Stacking produces best results)
3. Phase 3: Advanced models (ConvNeXt, Swin, ViT)
4. Phase 4: Ensemble advanced models
5. Phase 5: Hybrid (best baseline + advanced combined)

## Integration Points

### Adding New Models
1. Add to `BASELINE_MODELS` or `ADVANCED_MODELS` in config.py
2. Add classifier head modification in `ModelFactory.create_model()`
3. Specify `input_size` (224 for most, 384/480 for EfficientNetV2)

### Ensemble Configuration
Ensemble methods in [ensemble_methods.py](ensemble_framework/models/ensemble_methods.py):
- `VotingEnsemble`: soft/hard/weighted voting
- `StackingEnsemble`: uses sklearn meta-learners (LogisticRegression, XGBoost)
- `BaggingEnsemble`: bootstrap sampling with configurable ratio
- `BoostingEnsemble`: sample weighting based on errors

## Windows-Specific Notes
- Use `num_workers=0` in DataLoader for stability
- Paths use raw strings: `r"d:\gastro-ensampling\..."`
- Mixed precision (`autocast`, `GradScaler`) works on CPU but slower

## macOS Apple Silicon (M4) Notes
- Use `device = torch.device("mps")` for GPU acceleration
- Mixed precision NOT supported on MPS yet - set `mixed_precision=False`
- Optimal batch size: 32 (M4 has good unified memory)
- `num_workers=4` works well

## External Resources
- Dataset: https://osf.io/84e7f/
- Original paper split: `GastroVision/Split/{train,validate,test}.csv`
- Metadata: `GastroVision/GastroVision_metadata.csv`
