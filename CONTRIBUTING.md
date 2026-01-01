# Contributing: GPU Training Guide

## Quick Start (ONE COMMAND)

### For M4 MacBook Air
```bash
git clone <repo-url>
cd gastro-ensampling
python setup_and_train.py
```

This script will automatically:
1. ✓ Create virtual environment
2. ✓ Install PyTorch + dependencies
3. ✓ Prompt you to download dataset
4. ✓ Organize data into train/val/test
5. ✓ Train all 5 baseline models

---

## Manual Setup (Alternative)

### 1. Clone and Setup
```bash
git clone <repo-url>
cd gastro-ensampling

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

### 2. Download Dataset
1. Download from https://osf.io/84e7f/
2. Extract to `ensemble_framework/data/Gastrovision-data/`
3. Organize the data:
```bash
python ensemble_framework/organize_data.py
```

### 3. Run Training (ONE COMMAND)
```bash
python run_training.py
```

This will:
- Auto-detect your M4 GPU (MPS)
- Train all 5 baseline models (~50 epochs each)
- Skip any models already trained
- Save results to `ensemble_framework/results/phase1/`

**Expected time**: ~2-4 hours total for all 5 models on M4

### 4. Push Results
```bash
git add -A
git commit -m "Phase 1 complete - M4 MacBook Air"
git push
```

## What Gets Trained

Phase 1 trains these 5 models:
1. DenseNet-121 ✓ (already done)
2. DenseNet-169
3. ResNet-50
4. ResNet-152
5. EfficientNet-B0

## Files That Will Change

After training, these files will be updated:
- `ensemble_framework/results/phase1/phase1_results.json` - metrics for all models

These files are generated but **gitignored** (too large):
- `ensemble_framework/checkpoints/phase1/*.pth` - model weights
- `ensemble_framework/results/phase1/*.npy` - prediction arrays

## Troubleshooting

### "MPS not available"
Make sure you have PyTorch 2.0+ with MPS support:
```bash
pip install --upgrade torch torchvision
```

### Out of Memory
Edit `run_training.py` and reduce batch_size to 16 or 8.

### Training interrupted
Just run `python run_training.py` again - it skips already-trained models.

## Questions?
Contact the repo owner for help.
