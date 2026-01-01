# GastroVision Ensemble Learning Framework
# =========================================
# A comprehensive framework for medical image classification using ensemble deep learning.
# 
# Project Structure:
# - ensemble_framework/
#   - config.py           # Configuration and hyperparameters
#   - models/             # Model architectures and ensemble methods
#   - data/               # Data loading and augmentation
#   - training/           # Training utilities
#   - evaluation/         # Metrics and visualization
#   - run_experiments.py  # Main experiment runner
#
# Quick Start:
# 1. Download GastroVision dataset from https://osf.io/84e7f/
# 2. Organize data into train/val/test folders
# 3. Update paths in config.py
# 4. Run experiments: python run_experiments.py --train_dir ... --val_dir ...
#
# Phases:
# - Phase 1: Train baseline models (DenseNet, ResNet, EfficientNet)
# - Phase 2: Apply ensemble techniques to baseline models
# - Phase 3: Train advanced models (ConvNeXt, Swin, ViT)
# - Phase 4: Apply ensemble techniques to advanced models
# - Phase 5: Create hybrid ensemble from best models
