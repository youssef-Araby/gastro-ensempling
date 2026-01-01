#!/usr/bin/env python3
"""
Quick Start Training Script for Collaborators
==============================================
Run this single file to train all Phase 1 baseline models.

For M4 MacBook Air:
    python run_training.py

The script will:
1. Auto-detect MPS (Apple Silicon GPU) or CUDA or CPU
2. Train all 5 baseline models (DenseNet-121/169, ResNet-50/152, EfficientNet-B0)
3. Skip any models that are already trained
4. Save results to ensemble_framework/results/phase1/
5. Save checkpoints to ensemble_framework/checkpoints/phase1/

After training completes, commit and push:
    git add -A
    git commit -m "Phase 1 training complete - [your device info]"
    git push
"""

import os
import sys

# Add project to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import torch


def detect_device():
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        print(f"✓ Using CUDA GPU: {device_name}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Using Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("⚠ Using CPU (training will be slow)")
    return device


def main():
    print("=" * 60)
    print("GastroVision Phase 1 Training")
    print("=" * 60)
    
    # Detect device
    device = detect_device()
    
    # Check data exists
    data_dir = os.path.join(PROJECT_ROOT, "ensemble_framework", "data", "organized")
    train_dir = os.path.join(data_dir, "train")
    
    if not os.path.exists(train_dir):
        print(f"\n✗ ERROR: Training data not found at {train_dir}")
        print("\nPlease download the dataset:")
        print("  1. Download from https://osf.io/84e7f/")
        print("  2. Extract to ensemble_framework/data/Gastrovision-data/")
        print("  3. Run: python ensemble_framework/organize_data.py")
        sys.exit(1)
    
    # Count classes
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    print(f"✓ Found {len(classes)} classes in training data\n")
    
    # Import and configure training module
    import ensemble_framework.train_phase1 as train_module
    
    # Override device
    train_module.DEVICE = device
    
    # Set optimal settings based on device
    if device.type == "mps":
        # M4 MacBook Air optimal settings
        train_module.BATCH_SIZE = 32
        train_module.NUM_WORKERS = 4
        train_module.NUM_EPOCHS = 50
        print("Using M4 optimized settings: batch=32, epochs=50")
    elif device.type == "cuda":
        train_module.BATCH_SIZE = 32
        train_module.NUM_WORKERS = 4
        train_module.NUM_EPOCHS = 50
        print("Using CUDA settings: batch=32, epochs=50")
    else:
        # CPU settings (slower)
        train_module.BATCH_SIZE = 8
        train_module.NUM_WORKERS = 0
        train_module.NUM_EPOCHS = 10
        print("Using CPU settings: batch=8, epochs=10")
    
    # Run training
    print("\n" + "-" * 60)
    train_module.main()
    
    print("\n" + "=" * 60)
    print("✓ Training session complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  git add -A")
    print('  git commit -m "Phase 1 training complete"')
    print("  git push")


if __name__ == "__main__":
    main()
