#!/usr/bin/env python3
"""
GastroVision Setup & Training Script
=====================================
One command to set everything up and train all models.

Usage:
    python setup_and_train.py

This script will:
1. Check/create virtual environment
2. Install dependencies
3. Download dataset (prompts for manual download if needed)
4. Organize data into train/val/test splits
5. Train all Phase 1 baseline models
"""

import os
import sys
import subprocess
import platform

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(PROJECT_ROOT, "venv")
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "ensemble_framework", "data", "Gastrovision-data")
DATA_ORGANIZED_DIR = os.path.join(PROJECT_ROOT, "ensemble_framework", "data", "organized")
REQUIREMENTS_FILE = os.path.join(PROJECT_ROOT, "requirements.txt")


def print_header(msg):
    print("\n" + "=" * 60)
    print(f"  {msg}")
    print("=" * 60)


def run_command(cmd, check=True):
    """Run a shell command."""
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, check=check)
    return result.returncode == 0


def get_python_executable():
    """Get the correct python executable for this environment."""
    if platform.system() == "Windows":
        venv_python = os.path.join(VENV_DIR, "Scripts", "python.exe")
    else:
        venv_python = os.path.join(VENV_DIR, "bin", "python")
    
    if os.path.exists(venv_python):
        return venv_python
    return sys.executable


def check_venv():
    """Check if virtual environment exists, create if not."""
    print_header("Step 1: Checking Virtual Environment")
    
    if os.path.exists(VENV_DIR):
        print(f"✓ Virtual environment exists at {VENV_DIR}")
        return True
    
    print(f"Creating virtual environment at {VENV_DIR}...")
    if run_command(f"{sys.executable} -m venv {VENV_DIR}"):
        print("✓ Virtual environment created")
        return True
    else:
        print("✗ Failed to create virtual environment")
        return False


def install_dependencies():
    """Install required packages."""
    print_header("Step 2: Installing Dependencies")
    
    python = get_python_executable()
    
    # Upgrade pip first
    run_command(f"{python} -m pip install --upgrade pip", check=False)
    
    # Check if PyTorch is installed with MPS/CUDA support
    print("\nInstalling PyTorch...")
    system = platform.system()
    
    if system == "Darwin":  # macOS
        # Check for Apple Silicon
        machine = platform.machine()
        if machine == "arm64":
            print("Detected Apple Silicon Mac - installing PyTorch with MPS support")
            run_command(f"{python} -m pip install torch torchvision torchaudio")
        else:
            print("Detected Intel Mac")
            run_command(f"{python} -m pip install torch torchvision torchaudio")
    elif system == "Windows":
        print("Detected Windows - installing PyTorch (will use CUDA if available)")
        run_command(f"{python} -m pip install torch torchvision torchaudio")
    else:  # Linux
        print("Detected Linux - installing PyTorch")
        run_command(f"{python} -m pip install torch torchvision torchaudio")
    
    # Install other requirements
    if os.path.exists(REQUIREMENTS_FILE):
        print("\nInstalling other dependencies...")
        run_command(f"{python} -m pip install -r {REQUIREMENTS_FILE}")
    
    print("✓ Dependencies installed")
    return True


def check_dataset():
    """Check if dataset exists, provide download instructions if not."""
    print_header("Step 3: Checking Dataset")
    
    if os.path.exists(DATA_RAW_DIR) and len(os.listdir(DATA_RAW_DIR)) > 5:
        print(f"✓ Dataset found at {DATA_RAW_DIR}")
        return True
    
    print("✗ Dataset not found!")
    print("\n" + "-" * 50)
    print("Please download the GastroVision dataset manually:")
    print("-" * 50)
    print("\n1. Go to: https://osf.io/84e7f/")
    print("2. Download all image folders")
    print(f"3. Extract to: {DATA_RAW_DIR}")
    print("\nThe folder should contain subfolders like:")
    print("   - Accessory tools/")
    print("   - Barrett's esophagus/")
    print("   - Blood in lumen/")
    print("   - ... (27 class folders total)")
    print("\n" + "-" * 50)
    
    input("\nPress ENTER after downloading the dataset to continue...")
    
    # Check again
    if os.path.exists(DATA_RAW_DIR) and len(os.listdir(DATA_RAW_DIR)) > 5:
        print("✓ Dataset found!")
        return True
    else:
        print("✗ Dataset still not found. Please download and try again.")
        return False


def organize_data():
    """Organize data into train/val/test splits."""
    print_header("Step 4: Organizing Data")
    
    # Check if already organized
    train_dir = os.path.join(DATA_ORGANIZED_DIR, "train")
    if os.path.exists(train_dir) and len(os.listdir(train_dir)) > 5:
        print(f"✓ Data already organized at {DATA_ORGANIZED_DIR}")
        return True
    
    print("Organizing data into train/val/test splits...")
    python = get_python_executable()
    organize_script = os.path.join(PROJECT_ROOT, "ensemble_framework", "organize_data.py")
    
    if run_command(f"{python} {organize_script}"):
        print("✓ Data organized successfully")
        return True
    else:
        print("✗ Failed to organize data")
        return False


def train_models():
    """Train all Phase 1 models."""
    print_header("Step 5: Training Models")
    
    python = get_python_executable()
    train_script = os.path.join(PROJECT_ROOT, "run_training.py")
    
    print("Starting training...")
    print("This will train 5 baseline models (DenseNet-121/169, ResNet-50/152, EfficientNet-B0)")
    print("Estimated time on M4 MacBook Air: 2-4 hours\n")
    
    if run_command(f"{python} {train_script}"):
        print("✓ Training complete!")
        return True
    else:
        print("✗ Training failed or interrupted")
        return False


def show_next_steps():
    """Show what to do after training."""
    print_header("✓ All Done!")
    
    print("""
Training complete! Here's what to do next:

1. Check results:
   - Results: ensemble_framework/results/phase1/phase1_results.json
   
2. Commit and push your changes:
   git add -A
   git commit -m "Phase 1 training complete - [your device]"
   git push

3. Let the project owner know you're done!
""")


def main():
    print("\n" + "=" * 60)
    print("  GastroVision Ensemble Learning - Setup & Training")
    print("=" * 60)
    
    # Step 1: Virtual environment
    if not check_venv():
        sys.exit(1)
    
    # Step 2: Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Step 3: Check dataset
    if not check_dataset():
        sys.exit(1)
    
    # Step 4: Organize data
    if not organize_data():
        sys.exit(1)
    
    # Step 5: Train models
    if not train_models():
        sys.exit(1)
    
    # Done!
    show_next_steps()


if __name__ == "__main__":
    main()
