"""
Phase 1: Baseline Model Training for GastroVision
=================================================
Trains individual baseline models (DenseNet-121, DenseNet-169, ResNet-50, ResNet-152, EfficientNet-B0)
With FIXED SEED for reproducibility.
"""

import os
import sys
import json
import time
import random
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from collections import OrderedDict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef

# ============================================================
# REPRODUCIBILITY - Fixed seed for all random operations
# ============================================================
SEED = 42

def set_seed(seed):
    """Set seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # Disable for reproducibility (slightly slower)
    os.environ['PYTHONHASHSEED'] = str(seed)

# Configuration
TRAIN_DIR = r"d:\gastro-ensampling\ensemble_framework\data\organized\train"
VAL_DIR = r"d:\gastro-ensampling\ensemble_framework\data\organized\val"
TEST_DIR = r"d:\gastro-ensampling\ensemble_framework\data\organized\test"
CHECKPOINT_DIR = r"d:\gastro-ensampling\ensemble_framework\checkpoints\phase1"
RESULTS_DIR = r"d:\gastro-ensampling\ensemble_framework\results\phase1"

# Create directories
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Training hyperparameters
# NOTE: Matches original GastroVision paper exactly
NUM_CLASSES = 22
INPUT_SIZE = 224
BATCH_SIZE = 32  # Exactly as in original paper
NUM_WORKERS = 8  # Optimized for Ryzen 9900X (12 cores) + RTX 3090 Ti - doesn't affect results, only speed
LEARNING_RATE = 0.0001  # Exactly as in original paper
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 50  # Exactly as in original paper

# GastroVision dataset-specific normalization (from original paper)
# Use these for fair comparison with paper results
GASTRO_MEAN = [0.4762, 0.3054, 0.2368]
GASTRO_STD = [0.3345, 0.2407, 0.2164]
# ImageNet defaults (alternative)
# GASTRO_MEAN = [0.485, 0.456, 0.406]
# GASTRO_STD = [0.229, 0.224, 0.225]

# Device setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Performance optimizations (don't affect results, only speed)
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True  # Auto-tune convolution algorithms
    torch.backends.cuda.matmul.allow_tf32 = True  # Faster matrix operations on Ampere GPUs
    torch.backends.cudnn.allow_tf32 = True

# Baseline models as per GastroVision paper
BASELINE_MODELS = [
    "densenet121",
    "densenet169", 
    "resnet50",
    "resnet152",
    "efficientnet_b0"
]


def get_transforms(input_size, is_training=True):
    """Get data transforms matching original GastroVision paper."""
    if is_training:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),  # Match original paper
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(GASTRO_MEAN, GASTRO_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(GASTRO_MEAN, GASTRO_STD)
        ])


def create_model(model_name, num_classes, pretrained=True):
    """Create a model with the specified architecture.
    
    Uses Linear + LogSoftmax classifier to match original GastroVision paper.
    """
    print(f"Creating model: {model_name}")
    
    # Classifier matching paper: Linear -> LogSoftmax
    def make_classifier(in_features):
        return nn.Sequential(
            nn.Linear(in_features, num_classes),
            nn.LogSoftmax(dim=1)
        )
    
    if model_name == "densenet121":
        model = models.densenet121(weights='IMAGENET1K_V1' if pretrained else None)
        model.classifier = make_classifier(model.classifier.in_features)
        
    elif model_name == "densenet169":
        model = models.densenet169(weights='IMAGENET1K_V1' if pretrained else None)
        model.classifier = make_classifier(model.classifier.in_features)
        
    elif model_name == "resnet50":
        model = models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
        model.fc = make_classifier(model.fc.in_features)
        
    elif model_name == "resnet152":
        model = models.resnet152(weights='IMAGENET1K_V2' if pretrained else None)
        model.fc = make_classifier(model.fc.in_features)
        
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights='IMAGENET1K_V1' if pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier = make_classifier(in_features)
        
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        # Non-blocking transfer for overlapped data loading
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # Slightly faster than zero_grad()
        
        # Forward pass (with mixed precision if available)
        if scaler is not None and device.type == 'cuda':
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Progress update every 50 batches
        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    
    # Calculate metrics
    metrics = {
        'loss': epoch_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1_macro': f1_score(all_labels, all_preds, average='macro', zero_division=0),
        'f1_weighted': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
        'precision_macro': precision_score(all_labels, all_preds, average='macro', zero_division=0),
        'recall_macro': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(all_labels, all_preds)
    }
    
    return metrics, all_preds, all_labels, np.array(all_probs)


def train_model(model_name, train_loader, val_loader, device, num_epochs, checkpoint_dir):
    """Train a single model."""
    print(f"\n{'='*60}")
    print(f"Training: {model_name.upper()}")
    print(f"{'='*60}")
    
    # Create model
    model = create_model(model_name, NUM_CLASSES, pretrained=True)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer (matches paper exactly: LogSoftmax + NLLLoss)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=4)  # Paper uses patience=4
    
    # Mixed precision scaler (for GPU)
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    
    # Training loop (no early stopping - train full 50 epochs like paper)
    best_val_acc = 0.0
    best_val_f1 = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_metrics, _, _, _ = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_metrics['loss'])
        
        # Log
        epoch_time = time.time() - epoch_start
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, "
              f"Val F1: {val_metrics['f1_macro']:.4f}")
        print(f"Epoch Time: {epoch_time:.1f}s, LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # History
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        
        # Save best model (no early stopping)
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_val_f1 = val_metrics['f1_macro']
            
            checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'val_f1': best_val_f1,
                'history': history
            }, checkpoint_path)
            print(f"✓ Saved best model (Val Acc: {best_val_acc:.4f})")
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.1f} minutes")
    print(f"Best Val Acc: {best_val_acc:.4f}, Best Val F1: {best_val_f1:.4f}")
    
    # Load best model for final evaluation
    checkpoint = torch.load(os.path.join(checkpoint_dir, f"{model_name}_best.pth"))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, history, best_val_acc, best_val_f1


def evaluate_on_test(model, test_loader, device, class_names=None):
    """Evaluate model on test set."""
    criterion = nn.NLLLoss()
    metrics, preds, labels, probs = validate(model, test_loader, criterion, device)
    return metrics, preds, labels, probs


def main():
    """Main training function."""
    # Set seed FIRST for reproducibility
    set_seed(SEED)
    print("="*70)
    print("PHASE 1: BASELINE MODEL TRAINING")
    print("GastroVision Ensemble Learning Project")
    print("="*70)
    print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Random Seed: {SEED} (for reproducibility)")
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Number of Epochs: {NUM_EPOCHS}")
    print(f"Number of Classes: {NUM_CLASSES}")
    
    # Load datasets
    print("\n" + "-"*40)
    print("Loading datasets...")
    
    train_transform = get_transforms(INPUT_SIZE, is_training=True)
    val_transform = get_transforms(INPUT_SIZE, is_training=False)
    
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_transform)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    
    # Save class names
    class_names = train_dataset.classes
    with open(os.path.join(RESULTS_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)
    
    # Create data loaders (original paper uses shuffle=True, no weighted sampling)
    # Performance settings: pin_memory, persistent_workers, prefetch_factor (don't affect results)
    loader_kwargs = {
        'batch_size': BATCH_SIZE,
        'num_workers': NUM_WORKERS,
        'pin_memory': True if DEVICE.type == 'cuda' else False,
        'persistent_workers': True if NUM_WORKERS > 0 else False,  # Keep workers alive between epochs
        'prefetch_factor': 2 if NUM_WORKERS > 0 else None,  # Prefetch batches
    }
    
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    
    # Train each baseline model
    all_results = {}
    
    # Check which models already have checkpoints AND test results
    trained_models = []
    for model_name in BASELINE_MODELS:
        checkpoint_file = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
        test_results_file = os.path.join(RESULTS_DIR, f"{model_name}_test_probs.npy")
        if os.path.exists(checkpoint_file) and os.path.exists(test_results_file):
            trained_models.append(model_name)
            print(f"✓ {model_name}: checkpoint + test results found")
        elif os.path.exists(checkpoint_file):
            print(f"⚠ {model_name}: checkpoint found but missing test results - will re-evaluate")
        else:
            print(f"⏳ {model_name}: not trained yet")
    
    # Only train models that don't have both checkpoint and test results
    models_to_train = [m for m in BASELINE_MODELS if m not in trained_models]
    
    if not models_to_train:
        print("\n✓ All models already trained!")
        return
    
    print(f"\nModels to train: {models_to_train}")
    
    for model_name in models_to_train:
        try:
            # Train
            model, history, val_acc, val_f1 = train_model(
                model_name, train_loader, val_loader, DEVICE, NUM_EPOCHS, CHECKPOINT_DIR
            )
            
            # Evaluate on test set
            print(f"\nEvaluating {model_name} on test set...")
            test_metrics, test_preds, test_labels, test_probs = evaluate_on_test(
                model, test_loader, DEVICE, class_names
            )
            
            print(f"\nTest Results for {model_name}:")
            print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"  F1 Macro: {test_metrics['f1_macro']:.4f}")
            print(f"  F1 Weighted: {test_metrics['f1_weighted']:.4f}")
            print(f"  Precision: {test_metrics['precision_macro']:.4f}")
            print(f"  Recall: {test_metrics['recall_macro']:.4f}")
            print(f"  MCC: {test_metrics['mcc']:.4f}")
            
            # Store results
            all_results[model_name] = {
                'val_accuracy': val_acc,
                'val_f1': val_f1,
                'test_metrics': test_metrics,
                'history': history
            }
            
            # Save predictions
            np.save(os.path.join(RESULTS_DIR, f"{model_name}_test_preds.npy"), test_preds)
            np.save(os.path.join(RESULTS_DIR, f"{model_name}_test_probs.npy"), test_probs)
            np.save(os.path.join(RESULTS_DIR, f"{model_name}_test_labels.npy"), test_labels)
            
            # Clear memory
            del model
            torch.cuda.empty_cache() if DEVICE.type == 'cuda' else None
            
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save all results
    results_summary = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'device': str(DEVICE),
        'config': {
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_epochs': NUM_EPOCHS,
            'input_size': INPUT_SIZE
        },
        'results': {}
    }
    
    for model_name, result in all_results.items():
        results_summary['results'][model_name] = {
            'val_accuracy': float(result['val_accuracy']),
            'val_f1': float(result['val_f1']),
            'test_accuracy': float(result['test_metrics']['accuracy']),
            'test_f1_macro': float(result['test_metrics']['f1_macro']),
            'test_f1_weighted': float(result['test_metrics']['f1_weighted']),
            'test_precision': float(result['test_metrics']['precision_macro']),
            'test_recall': float(result['test_metrics']['recall_macro']),
            'test_mcc': float(result['test_metrics']['mcc'])
        }
    
    with open(os.path.join(RESULTS_DIR, "phase1_results.json"), "w") as f:
        json.dump(results_summary, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("PHASE 1 TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"\n{'Model':<20} {'Val Acc':<10} {'Test Acc':<10} {'Test F1':<10} {'MCC':<10}")
    print("-"*60)
    for model_name, result in all_results.items():
        print(f"{model_name:<20} {result['val_accuracy']:.4f}     "
              f"{result['test_metrics']['accuracy']:.4f}     "
              f"{result['test_metrics']['f1_macro']:.4f}     "
              f"{result['test_metrics']['mcc']:.4f}")
    
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Checkpoints saved to: {CHECKPOINT_DIR}")
    

if __name__ == "__main__":
    main()
