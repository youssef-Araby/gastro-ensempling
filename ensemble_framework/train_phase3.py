"""
Phase 3: Advanced Model Training for GastroVision
=================================================
Trains advanced/modern architectures:
- ConvNeXt (Tiny, Small)
- Swin Transformer (Tiny, Small)
- Vision Transformer (ViT-B/16)
- EfficientNetV2-S

Optimized for RTX 3090 Ti (24GB VRAM):
- Batch size 64 (or 32 for large models)
- Mixed precision FP16 training
- Optimized data loading
"""

import os
import sys
import json
import time
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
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
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# ============================================================
# CONFIGURATION
# ============================================================
TRAIN_DIR = Path(r"d:\gastro-ensampling\ensemble_framework\data\organized\train")
VAL_DIR = Path(r"d:\gastro-ensampling\ensemble_framework\data\organized\val")
TEST_DIR = Path(r"d:\gastro-ensampling\ensemble_framework\data\organized\test")
CHECKPOINT_DIR = Path(r"d:\gastro-ensampling\ensemble_framework\checkpoints\phase3")
RESULTS_DIR = Path(r"d:\gastro-ensampling\ensemble_framework\results\phase3")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Training hyperparameters
NUM_CLASSES = 22
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.01  # Higher for transformers
NUM_EPOCHS = 50

# GastroVision dataset-specific normalization
GASTRO_MEAN = [0.4762, 0.3054, 0.2368]
GASTRO_STD = [0.3345, 0.2407, 0.2164]

# Device and hardware optimization
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# HARDWARE OPTIMIZATION for RTX 3090 Ti
# ============================================================
# Detect GPU and set optimal parameters
if DEVICE.type == 'cuda':
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {GPU_NAME} ({GPU_MEMORY:.1f} GB)")
    
    # Enable performance optimizations
    torch.backends.cudnn.benchmark = True  # Auto-tune convolutions
    torch.backends.cuda.matmul.allow_tf32 = True  # Tensor cores for matrix ops
    torch.backends.cudnn.allow_tf32 = True  # Tensor cores for convolutions
    
    # Set batch size based on available VRAM
    if GPU_MEMORY >= 20:  # RTX 3090/4090 class
        DEFAULT_BATCH_SIZE = 64
        LARGE_MODEL_BATCH_SIZE = 32  # For ViT and larger models
        NUM_WORKERS = 8
    elif GPU_MEMORY >= 10:  # RTX 3080 class
        DEFAULT_BATCH_SIZE = 32
        LARGE_MODEL_BATCH_SIZE = 16
        NUM_WORKERS = 6
    else:
        DEFAULT_BATCH_SIZE = 16
        LARGE_MODEL_BATCH_SIZE = 8
        NUM_WORKERS = 4
else:
    DEFAULT_BATCH_SIZE = 8
    LARGE_MODEL_BATCH_SIZE = 4
    NUM_WORKERS = 0
    GPU_NAME = "CPU"
    GPU_MEMORY = 0

# ============================================================
# ADVANCED MODELS CONFIGURATION
# ============================================================
ADVANCED_MODELS = {
    "convnext_tiny": {
        "constructor": lambda: models.convnext_tiny(weights='IMAGENET1K_V1'),
        "classifier_attr": "classifier",
        "classifier_idx": 2,  # classifier[2] is the Linear layer
        "input_size": 224,
        "batch_size": DEFAULT_BATCH_SIZE,
    },
    "convnext_small": {
        "constructor": lambda: models.convnext_small(weights='IMAGENET1K_V1'),
        "classifier_attr": "classifier",
        "classifier_idx": 2,
        "input_size": 224,
        "batch_size": DEFAULT_BATCH_SIZE,
    },
    "swin_t": {
        "constructor": lambda: models.swin_t(weights='IMAGENET1K_V1'),
        "classifier_attr": "head",
        "classifier_idx": None,  # head is directly the Linear layer
        "input_size": 224,
        "batch_size": DEFAULT_BATCH_SIZE,
    },
    "swin_s": {
        "constructor": lambda: models.swin_s(weights='IMAGENET1K_V1'),
        "classifier_attr": "head",
        "classifier_idx": None,
        "input_size": 224,
        "batch_size": LARGE_MODEL_BATCH_SIZE,  # Larger model, smaller batch
    },
    "vit_b_16": {
        "constructor": lambda: models.vit_b_16(weights='IMAGENET1K_V1'),
        "classifier_attr": "heads",
        "classifier_idx": 0,  # heads[0] is the Linear layer (actually heads.head)
        "input_size": 224,
        "batch_size": LARGE_MODEL_BATCH_SIZE,  # Large model
    },
    "efficientnet_v2_s": {
        "constructor": lambda: models.efficientnet_v2_s(weights='IMAGENET1K_V1'),
        "classifier_attr": "classifier",
        "classifier_idx": 1,  # classifier[1] is the Linear layer
        "input_size": 384,  # EfficientNetV2-S uses 384
        "batch_size": LARGE_MODEL_BATCH_SIZE,  # Larger input size
    },
}


def get_transforms(input_size, is_training=True):
    """Get data transforms matching original GastroVision paper."""
    if is_training:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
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


def create_advanced_model(model_name, num_classes):
    """Create an advanced model with proper classifier head."""
    config = ADVANCED_MODELS[model_name]
    
    print(f"Creating model: {model_name}")
    model = config["constructor"]()
    
    # Get the classifier layer info
    classifier_attr = config["classifier_attr"]
    classifier_idx = config["classifier_idx"]
    
    # Create new classifier head: Linear + LogSoftmax (matches paper)
    def make_classifier(in_features):
        return nn.Sequential(
            nn.Linear(in_features, num_classes),
            nn.LogSoftmax(dim=1)
        )
    
    # Replace classifier based on model architecture
    if model_name.startswith("convnext"):
        # ConvNeXt: classifier is Sequential, [2] is the Linear layer
        old_classifier = getattr(model, classifier_attr)
        in_features = old_classifier[classifier_idx].in_features
        # Replace entire classifier Sequential
        new_classifier = nn.Sequential(
            old_classifier[0],  # LayerNorm
            old_classifier[1],  # Flatten
            make_classifier(in_features)
        )
        # Flatten the nested Sequential
        new_classifier = nn.Sequential(
            old_classifier[0],  # LayerNorm
            old_classifier[1],  # Flatten  
            nn.Linear(in_features, num_classes),
            nn.LogSoftmax(dim=1)
        )
        setattr(model, classifier_attr, new_classifier)
        
    elif model_name.startswith("swin"):
        # Swin: head is directly a Linear layer
        in_features = getattr(model, classifier_attr).in_features
        setattr(model, classifier_attr, make_classifier(in_features))
        
    elif model_name.startswith("vit"):
        # ViT: heads is a Sequential with head inside
        in_features = model.heads.head.in_features
        model.heads = make_classifier(in_features)
        
    elif model_name.startswith("efficientnet_v2"):
        # EfficientNetV2: classifier is Sequential, [1] is Linear
        old_classifier = getattr(model, classifier_attr)
        in_features = old_classifier[classifier_idx].in_features
        new_classifier = nn.Sequential(
            old_classifier[0],  # Dropout
            nn.Linear(in_features, num_classes),
            nn.LogSoftmax(dim=1)
        )
        setattr(model, classifier_attr, new_classifier)
    
    return model


def get_dataloader(dataset, batch_size, shuffle=True, is_train=True):
    """Create optimized DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True if NUM_WORKERS > 0 else False,
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
        drop_last=is_train  # Drop incomplete batches during training
    )


def train_epoch(model, dataloader, criterion, optimizer, device, scaler):
    """Train for one epoch with mixed precision."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed precision forward pass
        with autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        # Mixed precision backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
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
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            # Convert LogSoftmax output to probabilities
            probs = torch.exp(outputs)  # LogSoftmax -> Softmax
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    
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


def train_model(model_name, device, num_epochs):
    """Train a single advanced model."""
    print(f"\n{'='*70}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"{'='*70}")
    
    config = ADVANCED_MODELS[model_name]
    input_size = config["input_size"]
    batch_size = config["batch_size"]
    
    print(f"Input size: {input_size}")
    print(f"Batch size: {batch_size}")
    
    # Create datasets with model-specific transforms
    train_transform = get_transforms(input_size, is_training=True)
    val_transform = get_transforms(input_size, is_training=False)
    
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_transform)
    
    # Create dataloaders
    train_loader = get_dataloader(train_dataset, batch_size, shuffle=True, is_train=True)
    val_loader = get_dataloader(val_dataset, batch_size, shuffle=False, is_train=False)
    test_loader = get_dataloader(test_dataset, batch_size, shuffle=False, is_train=False)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create model
    model = create_advanced_model(model_name, NUM_CLASSES)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.NLLLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Mixed precision scaler
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    
    # Training loop
    best_val_acc = 0.0
    best_val_f1 = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_metrics, _, _, _ = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, "
              f"Val F1: {val_metrics['f1_macro']:.4f}")
        print(f"Time: {epoch_time:.1f}s, LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # History
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_val_f1 = val_metrics['f1_macro']
            
            checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"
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
    
    # Load best model for test evaluation
    checkpoint = torch.load(CHECKPOINT_DIR / f"{model_name}_best.pth", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics, test_preds, test_labels, test_probs = validate(model, test_loader, criterion, device)
    
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1 Macro: {test_metrics['f1_macro']:.4f}")
    print(f"Test MCC: {test_metrics['mcc']:.4f}")
    
    # Save predictions for Phase 4 ensemble
    np.save(RESULTS_DIR / f"{model_name}_test_probs.npy", test_probs)
    np.save(RESULTS_DIR / f"{model_name}_test_preds.npy", test_preds)
    np.save(RESULTS_DIR / f"{model_name}_test_labels.npy", test_labels)
    
    return {
        'model_name': model_name,
        'val_accuracy': best_val_acc,
        'val_f1': best_val_f1,
        'test_accuracy': test_metrics['accuracy'],
        'test_f1_macro': test_metrics['f1_macro'],
        'test_f1_weighted': test_metrics['f1_weighted'],
        'test_precision': test_metrics['precision_macro'],
        'test_recall': test_metrics['recall_macro'],
        'test_mcc': test_metrics['mcc'],
        'training_time_min': total_time / 60,
        'total_params': total_params
    }


def main():
    """Main training function for Phase 3."""
    set_seed(SEED)
    
    print("=" * 70)
    print("PHASE 3: ADVANCED MODEL TRAINING")
    print("GastroVision Ensemble Learning Project")
    print("=" * 70)
    print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Random Seed: {SEED}")
    print(f"Device: {DEVICE} ({GPU_NAME})")
    print(f"GPU Memory: {GPU_MEMORY:.1f} GB")
    print(f"Default Batch Size: {DEFAULT_BATCH_SIZE}")
    print(f"Large Model Batch Size: {LARGE_MODEL_BATCH_SIZE}")
    print(f"Num Workers: {NUM_WORKERS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Mixed Precision: Enabled")
    
    # Models to train
    models_to_train = list(ADVANCED_MODELS.keys())
    print(f"\nModels to train: {models_to_train}")
    
    # Check for already trained models
    already_trained = []
    for model_name in models_to_train:
        if (CHECKPOINT_DIR / f"{model_name}_best.pth").exists():
            already_trained.append(model_name)
    
    if already_trained:
        print(f"\nAlready trained: {already_trained}")
        print("Skipping these models. Delete checkpoints to retrain.")
        models_to_train = [m for m in models_to_train if m not in already_trained]
    
    if not models_to_train:
        print("\nAll models already trained! Loading results...")
    
    # Train each model
    all_results = {}
    
    for model_name in models_to_train:
        try:
            result = train_model(model_name, DEVICE, NUM_EPOCHS)
            all_results[model_name] = result
            
            # Save intermediate results
            with open(RESULTS_DIR / "phase3_results.json", "w") as f:
                json.dump({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "device": str(DEVICE),
                    "gpu": GPU_NAME,
                    "seed": SEED,
                    "config": {
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "num_epochs": NUM_EPOCHS,
                    },
                    "results": all_results
                }, f, indent=2)
                
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n⚠️ OOM Error for {model_name}. Try reducing batch size.")
                torch.cuda.empty_cache()
            else:
                raise e
    
    # Load results for already trained models
    for model_name in already_trained:
        print(f"\nLoading results for {model_name}...")
        checkpoint = torch.load(CHECKPOINT_DIR / f"{model_name}_best.pth", weights_only=False)
        
        # Load test predictions and compute metrics
        test_probs = np.load(RESULTS_DIR / f"{model_name}_test_probs.npy")
        test_preds = np.load(RESULTS_DIR / f"{model_name}_test_preds.npy")
        test_labels = np.load(RESULTS_DIR / f"{model_name}_test_labels.npy")
        
        all_results[model_name] = {
            'model_name': model_name,
            'val_accuracy': checkpoint['val_acc'],
            'val_f1': checkpoint['val_f1'],
            'test_accuracy': accuracy_score(test_labels, test_preds),
            'test_f1_macro': f1_score(test_labels, test_preds, average='macro', zero_division=0),
            'test_mcc': matthews_corrcoef(test_labels, test_preds),
        }
    
    # Print summary
    print("\n" + "=" * 70)
    print("PHASE 3 RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Model':<20} {'Test Acc':<12} {'Test F1':<12} {'MCC':<12}")
    print("-" * 56)
    
    for model_name, result in sorted(all_results.items(), key=lambda x: x[1]['test_accuracy'], reverse=True):
        print(f"{model_name:<20} {result['test_accuracy']:.4f}       {result['test_f1_macro']:.4f}       {result['test_mcc']:.4f}")
    
    # Save final results
    with open(RESULTS_DIR / "phase3_results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(DEVICE),
            "gpu": GPU_NAME,
            "seed": SEED,
            "config": {
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "num_epochs": NUM_EPOCHS,
            },
            "results": all_results
        }, f, indent=2)
    
    # Save class names
    train_dataset = datasets.ImageFolder(TRAIN_DIR)
    with open(RESULTS_DIR / "class_names.json", "w") as f:
        json.dump(train_dataset.classes, f, indent=2)
    
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"\nPhase 3 complete!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
