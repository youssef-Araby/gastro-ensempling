"""
Training utilities and trainer classes
======================================
Handles model training, validation, and ensemble training procedures.
"""

import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, List, Optional, Callable, Any
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime


class Trainer:
    """
    General purpose trainer for single model training.
    Supports mixed precision, learning rate scheduling, early stopping, etc.
    """
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = "cuda",
        mixed_precision: bool = True,
        checkpoint_dir: str = "checkpoints",
        experiment_name: str = "experiment",
        use_tensorboard: bool = True
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision
        self.checkpoint_dir = checkpoint_dir
        self.experiment_name = experiment_name
        
        # Setup mixed precision
        self.scaler = GradScaler() if mixed_precision and device == "cuda" else None
        
        # Setup logging
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.log_dir = os.path.join(checkpoint_dir, experiment_name, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir=self.log_dir)
        else:
            self.writer = None
            
        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "learning_rates": []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.epochs_without_improvement = 0
        
    def train_epoch(self, train_loader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.mixed_precision and self.scaler:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': running_loss / total,
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return {"loss": epoch_loss, "accuracy": epoch_acc}
    
    def validate(self, val_loader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validating"):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                if self.mixed_precision:
                    with autocast():
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return {
            "loss": epoch_loss,
            "accuracy": epoch_acc,
            "predictions": np.array(all_preds),
            "labels": np.array(all_labels)
        }
    
    def train(
        self,
        train_loader,
        val_loader,
        epochs: int = 50,
        early_stopping_patience: int = 10,
        save_best: bool = True
    ) -> Dict[str, List]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs to train
            early_stopping_patience: Epochs to wait before stopping
            save_best: Whether to save the best model
            
        Returns:
            Training history
        """
        print(f"\nStarting training: {self.experiment_name}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.mixed_precision}")
        print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["learning_rates"].append(current_lr)
            
            # Log to tensorboard
            if self.writer:
                self.writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
                self.writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
                self.writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
                self.writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
                self.writer.add_scalar("LR", current_lr, epoch)
            
            print(f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"LR: {current_lr:.6f}")
            
            # Check for improvement
            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.epochs_without_improvement = 0
                
                if save_best:
                    self.save_checkpoint(epoch, val_metrics, is_best=True)
                print(f"✓ New best model! Val Acc: {self.best_val_acc:.2f}%")
            else:
                self.epochs_without_improvement += 1
            
            # Early stopping
            if self.epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/60:.2f} minutes")
        print(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
        
        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
        
        if self.writer:
            self.writer.close()
        
        return self.history
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history,
            'experiment_name': self.experiment_name
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            self.experiment_name,
            f"checkpoint_epoch_{epoch}.pt"
        )
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        
        if is_best:
            best_path = os.path.join(
                self.checkpoint_dir,
                self.experiment_name,
                "best_model.pt"
            )
            torch.save(checkpoint, best_path)
        else:
            torch.save(checkpoint, checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.history = checkpoint.get('history', self.history)
        
        return checkpoint.get('epoch', 0), checkpoint.get('metrics', {})


class EnsembleTrainer:
    """
    Trainer for ensemble methods.
    Handles training of multiple models for various ensemble techniques.
    """
    
    def __init__(
        self,
        model_factory,
        num_classes: int,
        device: str = "cuda",
        checkpoint_dir: str = "checkpoints"
    ):
        self.model_factory = model_factory
        self.num_classes = num_classes
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        self.trained_models = []
        self.model_histories = []
        self.model_metrics = []
        
    def train_voting_ensemble(
        self,
        architectures: List[str],
        train_loader,
        val_loader,
        epochs: int = 50,
        learning_rate: float = 0.0001,
        **kwargs
    ) -> List[nn.Module]:
        """
        Train models for voting ensemble.
        Each architecture is trained separately on the full dataset.
        """
        print("\n" + "="*60)
        print("TRAINING VOTING ENSEMBLE")
        print("="*60)
        
        self.trained_models = []
        self.model_histories = []
        
        for i, arch in enumerate(architectures):
            print(f"\n--- Training Model {i+1}/{len(architectures)}: {arch} ---")
            
            model = self.model_factory.create_model(arch)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            
            trainer = Trainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                checkpoint_dir=self.checkpoint_dir,
                experiment_name=f"voting_ensemble_{arch}"
            )
            
            history = trainer.train(train_loader, val_loader, epochs=epochs, **kwargs)
            
            self.trained_models.append(trainer.model)
            self.model_histories.append(history)
            self.model_metrics.append({
                'architecture': arch,
                'best_val_acc': trainer.best_val_acc
            })
        
        return self.trained_models
    
    def train_bagging_ensemble(
        self,
        architecture: str,
        train_dataset,
        val_loader,
        n_estimators: int = 5,
        bootstrap_ratio: float = 0.8,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 0.0001,
        **kwargs
    ) -> List[nn.Module]:
        """
        Train models for bagging ensemble.
        Each model is trained on a bootstrap sample of the data.
        """
        from torch.utils.data import DataLoader, Subset
        
        print("\n" + "="*60)
        print(f"TRAINING BAGGING ENSEMBLE ({architecture})")
        print("="*60)
        
        self.trained_models = []
        dataset_size = len(train_dataset)
        sample_size = int(dataset_size * bootstrap_ratio)
        
        for i in range(n_estimators):
            print(f"\n--- Training Estimator {i+1}/{n_estimators} ---")
            
            # Create bootstrap sample
            indices = np.random.choice(dataset_size, size=sample_size, replace=True)
            bootstrap_dataset = Subset(train_dataset, indices)
            bootstrap_loader = DataLoader(
                bootstrap_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=4,
                pin_memory=True
            )
            
            model = self.model_factory.create_model(architecture)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            
            trainer = Trainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                checkpoint_dir=self.checkpoint_dir,
                experiment_name=f"bagging_{architecture}_est{i+1}"
            )
            
            history = trainer.train(bootstrap_loader, val_loader, epochs=epochs, **kwargs)
            
            self.trained_models.append(trainer.model)
            self.model_histories.append(history)
        
        return self.trained_models
    
    def train_boosting_ensemble(
        self,
        architecture: str,
        train_dataset,
        val_loader,
        n_estimators: int = 5,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 0.0001,
        boost_lr: float = 0.1,
        **kwargs
    ) -> tuple:
        """
        Train models for boosting ensemble.
        Each model focuses on samples misclassified by previous models.
        """
        from torch.utils.data import DataLoader, WeightedRandomSampler
        
        print("\n" + "="*60)
        print(f"TRAINING BOOSTING ENSEMBLE ({architecture})")
        print("="*60)
        
        self.trained_models = []
        model_weights = []
        
        # Initialize sample weights uniformly
        n_samples = len(train_dataset)
        sample_weights = np.ones(n_samples) / n_samples
        
        for i in range(n_estimators):
            print(f"\n--- Training Estimator {i+1}/{n_estimators} ---")
            
            # Create weighted sampler
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=n_samples,
                replacement=True
            )
            
            weighted_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=4,
                pin_memory=True
            )
            
            model = self.model_factory.create_model(architecture)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            
            trainer = Trainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                checkpoint_dir=self.checkpoint_dir,
                experiment_name=f"boosting_{architecture}_est{i+1}"
            )
            
            history = trainer.train(weighted_loader, val_loader, epochs=epochs, **kwargs)
            
            # Update sample weights based on errors
            sample_weights, model_weight = self._update_boosting_weights(
                trainer.model, train_dataset, sample_weights, boost_lr, batch_size
            )
            
            self.trained_models.append(trainer.model)
            model_weights.append(model_weight)
            self.model_histories.append(history)
            
            print(f"Model weight: {model_weight:.4f}")
        
        # Normalize model weights
        total_weight = sum(model_weights)
        model_weights = [w / total_weight for w in model_weights]
        
        return self.trained_models, model_weights
    
    def _update_boosting_weights(
        self,
        model: nn.Module,
        dataset,
        current_weights: np.ndarray,
        boost_lr: float,
        batch_size: int
    ) -> tuple:
        """Update sample weights for boosting based on model errors."""
        from torch.utils.data import DataLoader
        
        model.eval()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        all_correct = []
        
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(inputs)
                predictions = torch.argmax(outputs, dim=1)
                correct = (predictions == labels).cpu().numpy()
                all_correct.extend(correct)
        
        all_correct = np.array(all_correct)
        
        # Calculate weighted error
        weighted_error = np.sum(current_weights * (1 - all_correct))
        weighted_error = np.clip(weighted_error, 1e-10, 1 - 1e-10)
        
        # Calculate model weight
        model_weight = boost_lr * 0.5 * np.log((1 - weighted_error) / weighted_error)
        
        # Update sample weights
        new_weights = current_weights * np.exp(-model_weight * (2 * all_correct - 1))
        new_weights = new_weights / np.sum(new_weights)
        
        return new_weights, model_weight
    
    def get_ensemble_summary(self) -> Dict:
        """Get summary of trained ensemble models."""
        return {
            'num_models': len(self.trained_models),
            'model_metrics': self.model_metrics,
            'histories': self.model_histories
        }


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 0.0001,
    weight_decay: float = 1e-4
) -> optim.Optimizer:
    """Create optimizer based on name."""
    
    if optimizer_name.lower() == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name.lower() == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = "cosine",
    epochs: int = 50,
    **kwargs
) -> Any:
    """Create learning rate scheduler based on name."""
    
    if scheduler_name.lower() == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_name.lower() == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    elif scheduler_name.lower() == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    elif scheduler_name.lower() == "cyclic":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=epochs // 5,
            T_mult=1
        )
    elif scheduler_name.lower() == "onecycle":
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=kwargs.get('max_lr', 0.01),
            epochs=epochs,
            steps_per_epoch=kwargs.get('steps_per_epoch', 100)
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


if __name__ == "__main__":
    print("Training utilities module loaded successfully!")
    print("\nAvailable classes:")
    print("- Trainer: Single model training")
    print("- EnsembleTrainer: Ensemble training methods")
