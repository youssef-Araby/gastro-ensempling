"""
Evaluation and Metrics Module
=============================
Comprehensive metrics for multi-class medical image classification.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, matthews_corrcoef,
    roc_auc_score, average_precision_score, cohen_kappa_score
)
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
import os


class MetricsCalculator:
    """
    Comprehensive metrics calculator for multi-class classification.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
    def compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Compute all classification metrics.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional, for AUC)
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision, Recall, F1 (micro, macro, weighted)
        for avg in ['micro', 'macro', 'weighted']:
            metrics[f'precision_{avg}'] = precision_score(y_true, y_pred, average=avg, zero_division=0)
            metrics[f'recall_{avg}'] = recall_score(y_true, y_pred, average=avg, zero_division=0)
            metrics[f'f1_{avg}'] = f1_score(y_true, y_pred, average=avg, zero_division=0)
        
        # Matthews Correlation Coefficient
        metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
        
        # Cohen's Kappa
        metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)
        
        # Per-class metrics
        metrics['per_class'] = self._compute_per_class_metrics(y_true, y_pred)
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # AUC-ROC (if probabilities provided)
        if y_prob is not None:
            try:
                # One-vs-Rest AUC
                metrics['auc_roc_ovr'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average='macro'
                )
                metrics['auc_roc_ovo'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovo', average='macro'
                )
            except Exception as e:
                metrics['auc_roc_ovr'] = None
                metrics['auc_roc_ovo'] = None
                metrics['auc_error'] = str(e)
        
        return metrics
    
    def _compute_per_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Compute metrics for each class."""
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Support (number of samples per class)
        unique, counts = np.unique(y_true, return_counts=True)
        support = dict(zip(unique, counts))
        
        per_class = {}
        for i, name in enumerate(self.class_names):
            if i < len(precision):
                per_class[name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support.get(i, 0))
                }
        
        return per_class
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> str:
        """Get detailed classification report."""
        return classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            zero_division=0
        )


class EnsembleEvaluator:
    """
    Evaluator for ensemble models.
    Compares individual models and ensemble performance.
    """
    
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        device: str = "cuda"
    ):
        self.num_classes = num_classes
        self.class_names = class_names
        self.device = device
        self.metrics_calc = MetricsCalculator(num_classes, class_names)
        
    def evaluate_models(
        self,
        models: List[torch.nn.Module],
        dataloader,
        model_names: Optional[List[str]] = None
    ) -> Dict[str, Dict]:
        """
        Evaluate multiple models individually.
        
        Returns:
            Dictionary with metrics for each model
        """
        if model_names is None:
            model_names = [f"Model_{i}" for i in range(len(models))]
        
        results = {}
        all_predictions = []
        all_probs = []
        
        for name, model in zip(model_names, models):
            print(f"Evaluating {name}...")
            
            y_true, y_pred, y_prob = self._get_predictions(model, dataloader)
            metrics = self.metrics_calc.compute_all_metrics(y_true, y_pred, y_prob)
            results[name] = metrics
            
            all_predictions.append(y_pred)
            all_probs.append(y_prob)
        
        # Store for ensemble evaluation
        self._all_predictions = all_predictions
        self._all_probs = all_probs
        self._y_true = y_true
        
        return results
    
    def evaluate_ensemble(
        self,
        voting_type: str = "soft",
        weights: Optional[List[float]] = None
    ) -> Dict:
        """
        Evaluate ensemble prediction from stored individual predictions.
        
        Args:
            voting_type: "hard", "soft", or "weighted"
            weights: Weights for weighted voting
        """
        if not hasattr(self, '_all_predictions'):
            raise ValueError("Must call evaluate_models first")
        
        if voting_type == "hard":
            # Majority voting
            stacked = np.stack(self._all_predictions, axis=0)
            from scipy import stats
            ensemble_pred, _ = stats.mode(stacked, axis=0, keepdims=False)
            ensemble_pred = ensemble_pred.flatten()
            ensemble_prob = None
            
        elif voting_type == "soft":
            # Average probabilities
            avg_prob = np.mean(self._all_probs, axis=0)
            ensemble_pred = np.argmax(avg_prob, axis=1)
            ensemble_prob = avg_prob
            
        elif voting_type == "weighted":
            if weights is None:
                weights = [1.0 / len(self._all_probs)] * len(self._all_probs)
            
            # Normalize weights
            weights = np.array(weights) / np.sum(weights)
            
            # Weighted average of probabilities
            weighted_prob = np.zeros_like(self._all_probs[0])
            for prob, w in zip(self._all_probs, weights):
                weighted_prob += w * prob
            
            ensemble_pred = np.argmax(weighted_prob, axis=1)
            ensemble_prob = weighted_prob
        else:
            raise ValueError(f"Unknown voting type: {voting_type}")
        
        metrics = self.metrics_calc.compute_all_metrics(
            self._y_true, ensemble_pred, ensemble_prob
        )
        metrics['voting_type'] = voting_type
        
        return metrics
    
    def _get_predictions(
        self,
        model: torch.nn.Module,
        dataloader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get predictions from a model."""
        model.eval()
        model.to(self.device)
        
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(self.device)
                outputs = model(inputs)
                probs = F.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return (
            np.array(all_labels),
            np.array(all_preds),
            np.vstack(all_probs)
        )
    
    def compare_results(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Create comparison table of model performances.
        """
        comparison_data = []
        
        for model_name, metrics in results.items():
            row = {
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision (Macro)': metrics['precision_macro'],
                'Recall (Macro)': metrics['recall_macro'],
                'F1 (Macro)': metrics['f1_macro'],
                'MCC': metrics['mcc'],
                'Cohen Kappa': metrics['cohen_kappa']
            }
            
            if 'auc_roc_ovr' in metrics and metrics['auc_roc_ovr']:
                row['AUC-ROC'] = metrics['auc_roc_ovr']
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Accuracy', ascending=False)
        
        return df


class ResultsVisualizer:
    """
    Visualization tools for model evaluation results.
    """
    
    def __init__(self, save_dir: str = "results/plots"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        title: str = "Confusion Matrix",
        save_name: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 10),
        normalize: bool = True
    ):
        """Plot confusion matrix."""
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.save_dir, f"{save_name}.png"), dpi=300)
        plt.show()
        plt.close()
    
    def plot_training_curves(
        self,
        histories: Dict[str, Dict],
        save_name: Optional[str] = None
    ):
        """Plot training curves for multiple models."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for model_name, history in histories.items():
            epochs = range(1, len(history['train_loss']) + 1)
            
            # Training loss
            axes[0, 0].plot(epochs, history['train_loss'], label=f'{model_name}')
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            
            # Validation loss
            axes[0, 1].plot(epochs, history['val_loss'], label=f'{model_name}')
            axes[0, 1].set_title('Validation Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            
            # Training accuracy
            axes[1, 0].plot(epochs, history['train_acc'], label=f'{model_name}')
            axes[1, 0].set_title('Training Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Accuracy (%)')
            axes[1, 0].legend()
            
            # Validation accuracy
            axes[1, 1].plot(epochs, history['val_acc'], label=f'{model_name}')
            axes[1, 1].set_title('Validation Accuracy')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.save_dir, f"{save_name}.png"), dpi=300)
        plt.show()
        plt.close()
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metrics: List[str] = ['Accuracy', 'F1 (Macro)', 'MCC'],
        save_name: Optional[str] = None
    ):
        """Plot bar chart comparing models across metrics."""
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6))
        
        if len(metrics) == 1:
            axes = [axes]
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(comparison_df)))
        
        for idx, metric in enumerate(metrics):
            bars = axes[idx].bar(comparison_df['Model'], comparison_df[metric], color=colors)
            axes[idx].set_title(metric)
            axes[idx].set_ylabel(metric)
            axes[idx].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, val in zip(bars, comparison_df[metric]):
                axes[idx].text(
                    bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8
                )
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.save_dir, f"{save_name}.png"), dpi=300)
        plt.show()
        plt.close()
    
    def plot_per_class_performance(
        self,
        per_class_metrics: Dict[str, Dict],
        metric: str = 'f1',
        save_name: Optional[str] = None
    ):
        """Plot per-class performance."""
        classes = list(per_class_metrics.keys())
        values = [per_class_metrics[c][metric] for c in classes]
        
        plt.figure(figsize=(14, 6))
        bars = plt.bar(range(len(classes)), values, color='steelblue')
        plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
        plt.ylabel(f'{metric.upper()} Score')
        plt.title(f'Per-Class {metric.upper()} Score')
        
        # Add average line
        avg = np.mean(values)
        plt.axhline(y=avg, color='red', linestyle='--', label=f'Average: {avg:.3f}')
        plt.legend()
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.save_dir, f"{save_name}.png"), dpi=300)
        plt.show()
        plt.close()
    
    def plot_ensemble_comparison(
        self,
        individual_results: Dict[str, float],
        ensemble_results: Dict[str, float],
        metric: str = 'accuracy',
        save_name: Optional[str] = None
    ):
        """Compare individual models with ensemble performance."""
        models = list(individual_results.keys()) + ['Ensemble']
        values = list(individual_results.values()) + [ensemble_results[metric]]
        
        colors = ['steelblue'] * len(individual_results) + ['green']
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(models, values, color=colors)
        plt.ylabel(metric.capitalize())
        plt.title(f'Individual Models vs Ensemble ({metric.capitalize()})')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom'
            )
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.save_dir, f"{save_name}.png"), dpi=300)
        plt.show()
        plt.close()


def save_results(results: Dict, filepath: str):
    """Save results to JSON file."""
    # Convert numpy arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    serializable_results = convert_to_serializable(results)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)


def load_results(filepath: str) -> Dict:
    """Load results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")
    print("\nAvailable classes:")
    print("- MetricsCalculator: Compute classification metrics")
    print("- EnsembleEvaluator: Evaluate and compare ensemble models")
    print("- ResultsVisualizer: Visualize results and metrics")
