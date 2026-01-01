"""
Ensemble Methods Implementation
===============================
Implements various ensemble techniques for deep learning models:
- Voting (Hard, Soft, Weighted)
- Bagging
- Boosting
- Stacking
- Snapshot Ensemble
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Any, Optional, Union
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
import copy


class VotingEnsemble(nn.Module):
    """
    Voting Ensemble: Combines predictions from multiple models.
    
    Supports:
    - Hard voting: Majority vote on predicted classes
    - Soft voting: Average of predicted probabilities
    - Weighted voting: Weighted average based on model performance
    """
    
    def __init__(
        self,
        models: List[nn.Module],
        voting_type: str = "soft",
        weights: Optional[List[float]] = None,
        device: str = "cuda"
    ):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.voting_type = voting_type
        self.device = device
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all models and combine predictions."""
        all_outputs = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                all_outputs.append(output)
        
        if self.voting_type == "hard":
            return self._hard_voting(all_outputs)
        elif self.voting_type == "soft":
            return self._soft_voting(all_outputs)
        elif self.voting_type == "weighted":
            return self._weighted_voting(all_outputs)
        else:
            raise ValueError(f"Unknown voting type: {self.voting_type}")
    
    def _hard_voting(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Majority vote on predicted classes."""
        predictions = [torch.argmax(out, dim=1) for out in outputs]
        stacked = torch.stack(predictions, dim=0)
        
        # Get mode (most common prediction)
        voted, _ = torch.mode(stacked, dim=0)
        
        # Convert back to one-hot-like output
        num_classes = outputs[0].size(1)
        result = torch.zeros(outputs[0].size(0), num_classes, device=outputs[0].device)
        result.scatter_(1, voted.unsqueeze(1), 1.0)
        return result
    
    def _soft_voting(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Average of predicted probabilities."""
        probs = [F.softmax(out, dim=1) for out in outputs]
        avg_probs = torch.stack(probs, dim=0).mean(dim=0)
        return avg_probs
    
    def _weighted_voting(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Weighted average of predicted probabilities."""
        probs = [F.softmax(out, dim=1) for out in outputs]
        weighted_probs = torch.zeros_like(probs[0])
        
        for prob, weight in zip(probs, self.weights):
            weighted_probs += weight * prob
            
        return weighted_probs
    
    def set_weights_from_accuracy(self, accuracies: List[float]):
        """Set voting weights based on individual model accuracies."""
        total = sum(accuracies)
        self.weights = [acc / total for acc in accuracies]
        
    def get_individual_predictions(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Get predictions from each model separately."""
        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                predictions.append(model(x))
        return predictions


class BaggingEnsemble:
    """
    Bagging Ensemble: Trains multiple models on bootstrap samples.
    
    Each model is trained on a random subset of the training data,
    introducing diversity among the base learners.
    """
    
    def __init__(
        self,
        base_model_fn,  # Function that returns a new model
        n_estimators: int = 5,
        bootstrap_ratio: float = 0.8,
        device: str = "cuda"
    ):
        self.base_model_fn = base_model_fn
        self.n_estimators = n_estimators
        self.bootstrap_ratio = bootstrap_ratio
        self.device = device
        self.models = []
        self.bootstrap_indices = []
        
    def create_bootstrap_indices(self, dataset_size: int) -> List[np.ndarray]:
        """Create bootstrap sample indices for each estimator."""
        sample_size = int(dataset_size * self.bootstrap_ratio)
        self.bootstrap_indices = []
        
        for _ in range(self.n_estimators):
            indices = np.random.choice(dataset_size, size=sample_size, replace=True)
            self.bootstrap_indices.append(indices)
            
        return self.bootstrap_indices
    
    def get_bootstrap_subset(self, dataset, estimator_idx: int):
        """Get bootstrap subset for a specific estimator."""
        from torch.utils.data import Subset
        indices = self.bootstrap_indices[estimator_idx]
        return Subset(dataset, indices)
    
    def add_trained_model(self, model: nn.Module):
        """Add a trained model to the ensemble."""
        self.models.append(model)
        
    def predict(self, x: torch.Tensor, voting_type: str = "soft") -> torch.Tensor:
        """Make predictions using all models."""
        voting_ensemble = VotingEnsemble(
            self.models, 
            voting_type=voting_type,
            device=self.device
        )
        return voting_ensemble(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions from all models."""
        all_probs = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                probs = F.softmax(output, dim=1)
                all_probs.append(probs)
        return torch.stack(all_probs, dim=0).mean(dim=0)


class BoostingEnsemble:
    """
    Boosting Ensemble: Sequential training focusing on hard samples.
    
    Implements a deep learning adaptation of boosting where each subsequent
    model focuses more on samples misclassified by previous models.
    """
    
    def __init__(
        self,
        base_model_fn,
        n_estimators: int = 5,
        learning_rate: float = 0.1,
        device: str = "cuda"
    ):
        self.base_model_fn = base_model_fn
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.device = device
        self.models = []
        self.model_weights = []
        
    def compute_sample_weights(
        self,
        model: nn.Module,
        dataloader,
        current_weights: np.ndarray
    ) -> np.ndarray:
        """
        Compute updated sample weights based on model errors.
        Misclassified samples get higher weights.
        """
        model.eval()
        all_correct = []
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(inputs)
                predictions = torch.argmax(outputs, dim=1)
                correct = (predictions == labels).cpu().numpy()
                all_correct.extend(correct)
        
        all_correct = np.array(all_correct)
        
        # Calculate weighted error
        weighted_error = np.sum(current_weights * (1 - all_correct)) / np.sum(current_weights)
        weighted_error = np.clip(weighted_error, 1e-10, 1 - 1e-10)
        
        # Calculate model weight (alpha in AdaBoost)
        model_weight = self.learning_rate * 0.5 * np.log((1 - weighted_error) / weighted_error)
        
        # Update sample weights
        new_weights = current_weights * np.exp(-model_weight * (2 * all_correct - 1))
        new_weights = new_weights / np.sum(new_weights)  # Normalize
        
        return new_weights, model_weight
    
    def get_weighted_sampler(self, weights: np.ndarray):
        """Create a weighted sampler based on sample weights."""
        from torch.utils.data import WeightedRandomSampler
        return WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True
        )
    
    def add_model(self, model: nn.Module, weight: float):
        """Add a trained model with its weight to the ensemble."""
        self.models.append(model)
        self.model_weights.append(weight)
        
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Make weighted predictions using all models."""
        weighted_output = torch.zeros(x.size(0), self.models[0](x[:1]).size(1), device=self.device)
        
        for model, weight in zip(self.models, self.model_weights):
            model.eval()
            with torch.no_grad():
                output = F.softmax(model(x), dim=1)
                weighted_output += weight * output
                
        return weighted_output


class StackingEnsemble:
    """
    Stacking Ensemble: Uses model outputs as features for meta-learner.
    
    Base models make predictions, and a meta-learner is trained on
    these predictions to make the final classification.
    """
    
    def __init__(
        self,
        base_models: List[nn.Module],
        meta_learner_type: str = "logistic_regression",
        use_probabilities: bool = True,
        device: str = "cuda"
    ):
        self.base_models = base_models
        self.meta_learner_type = meta_learner_type
        self.use_probabilities = use_probabilities
        self.device = device
        self.meta_learner = None
        self._init_meta_learner()
        
    def _init_meta_learner(self):
        """Initialize the meta-learner model."""
        if self.meta_learner_type == "logistic_regression":
            self.meta_learner = LogisticRegression(
                max_iter=1000,
                multi_class="multinomial",
                solver="lbfgs",
                C=1.0
            )
        elif self.meta_learner_type == "mlp":
            self.meta_learner = MLPClassifier(
                hidden_layer_sizes=(256, 128),
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1
            )
        elif self.meta_learner_type == "random_forest":
            self.meta_learner = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown meta-learner type: {self.meta_learner_type}")
    
    def extract_base_features(self, dataloader) -> tuple:
        """Extract predictions from all base models as features."""
        all_features = []
        all_labels = []
        
        for model in self.base_models:
            model.eval()
            
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(self.device)
                batch_features = []
                
                for model in self.base_models:
                    output = model(inputs)
                    if self.use_probabilities:
                        probs = F.softmax(output, dim=1)
                        batch_features.append(probs.cpu().numpy())
                    else:
                        batch_features.append(output.cpu().numpy())
                
                # Concatenate features from all models
                combined = np.concatenate(batch_features, axis=1)
                all_features.append(combined)
                all_labels.extend(labels.numpy())
        
        return np.vstack(all_features), np.array(all_labels)
    
    def fit_meta_learner(self, train_dataloader):
        """Train the meta-learner on base model predictions."""
        features, labels = self.extract_base_features(train_dataloader)
        self.meta_learner.fit(features, labels)
        
    def predict(self, dataloader) -> np.ndarray:
        """Make predictions using the stacking ensemble."""
        features, _ = self.extract_base_features(dataloader)
        return self.meta_learner.predict(features)
    
    def predict_proba(self, dataloader) -> np.ndarray:
        """Get probability predictions from the stacking ensemble."""
        features, _ = self.extract_base_features(dataloader)
        if hasattr(self.meta_learner, "predict_proba"):
            return self.meta_learner.predict_proba(features)
        else:
            # For models without predict_proba
            predictions = self.meta_learner.predict(features)
            return np.eye(len(np.unique(predictions)))[predictions]
    
    def predict_single_batch(self, x: torch.Tensor) -> np.ndarray:
        """Make predictions on a single batch of inputs."""
        batch_features = []
        
        for model in self.base_models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                if self.use_probabilities:
                    probs = F.softmax(output, dim=1)
                    batch_features.append(probs.cpu().numpy())
                else:
                    batch_features.append(output.cpu().numpy())
        
        combined = np.concatenate(batch_features, axis=1)
        return self.meta_learner.predict(combined)


class SnapshotEnsemble:
    """
    Snapshot Ensemble: Single model with cyclic learning rate.
    
    Trains one model with cyclic learning rate and saves snapshots
    at each local minimum, creating an ensemble from these snapshots.
    """
    
    def __init__(
        self,
        model: nn.Module,
        n_cycles: int = 5,
        device: str = "cuda"
    ):
        self.base_model = model
        self.n_cycles = n_cycles
        self.device = device
        self.snapshots = []
        
    def get_cyclic_lr_scheduler(
        self,
        optimizer,
        epochs_per_cycle: int,
        lr_max: float = 0.001,
        lr_min: float = 0.00001
    ):
        """Create a cosine annealing learning rate scheduler."""
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=epochs_per_cycle,
            T_mult=1,
            eta_min=lr_min
        )
    
    def save_snapshot(self, epoch: int):
        """Save a copy of the current model state as a snapshot."""
        snapshot = copy.deepcopy(self.base_model.state_dict())
        self.snapshots.append(snapshot)
        print(f"Snapshot {len(self.snapshots)} saved at epoch {epoch}")
        
    def load_snapshots_as_ensemble(self, model_fn) -> VotingEnsemble:
        """Load all snapshots and create a voting ensemble."""
        models = []
        for snapshot in self.snapshots:
            model = model_fn()
            model.load_state_dict(snapshot)
            model.to(self.device)
            model.eval()
            models.append(model)
            
        return VotingEnsemble(models, voting_type="soft", device=self.device)
    
    def predict(self, x: torch.Tensor, model_fn) -> torch.Tensor:
        """Make predictions using all snapshots."""
        ensemble = self.load_snapshots_as_ensemble(model_fn)
        return ensemble(x)


class DiversityMetrics:
    """
    Compute diversity metrics for ensemble models.
    
    Higher diversity generally leads to better ensemble performance.
    """
    
    @staticmethod
    def disagreement(predictions: List[np.ndarray]) -> float:
        """
        Calculate average pairwise disagreement between models.
        """
        n_models = len(predictions)
        total_disagreement = 0
        n_pairs = 0
        
        for i in range(n_models):
            for j in range(i + 1, n_models):
                disagreement = np.mean(predictions[i] != predictions[j])
                total_disagreement += disagreement
                n_pairs += 1
                
        return total_disagreement / n_pairs if n_pairs > 0 else 0
    
    @staticmethod
    def correlation(predictions: List[np.ndarray], labels: np.ndarray) -> float:
        """
        Calculate average correlation coefficient between model errors.
        Lower correlation indicates higher diversity.
        """
        n_models = len(predictions)
        errors = [pred != labels for pred in predictions]
        
        correlations = []
        for i in range(n_models):
            for j in range(i + 1, n_models):
                corr = np.corrcoef(errors[i].astype(float), errors[j].astype(float))[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
                    
        return np.mean(correlations) if correlations else 0
    
    @staticmethod
    def entropy(predictions: List[np.ndarray]) -> float:
        """
        Calculate entropy of ensemble predictions.
        Higher entropy indicates more diversity.
        """
        stacked = np.stack(predictions, axis=0)
        n_models = stacked.shape[0]
        
        entropies = []
        for sample_idx in range(stacked.shape[1]):
            votes = stacked[:, sample_idx]
            unique, counts = np.unique(votes, return_counts=True)
            probs = counts / n_models
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            entropies.append(entropy)
            
        return np.mean(entropies)


if __name__ == "__main__":
    # Test ensemble methods
    print("Ensemble methods module loaded successfully!")
    
    # Example usage would require actual models and data
    print("\nAvailable ensemble methods:")
    print("- VotingEnsemble (hard, soft, weighted)")
    print("- BaggingEnsemble")
    print("- BoostingEnsemble")  
    print("- StackingEnsemble")
    print("- SnapshotEnsemble")
