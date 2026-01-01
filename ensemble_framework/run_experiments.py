"""
Main Experiment Runner for GastroVision Ensemble Learning
=========================================================
Runs all experimental phases as defined in config.py
"""

import os
import sys
import argparse
import json
from datetime import datetime
import torch
import torch.nn as nn

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    BASELINE_MODELS, ADVANCED_MODELS, ENSEMBLE_METHODS,
    TRAINING_CONFIG, NUM_CLASSES, CLASS_NAMES, EXPERIMENT_PHASES,
    CHECKPOINT_DIR, RESULTS_DIR, GASTRO_TRAIN_DIR, GASTRO_VAL_DIR, GASTRO_TEST_DIR
)
from models.model_factory import ModelFactory
from models.ensemble_methods import VotingEnsemble, BaggingEnsemble, StackingEnsemble, BoostingEnsemble
from data.data_utils import create_dataloaders, get_train_transforms, get_val_transforms
from training.trainer import Trainer, EnsembleTrainer, create_optimizer, create_scheduler
from evaluation.metrics import MetricsCalculator, EnsembleEvaluator, ResultsVisualizer, save_results


class ExperimentRunner:
    """
    Main experiment runner for all phases of the GastroVision ensemble project.
    """
    
    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        test_dir: str = None,
        device: str = None,
        checkpoint_dir: str = "checkpoints",
        results_dir: str = "results"
    ):
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = checkpoint_dir
        self.results_dir = results_dir
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # Initialize components
        self.model_factory = ModelFactory(num_classes=NUM_CLASSES)
        self.evaluator = EnsembleEvaluator(NUM_CLASSES, CLASS_NAMES, self.device)
        self.visualizer = ResultsVisualizer(os.path.join(results_dir, "plots"))
        
        # Results storage
        self.all_results = {}
        self.trained_models = {}
        
        print(f"Device: {self.device}")
        print(f"Checkpoint Directory: {checkpoint_dir}")
        print(f"Results Directory: {results_dir}")
        
    def setup_dataloaders(self, input_size: int = 224):
        """Setup data loaders."""
        print("\nSetting up data loaders...")
        
        self.dataloaders = create_dataloaders(
            train_dir=self.train_dir,
            val_dir=self.val_dir,
            test_dir=self.test_dir,
            batch_size=TRAINING_CONFIG['batch_size'],
            input_size=input_size,
            num_workers=TRAINING_CONFIG['num_workers'],
            use_weighted_sampling=True
        )
        
        print(f"Classes: {self.dataloaders['num_classes']}")
        print(f"Training batches: {len(self.dataloaders['train'])}")
        print(f"Validation batches: {len(self.dataloaders['val'])}")
        
    def run_phase1_baseline(self, models_to_train: list = None):
        """
        Phase 1: Train and evaluate baseline models individually.
        These are the same models used in the original GastroVision paper.
        """
        print("\n" + "="*70)
        print("PHASE 1: BASELINE MODELS (GastroVision Paper Models)")
        print("="*70)
        
        if models_to_train is None:
            models_to_train = list(BASELINE_MODELS.keys())
        
        phase_results = {}
        
        for arch in models_to_train:
            print(f"\n--- Training {arch} ---")
            
            # Get model info
            info = self.model_factory.get_model_info(arch)
            print(f"Parameters: {info['params_millions']:.2f}M")
            
            # Setup data with appropriate input size
            self.setup_dataloaders(input_size=info['input_size'])
            
            # Create model
            model = self.model_factory.create_model(arch)
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = create_optimizer(
                model,
                TRAINING_CONFIG['optimizer'],
                TRAINING_CONFIG['learning_rate'],
                TRAINING_CONFIG['weight_decay']
            )
            scheduler = create_scheduler(
                optimizer,
                TRAINING_CONFIG['scheduler'],
                TRAINING_CONFIG['epochs']
            )
            
            # Train
            trainer = Trainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                mixed_precision=TRAINING_CONFIG['mixed_precision'],
                checkpoint_dir=self.checkpoint_dir,
                experiment_name=f"phase1_baseline_{arch}"
            )
            
            history = trainer.train(
                self.dataloaders['train'],
                self.dataloaders['val'],
                epochs=TRAINING_CONFIG['epochs'],
                early_stopping_patience=TRAINING_CONFIG['early_stopping_patience']
            )
            
            # Evaluate
            val_metrics = self.evaluator._get_predictions(model, self.dataloaders['val'])
            metrics_calc = MetricsCalculator(NUM_CLASSES, CLASS_NAMES)
            metrics = metrics_calc.compute_all_metrics(*val_metrics)
            
            # Store results
            phase_results[arch] = {
                'history': history,
                'metrics': metrics,
                'best_val_acc': trainer.best_val_acc
            }
            
            self.trained_models[f"baseline_{arch}"] = model
            
            print(f"\n{arch} Results:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1 (Macro): {metrics['f1_macro']:.4f}")
            print(f"  MCC: {metrics['mcc']:.4f}")
        
        self.all_results['phase1_baseline'] = phase_results
        
        # Save results
        save_results(
            phase_results,
            os.path.join(self.results_dir, "phase1_baseline_results.json")
        )
        
        return phase_results
    
    def run_phase2_ensemble_baseline(self, ensemble_methods: list = None):
        """
        Phase 2: Apply ensemble techniques to baseline models.
        """
        print("\n" + "="*70)
        print("PHASE 2: ENSEMBLE ON BASELINE MODELS")
        print("="*70)
        
        if ensemble_methods is None:
            ensemble_methods = ["voting", "stacking"]
        
        # Get baseline models
        baseline_models = [
            self.trained_models[k] for k in self.trained_models.keys()
            if k.startswith("baseline_")
        ]
        
        if len(baseline_models) < 2:
            print("Need at least 2 baseline models. Run phase 1 first.")
            return {}
        
        phase_results = {}
        model_names = [k.replace("baseline_", "") for k in self.trained_models.keys() if k.startswith("baseline_")]
        
        # Setup data
        self.setup_dataloaders(input_size=224)
        
        # Evaluate individual models first
        print("\nEvaluating individual baseline models...")
        individual_results = self.evaluator.evaluate_models(
            baseline_models,
            self.dataloaders['val'],
            model_names
        )
        
        phase_results['individual'] = {
            name: {'accuracy': r['accuracy'], 'f1_macro': r['f1_macro'], 'mcc': r['mcc']}
            for name, r in individual_results.items()
        }
        
        # Voting Ensemble
        if "voting" in ensemble_methods:
            print("\n--- Voting Ensemble ---")
            
            for voting_type in ["hard", "soft", "weighted"]:
                print(f"\nEvaluating {voting_type} voting...")
                
                # For weighted voting, use individual accuracies as weights
                if voting_type == "weighted":
                    weights = [individual_results[n]['accuracy'] for n in model_names]
                else:
                    weights = None
                
                ensemble_metrics = self.evaluator.evaluate_ensemble(voting_type, weights)
                
                phase_results[f'voting_{voting_type}'] = {
                    'accuracy': ensemble_metrics['accuracy'],
                    'f1_macro': ensemble_metrics['f1_macro'],
                    'mcc': ensemble_metrics['mcc'],
                    'precision_macro': ensemble_metrics['precision_macro'],
                    'recall_macro': ensemble_metrics['recall_macro']
                }
                
                print(f"  Accuracy: {ensemble_metrics['accuracy']:.4f}")
                print(f"  F1 (Macro): {ensemble_metrics['f1_macro']:.4f}")
                print(f"  MCC: {ensemble_metrics['mcc']:.4f}")
        
        # Stacking Ensemble
        if "stacking" in ensemble_methods:
            print("\n--- Stacking Ensemble ---")
            
            for meta_learner in ["logistic_regression", "mlp", "random_forest"]:
                print(f"\nMeta-learner: {meta_learner}")
                
                stacking = StackingEnsemble(
                    base_models=baseline_models,
                    meta_learner_type=meta_learner,
                    use_probabilities=True,
                    device=self.device
                )
                
                # Fit meta-learner on validation set (ideally should use separate set)
                stacking.fit_meta_learner(self.dataloaders['train'])
                
                # Evaluate
                y_pred = stacking.predict(self.dataloaders['val'])
                y_true = []
                for _, labels in self.dataloaders['val']:
                    y_true.extend(labels.numpy())
                y_true = np.array(y_true)
                
                metrics_calc = MetricsCalculator(NUM_CLASSES, CLASS_NAMES)
                metrics = metrics_calc.compute_all_metrics(y_true, y_pred)
                
                phase_results[f'stacking_{meta_learner}'] = {
                    'accuracy': metrics['accuracy'],
                    'f1_macro': metrics['f1_macro'],
                    'mcc': metrics['mcc']
                }
                
                print(f"  Accuracy: {metrics['accuracy']:.4f}")
                print(f"  F1 (Macro): {metrics['f1_macro']:.4f}")
        
        self.all_results['phase2_ensemble_baseline'] = phase_results
        
        save_results(
            phase_results,
            os.path.join(self.results_dir, "phase2_ensemble_baseline_results.json")
        )
        
        return phase_results
    
    def run_phase3_advanced_models(self, models_to_train: list = None):
        """
        Phase 3: Train advanced backbone models.
        """
        print("\n" + "="*70)
        print("PHASE 3: ADVANCED BACKBONE MODELS")
        print("="*70)
        
        if models_to_train is None:
            models_to_train = ["efficientnet_v2_s", "convnext_tiny", "swin_t"]
        
        phase_results = {}
        
        for arch in models_to_train:
            print(f"\n--- Training {arch} ---")
            
            # Get model info
            info = self.model_factory.get_model_info(arch)
            print(f"Parameters: {info['params_millions']:.2f}M")
            
            # Setup data with appropriate input size
            self.setup_dataloaders(input_size=info['input_size'])
            
            # Create model
            model = self.model_factory.create_model(arch)
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = create_optimizer(
                model,
                TRAINING_CONFIG['optimizer'],
                TRAINING_CONFIG['learning_rate'],
                TRAINING_CONFIG['weight_decay']
            )
            scheduler = create_scheduler(
                optimizer,
                TRAINING_CONFIG['scheduler'],
                TRAINING_CONFIG['epochs']
            )
            
            # Train
            trainer = Trainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=self.device,
                mixed_precision=TRAINING_CONFIG['mixed_precision'],
                checkpoint_dir=self.checkpoint_dir,
                experiment_name=f"phase3_advanced_{arch}"
            )
            
            history = trainer.train(
                self.dataloaders['train'],
                self.dataloaders['val'],
                epochs=TRAINING_CONFIG['epochs'],
                early_stopping_patience=TRAINING_CONFIG['early_stopping_patience']
            )
            
            # Evaluate
            val_metrics = self.evaluator._get_predictions(model, self.dataloaders['val'])
            metrics_calc = MetricsCalculator(NUM_CLASSES, CLASS_NAMES)
            metrics = metrics_calc.compute_all_metrics(*val_metrics)
            
            # Store results
            phase_results[arch] = {
                'history': history,
                'metrics': metrics,
                'best_val_acc': trainer.best_val_acc
            }
            
            self.trained_models[f"advanced_{arch}"] = model
            
            print(f"\n{arch} Results:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1 (Macro): {metrics['f1_macro']:.4f}")
            print(f"  MCC: {metrics['mcc']:.4f}")
        
        self.all_results['phase3_advanced'] = phase_results
        
        save_results(
            phase_results,
            os.path.join(self.results_dir, "phase3_advanced_results.json")
        )
        
        return phase_results
    
    def run_phase4_ensemble_advanced(self):
        """
        Phase 4: Apply ensemble techniques to advanced models.
        """
        print("\n" + "="*70)
        print("PHASE 4: ENSEMBLE ON ADVANCED MODELS")
        print("="*70)
        
        # Similar to phase 2, but with advanced models
        advanced_models = [
            self.trained_models[k] for k in self.trained_models.keys()
            if k.startswith("advanced_")
        ]
        
        if len(advanced_models) < 2:
            print("Need at least 2 advanced models. Run phase 3 first.")
            return {}
        
        # Same ensemble evaluation as phase 2
        # ... (implementation similar to run_phase2_ensemble_baseline)
        
        return {}
    
    def run_phase5_hybrid_ensemble(self):
        """
        Phase 5: Combine best baseline and advanced models.
        """
        print("\n" + "="*70)
        print("PHASE 5: HYBRID ENSEMBLE (Best Models)")
        print("="*70)
        
        # Select best models from each phase
        # Create hybrid ensemble
        # ... (implementation)
        
        return {}
    
    def generate_final_report(self):
        """Generate comprehensive final report."""
        print("\n" + "="*70)
        print("GENERATING FINAL REPORT")
        print("="*70)
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'phases_completed': list(self.all_results.keys()),
            'results': self.all_results,
            'best_model': self._find_best_model(),
            'best_ensemble': self._find_best_ensemble()
        }
        
        # Save report
        save_results(
            report,
            os.path.join(self.results_dir, "final_report.json")
        )
        
        # Generate visualizations
        self._generate_visualizations()
        
        return report
    
    def _find_best_model(self):
        """Find the best individual model."""
        best = {'name': None, 'accuracy': 0}
        
        for phase, results in self.all_results.items():
            if 'ensemble' not in phase:
                for model, data in results.items():
                    if isinstance(data, dict) and 'metrics' in data:
                        acc = data['metrics'].get('accuracy', 0)
                        if acc > best['accuracy']:
                            best = {'name': model, 'accuracy': acc, 'phase': phase}
        
        return best
    
    def _find_best_ensemble(self):
        """Find the best ensemble configuration."""
        best = {'name': None, 'accuracy': 0}
        
        for phase, results in self.all_results.items():
            if 'ensemble' in phase:
                for method, data in results.items():
                    if isinstance(data, dict) and 'accuracy' in data:
                        if data['accuracy'] > best['accuracy']:
                            best = {'name': method, 'accuracy': data['accuracy'], 'phase': phase}
        
        return best
    
    def _generate_visualizations(self):
        """Generate all visualizations."""
        # Training curves comparison
        # Model comparison bar charts
        # Confusion matrices
        # Per-class performance
        pass


def main():
    parser = argparse.ArgumentParser(description='GastroVision Ensemble Experiments')
    parser.add_argument('--train_dir', type=str, required=True, help='Training data directory')
    parser.add_argument('--val_dir', type=str, required=True, help='Validation data directory')
    parser.add_argument('--test_dir', type=str, default=None, help='Test data directory')
    parser.add_argument('--phase', type=str, default='all', 
                       choices=['all', '1', '2', '3', '4', '5'],
                       help='Which phase to run')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--results_dir', type=str, default='results')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir
    )
    
    if args.phase == 'all' or args.phase == '1':
        runner.run_phase1_baseline()
    
    if args.phase == 'all' or args.phase == '2':
        runner.run_phase2_ensemble_baseline()
    
    if args.phase == 'all' or args.phase == '3':
        runner.run_phase3_advanced_models()
    
    if args.phase == 'all' or args.phase == '4':
        runner.run_phase4_ensemble_advanced()
    
    if args.phase == 'all' or args.phase == '5':
        runner.run_phase5_hybrid_ensemble()
    
    runner.generate_final_report()


if __name__ == "__main__":
    # For quick testing without command line args
    import numpy as np
    
    print("GastroVision Ensemble Framework")
    print("================================")
    print("\nTo run experiments:")
    print("python run_experiments.py --train_dir /path/to/train --val_dir /path/to/val")
    print("\nAvailable phases:")
    print("  1: Baseline models (DenseNet, ResNet, EfficientNet)")
    print("  2: Ensemble on baseline models")
    print("  3: Advanced models (ConvNeXt, Swin, ViT)")
    print("  4: Ensemble on advanced models")
    print("  5: Hybrid ensemble (best from all)")
