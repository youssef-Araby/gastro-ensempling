"""
Configuration file for GastroVision Ensemble Learning Framework
================================================================
This framework implements ensemble deep learning techniques for medical image classification.
Goal: Build a general medical image classification model starting with GastroVision dataset.
"""

import os

# ========================
# PATH CONFIGURATIONS
# ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# GastroVision specific paths (organized data)
GASTRO_DATA_DIR = os.path.join(DATA_DIR, "organized")
GASTRO_TRAIN_DIR = os.path.join(GASTRO_DATA_DIR, "train")
GASTRO_VAL_DIR = os.path.join(GASTRO_DATA_DIR, "val")
GASTRO_TEST_DIR = os.path.join(GASTRO_DATA_DIR, "test")

# Raw data paths (before organization)
GASTRO_RAW_DATA_DIR = os.path.join(DATA_DIR, "Gastrovision-data")
GASTRO_SPLIT_DIR = r"d:\gastro-ensampling\GastroVision\Split"

# ========================
# MODEL CONFIGURATIONS
# ========================

# Phase 1: Original GastroVision Models (Baseline)
BASELINE_MODELS = {
    "densenet121": {
        "name": "DenseNet-121",
        "pretrained": True,
        "input_size": 224,
        "architecture": "densenet121"
    },
    "densenet169": {
        "name": "DenseNet-169", 
        "pretrained": True,
        "input_size": 224,
        "architecture": "densenet169"
    },
    "resnet50": {
        "name": "ResNet-50",
        "pretrained": True,
        "input_size": 224,
        "architecture": "resnet50"
    },
    "resnet152": {
        "name": "ResNet-152",
        "pretrained": True,
        "input_size": 224,
        "architecture": "resnet152"
    },
    "efficientnet_b0": {
        "name": "EfficientNet-B0",
        "pretrained": True,
        "input_size": 224,
        "architecture": "efficientnet_b0"
    }
}

# Phase 3: Advanced Backbone Models (For Ensemble Optimization)
ADVANCED_MODELS = {
    "efficientnet_v2_s": {
        "name": "EfficientNetV2-S",
        "pretrained": True,
        "input_size": 384,
        "architecture": "efficientnet_v2_s"
    },
    "efficientnet_v2_m": {
        "name": "EfficientNetV2-M",
        "pretrained": True,
        "input_size": 480,
        "architecture": "efficientnet_v2_m"
    },
    "convnext_tiny": {
        "name": "ConvNeXt-Tiny",
        "pretrained": True,
        "input_size": 224,
        "architecture": "convnext_tiny"
    },
    "convnext_small": {
        "name": "ConvNeXt-Small",
        "pretrained": True,
        "input_size": 224,
        "architecture": "convnext_small"
    },
    "swin_t": {
        "name": "Swin-Transformer-Tiny",
        "pretrained": True,
        "input_size": 224,
        "architecture": "swin_t"
    },
    "swin_s": {
        "name": "Swin-Transformer-Small",
        "pretrained": True,
        "input_size": 224,
        "architecture": "swin_s"
    },
    "vit_b_16": {
        "name": "ViT-Base-16",
        "pretrained": True,
        "input_size": 224,
        "architecture": "vit_b_16"
    },
    "maxvit_t": {
        "name": "MaxViT-Tiny",
        "pretrained": True,
        "input_size": 224,
        "architecture": "maxvit_t"
    }
}

# ========================
# ENSEMBLE CONFIGURATIONS
# ========================
ENSEMBLE_METHODS = {
    "voting": {
        "name": "Voting Ensemble",
        "types": ["hard", "soft", "weighted"],
        "description": "Combines predictions by majority vote or probability averaging"
    },
    "bagging": {
        "name": "Bagging Ensemble",
        "n_estimators": 5,
        "bootstrap_ratio": 0.8,
        "description": "Trains models on bootstrap samples of the data"
    },
    "boosting": {
        "name": "Boosting Ensemble",
        "n_estimators": 5,
        "learning_rate": 0.1,
        "description": "Sequential training focusing on misclassified samples"
    },
    "stacking": {
        "name": "Stacking Ensemble",
        "meta_learner": "logistic_regression",  # or "mlp", "xgboost"
        "use_probabilities": True,
        "description": "Uses model outputs as features for meta-learner"
    },
    "snapshot": {
        "name": "Snapshot Ensemble",
        "n_snapshots": 5,
        "cycles": 5,
        "description": "Single model trained with cyclic learning rate, ensemble from snapshots"
    }
}

# ========================
# TRAINING CONFIGURATIONS
# ========================
TRAINING_CONFIG = {
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.0001,
    "weight_decay": 1e-4,
    "optimizer": "adamw",  # "adam", "adamw", "sgd"
    "scheduler": "cosine",  # "cosine", "step", "plateau", "cyclic"
    "early_stopping_patience": 10,
    "num_workers": 4,
    "pin_memory": True,
    "mixed_precision": True,  # Use AMP for faster training
}

# ========================
# DATA AUGMENTATION
# ========================
AUGMENTATION_CONFIG = {
    "train": {
        "random_horizontal_flip": 0.5,
        "random_vertical_flip": 0.5,
        "random_rotation": 15,
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1
        },
        "random_affine": {
            "degrees": 10,
            "translate": (0.1, 0.1),
            "scale": (0.9, 1.1)
        },
        "random_erasing": 0.1,
        "mixup_alpha": 0.2,
        "cutmix_alpha": 1.0,
    },
    "val_test": {
        "resize": 256,
        "center_crop": 224
    }
}

# ========================
# EVALUATION METRICS
# ========================
METRICS = [
    "accuracy",
    "precision_macro",
    "precision_micro",
    "recall_macro", 
    "recall_micro",
    "f1_macro",
    "f1_micro",
    "mcc",  # Matthews Correlation Coefficient
    "auc_roc",
    "confusion_matrix",
    "classification_report"
]

# GastroVision has 22 classes (with >5 samples each)
NUM_CLASSES = 22

# Class names for GastroVision (from the organized dataset)
CLASS_NAMES = [
    "Accessory tools",
    "Barrett's esophagus",
    "Blood in lumen",
    "Cecum",
    "Colon diverticula",
    "Colon polyps",
    "Colorectal cancer",
    "Duodenal bulb",
    "Dyed-lifted-polyps",
    "Dyed-resection-margins",
    "Esophagitis",
    "Gastric polyps",
    "Gastroesophageal_junction_normal z-line",
    "Ileocecal valve",
    "Mucosal inflammation large bowel",
    "Normal esophagus",
    "Normal mucosa and vascular pattern in the large bowel",
    "Normal stomach",
    "Pylorus",
    "Resected polyps",
    "Retroflex rectum",
    "Small bowel_terminal ileum"
]

# ========================
# EXPERIMENT PHASES
# ========================
EXPERIMENT_PHASES = {
    "phase1_baseline": {
        "description": "Train and evaluate original GastroVision models individually",
        "models": list(BASELINE_MODELS.keys()),
        "ensemble": False
    },
    "phase2_ensemble_baseline": {
        "description": "Apply ensemble techniques to baseline models",
        "models": list(BASELINE_MODELS.keys()),
        "ensemble_methods": ["voting", "bagging", "stacking", "boosting"]
    },
    "phase3_advanced_models": {
        "description": "Train advanced backbone models individually",
        "models": list(ADVANCED_MODELS.keys()),
        "ensemble": False
    },
    "phase4_ensemble_advanced": {
        "description": "Apply ensemble techniques to advanced models",
        "models": list(ADVANCED_MODELS.keys()),
        "ensemble_methods": ["voting", "bagging", "stacking", "boosting"]
    },
    "phase5_hybrid_ensemble": {
        "description": "Combine best baseline and advanced models in ensemble",
        "models": "best_from_phases",
        "ensemble_methods": ["stacking", "voting"]
    }
}
