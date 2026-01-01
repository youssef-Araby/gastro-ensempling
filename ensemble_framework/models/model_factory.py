"""
Model Factory - Creates and manages all backbone models
========================================================
Supports both baseline GastroVision models and advanced architectures
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Any, Optional
import warnings

class ModelFactory:
    """Factory class to create various backbone models for medical image classification."""
    
    def __init__(self, num_classes: int, pretrained: bool = True):
        self.num_classes = num_classes
        self.pretrained = pretrained
        
    def create_model(self, architecture: str, pretrained: Optional[bool] = None) -> nn.Module:
        """
        Create a model based on architecture name.
        
        Args:
            architecture: Name of the architecture (e.g., 'densenet121', 'resnet50')
            pretrained: Override default pretrained setting
            
        Returns:
            PyTorch model with modified classifier head
        """
        if pretrained is None:
            pretrained = self.pretrained
            
        weights = "IMAGENET1K_V1" if pretrained else None
        
        # =====================
        # BASELINE MODELS (GastroVision Paper)
        # =====================
        
        if architecture == "densenet121":
            model = models.densenet121(weights=weights)
            model.classifier = nn.Linear(model.classifier.in_features, self.num_classes)
            
        elif architecture == "densenet169":
            model = models.densenet169(weights=weights)
            model.classifier = nn.Linear(model.classifier.in_features, self.num_classes)
            
        elif architecture == "densenet201":
            model = models.densenet201(weights=weights)
            model.classifier = nn.Linear(model.classifier.in_features, self.num_classes)
            
        elif architecture == "resnet50":
            model = models.resnet50(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
            
        elif architecture == "resnet101":
            model = models.resnet101(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
            
        elif architecture == "resnet152":
            model = models.resnet152(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
            
        elif architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        elif architecture == "efficientnet_b1":
            model = models.efficientnet_b1(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        elif architecture == "efficientnet_b2":
            model = models.efficientnet_b2(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        # =====================
        # ADVANCED MODELS (Phase 3+)
        # =====================
        
        elif architecture == "efficientnet_v2_s":
            model = models.efficientnet_v2_s(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        elif architecture == "efficientnet_v2_m":
            model = models.efficientnet_v2_m(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        elif architecture == "efficientnet_v2_l":
            model = models.efficientnet_v2_l(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
            
        elif architecture == "convnext_tiny":
            model = models.convnext_tiny(weights=weights)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, self.num_classes)
            
        elif architecture == "convnext_small":
            model = models.convnext_small(weights=weights)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, self.num_classes)
            
        elif architecture == "convnext_base":
            model = models.convnext_base(weights=weights)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, self.num_classes)
            
        elif architecture == "swin_t":
            model = models.swin_t(weights=weights)
            model.head = nn.Linear(model.head.in_features, self.num_classes)
            
        elif architecture == "swin_s":
            model = models.swin_s(weights=weights)
            model.head = nn.Linear(model.head.in_features, self.num_classes)
            
        elif architecture == "swin_b":
            model = models.swin_b(weights=weights)
            model.head = nn.Linear(model.head.in_features, self.num_classes)
            
        elif architecture == "swin_v2_t":
            model = models.swin_v2_t(weights=weights)
            model.head = nn.Linear(model.head.in_features, self.num_classes)
            
        elif architecture == "swin_v2_s":
            model = models.swin_v2_s(weights=weights)
            model.head = nn.Linear(model.head.in_features, self.num_classes)
            
        elif architecture == "vit_b_16":
            model = models.vit_b_16(weights=weights)
            model.heads.head = nn.Linear(model.heads.head.in_features, self.num_classes)
            
        elif architecture == "vit_b_32":
            model = models.vit_b_32(weights=weights)
            model.heads.head = nn.Linear(model.heads.head.in_features, self.num_classes)
            
        elif architecture == "vit_l_16":
            model = models.vit_l_16(weights=weights)
            model.heads.head = nn.Linear(model.heads.head.in_features, self.num_classes)
            
        elif architecture == "maxvit_t":
            model = models.maxvit_t(weights=weights)
            model.classifier[5] = nn.Linear(model.classifier[5].in_features, self.num_classes)
            
        elif architecture == "regnet_y_8gf":
            model = models.regnet_y_8gf(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
            
        elif architecture == "regnet_y_16gf":
            model = models.regnet_y_16gf(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
            
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
            
        return model
    
    def get_model_info(self, architecture: str) -> Dict[str, Any]:
        """Get model information including parameter count and input size."""
        model = self.create_model(architecture, pretrained=False)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Default input sizes (some models need different sizes)
        input_sizes = {
            "efficientnet_v2_s": 384,
            "efficientnet_v2_m": 480,
            "efficientnet_v2_l": 480,
            "vit_l_16": 224,
            "maxvit_t": 224,
        }
        
        return {
            "architecture": architecture,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "input_size": input_sizes.get(architecture, 224),
            "params_millions": total_params / 1e6
        }
    
    def freeze_backbone(self, model: nn.Module, architecture: str, freeze_ratio: float = 0.8):
        """
        Freeze a portion of the backbone for transfer learning.
        
        Args:
            model: The model to freeze
            architecture: Architecture name
            freeze_ratio: Portion of layers to freeze (0.0 to 1.0)
        """
        all_params = list(model.parameters())
        freeze_until = int(len(all_params) * freeze_ratio)
        
        for i, param in enumerate(all_params):
            if i < freeze_until:
                param.requires_grad = False
                
        return model
    
    def unfreeze_all(self, model: nn.Module):
        """Unfreeze all parameters in the model."""
        for param in model.parameters():
            param.requires_grad = True
        return model


class FeatureExtractor(nn.Module):
    """
    Extract features from a backbone model (for stacking ensemble).
    Returns features before the final classification layer.
    """
    
    def __init__(self, backbone: nn.Module, architecture: str):
        super().__init__()
        self.backbone = backbone
        self.architecture = architecture
        self._setup_feature_extraction()
        
    def _setup_feature_extraction(self):
        """Remove the final classification layer to extract features."""
        if "densenet" in self.architecture:
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])
            self.pool = nn.AdaptiveAvgPool2d(1)
            
        elif "resnet" in self.architecture or "regnet" in self.architecture:
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])
            self.pool = None  # Already included
            
        elif "efficientnet" in self.architecture:
            self.features = self.backbone.features
            self.pool = self.backbone.avgpool
            
        elif "convnext" in self.architecture:
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])
            self.pool = nn.AdaptiveAvgPool2d(1)
            
        elif "swin" in self.architecture:
            self.features = nn.Sequential(*list(self.backbone.children())[:-2])
            self.pool = nn.AdaptiveAvgPool1d(1)
            
        elif "vit" in self.architecture:
            # ViT uses class token, need special handling
            self.features = self.backbone
            self.pool = None
            
        elif "maxvit" in self.architecture:
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])
            self.pool = nn.AdaptiveAvgPool2d(1)
            
    def forward(self, x):
        features = self.features(x)
        if self.pool is not None:
            features = self.pool(features)
        features = features.view(features.size(0), -1)
        return features


def get_available_models():
    """Return list of all available model architectures."""
    return [
        # Baseline models
        "densenet121", "densenet169", "densenet201",
        "resnet50", "resnet101", "resnet152",
        "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
        # Advanced models
        "efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l",
        "convnext_tiny", "convnext_small", "convnext_base",
        "swin_t", "swin_s", "swin_b", "swin_v2_t", "swin_v2_s",
        "vit_b_16", "vit_b_32", "vit_l_16",
        "maxvit_t",
        "regnet_y_8gf", "regnet_y_16gf"
    ]


if __name__ == "__main__":
    # Test model creation
    factory = ModelFactory(num_classes=22)
    
    print("Testing model creation...")
    for arch in ["densenet121", "resnet50", "efficientnet_b0", "convnext_tiny", "swin_t", "vit_b_16"]:
        try:
            model = factory.create_model(arch)
            info = factory.get_model_info(arch)
            print(f"{arch}: {info['params_millions']:.2f}M params, input size: {info['input_size']}")
        except Exception as e:
            print(f"{arch}: Failed - {e}")
