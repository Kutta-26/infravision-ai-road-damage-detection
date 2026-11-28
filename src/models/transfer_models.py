"""
InfraVision AI - Transfer Learning Architectures
Constructs pretrained ResNet50, EfficientNet-B0, and Vision Transformer (ViT-B/16)
with customized 3-class classification heads.
"""

from typing import Tuple
import torch
import torch.nn as nn
from torchvision import models

def get_resnet50(num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """
    Builds a ResNet50 transfer learning model.
    Replaces the 1000-class ImageNet fully connected layer with a 3-class road damage head.
    """
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.40),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )
    return model

def get_efficientnet_b0(num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """
    Builds an EfficientNet-B0 transfer learning model.
    Replaces the classification head with a dropout layer and a 3-class linear projection.
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.40),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )
    return model

def get_vit_b16(num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """
    Builds a Vision Transformer (ViT-B/16) transfer learning model.
    Replaces the multi-layer perception head with a 3-class linear head.
    """
    weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
    model = models.vit_b_16(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features=in_features, out_features=num_classes)
    return model
