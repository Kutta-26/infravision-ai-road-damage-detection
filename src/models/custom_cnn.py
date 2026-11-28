"""
InfraVision AI - Custom CNN Architecture from Scratch
A 4-stage convolutional neural network with Batch Normalization, ReLU, MaxPool,
Adaptive Average Pooling, Dropout, and Fully Connected classification head.
"""

from typing import Tuple
import torch
import torch.nn as nn

class InfraVisionCNN(nn.Module):
    """
    Custom 4-stage Convolutional Neural Network designed specifically for
    road damage classification on 224x224 contextual image crops.
    """
    def __init__(self, num_classes: int = 3, dropout_rate: float = 0.40):
        super().__init__()

        # Stage 1: Low-level features (edges, basic pavement textures)
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 224 -> 112
        )

        # Stage 2: Intermediate features (crack curves, surface roughness)
        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 112 -> 56
        )

        # Stage 3: High-level features (localized damage patterns, pothole cavities)
        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 56 -> 28
        )

        # Stage 4: Semantic features (manhole geometries, complex structural damage)
        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # 28 -> 1x1 spatial pooling
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=256, out_features=num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        logits = self.classifier(x)
        return logits

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total_params, trainable_params) count."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
