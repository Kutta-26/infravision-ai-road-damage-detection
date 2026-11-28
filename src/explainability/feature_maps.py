"""
InfraVision AI - CNN Feature Map Visualization & Analysis
Extracts and visualizes activation maps across early and deep convolutional layers
to demonstrate what visual representations the model learns from road surfaces.
"""

from pathlib import Path
from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image

class FeatureMapExtractor:
    """
    Hooks into intermediate convolutional layers of a CNN to capture
    forward activation feature maps for explainability analysis.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.activations = {}
        self.hooks = []

    def register_hook(self, layer_name: str, layer_module: nn.Module):
        """Registers a forward hook on a specific layer."""
        def hook_fn(module, input, output):
            self.activations[layer_name] = output.detach().cpu()
        self.hooks.append(layer_module.register_forward_hook(hook_fn))

    def clear_hooks(self):
        """Removes all attached hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

def visualize_cnn_feature_maps(
    model: nn.Module,
    image_path: Path,
    transform,
    device: torch.device,
    save_path: Path = None,
    max_channels: int = 8
):
    """
    Extracts and visualizes feature maps from early, intermediate, and deep layers
    of the Custom CNN or ResNet model.
    """
    model.eval()
    extractor = FeatureMapExtractor(model)

    # Attach hooks to Custom CNN stages or ResNet layers
    if hasattr(model, "stage1"):
        extractor.register_hook("Stage 1 (Conv 3x3, 32)", model.stage1[0])
        extractor.register_hook("Stage 2 (Conv 3x3, 64)", model.stage2[0])
        extractor.register_hook("Stage 3 (Conv 3x3, 128)", model.stage3[0])
        extractor.register_hook("Stage 4 (Conv 3x3, 256)", model.stage4[0])
    elif hasattr(model, "conv1"):
        extractor.register_hook("Conv1 (7x7, 64)", model.conv1)
        extractor.register_hook("Layer 1 (Bottleneck)", model.layer1[-1].conv3)
        extractor.register_hook("Layer 2 (Bottleneck)", model.layer2[-1].conv3)
        extractor.register_hook("Layer 4 (Deep Conv)", model.layer4[-1].conv3)

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        _ = model(tensor)

    num_layers = len(extractor.activations)
    fig, axes = plt.subplots(num_layers + 1, max_channels, figsize=(16, 2.5 * (num_layers + 1)))

    # Row 0: Original input image
    axes[0, 0].imshow(img)
    axes[0, 0].set_title(f"Input: {image_path.name[:20]}", fontsize=10, fontweight="bold")
    for j in range(max_channels):
        axes[0, j].axis("off")

    # Subsequent rows: Layer feature maps
    for row_idx, (layer_name, fmaps) in enumerate(extractor.activations.items(), start=1):
        fmap_tensor = fmaps.squeeze(0)  # Shape: (C, H, W)
        num_feats = min(max_channels, fmap_tensor.size(0))

        for col_idx in range(num_feats):
            feat_img = fmap_tensor[col_idx].numpy()
            # Normalize for visualization
            feat_min, feat_max = feat_img.min(), feat_img.max()
            if feat_max > feat_min:
                feat_img = (feat_img - feat_min) / (feat_max - feat_min)

            ax = axes[row_idx, col_idx]
            ax.imshow(feat_img, cmap="viridis")
            ax.axis("off")
            if col_idx == 0:
                ax.set_title(f"{layer_name} [Ch {col_idx+1}]", fontsize=9, fontweight="bold")
            else:
                ax.set_title(f"Ch {col_idx+1}", fontsize=8)

        for col_idx in range(num_feats, max_channels):
            axes[row_idx, col_idx].axis("off")

    plt.suptitle("InfraVision AI — CNN Hierarchical Feature Map Analysis", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[Explainability] Feature maps saved to: {save_path}")

    plt.close()
    extractor.clear_hooks()
