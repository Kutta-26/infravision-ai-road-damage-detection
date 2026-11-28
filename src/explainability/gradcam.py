"""
InfraVision AI - Grad-CAM Visual Explainability Engine
Generates Gradient-Weighted Class Activation Maps (Grad-CAM) to localize the precise
pavement regions influencing the deep neural network's classifications.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

class GradCAM:
    """
    Production-grade Grad-CAM engine supporting EfficientNet, ResNet, and Custom CNNs.
    """
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or self._find_target_layer(model)
        self.gradients = None
        self.activations = None

        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _find_target_layer(self, model: nn.Module) -> nn.Module:
        """Automatically resolves the optimal final convolutional layer."""
        if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
            # EfficientNet or Custom CNN
            return model.features[-1]
        elif hasattr(model, "layer4") and isinstance(model.layer4, nn.Sequential):
            # ResNet-50
            return model.layer4[-1]
        else:
            # Fallback: scan for last Conv2d module
            conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
            if conv_layers:
                return conv_layers[-1]
            raise ValueError("Could not automatically locate a convolutional layer for Grad-CAM.")

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Computes the 2D Grad-CAM heatmap for the given input tensor and target class.
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        target_score = output[0, target_class]
        target_score.backward(retain_graph=True)

        # Global average pooling over spatial dimensions of gradients
        pooled_gradients = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted combination of forward activation maps
        cam = torch.sum(pooled_gradients * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam)

        # Normalize heatmap to [0, 1]
        cam_np = cam.detach().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np

    def remove_hooks(self):
        """Removes PyTorch hooks to avoid memory leaks."""
        self.forward_hook.remove()
        self.backward_hook.remove()

def overlay_heatmap(
    img_pil: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.55,
    colormap: str = "jet"
) -> Tuple[Image.Image, Image.Image]:
    """
    Overlays the Grad-CAM heatmap on the input image.
    Returns: (overlay_pil, heatmap_pil)
    """
    w, h = img_pil.size
    cam_resized = Image.fromarray(np.uint8(255 * cam)).resize((w, h), Image.Resampling.BILINEAR)
    cam_norm = np.array(cam_resized) / 255.0

    cmap = plt.get_cmap(colormap)
    heatmap_colored = cmap(cam_norm)[:, :, :3]
    heatmap_colored = np.uint8(heatmap_colored * 255)
    heatmap_pil = Image.fromarray(heatmap_colored)

    img_rgb = img_pil.convert("RGB")
    img_np = np.array(img_rgb)
    blended = np.uint8(alpha * heatmap_colored + (1.0 - alpha) * img_np)
    overlay_pil = Image.fromarray(blended)

    return overlay_pil, heatmap_pil

def compute_gradcam(
    model: nn.Module,
    image_pil: Image.Image,
    transform: transforms.Compose,
    device: torch.device,
    target_class: Optional[int] = None
) -> Tuple[Image.Image, Image.Image, np.ndarray, int]:
    """
    End-to-end Grad-CAM runner for single image inference.
    Returns: (overlay_pil, heatmap_pil, raw_cam_numpy, predicted_class_idx)
    """
    tensor = transform(image_pil.convert("RGB")).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    gradcam_engine = GradCAM(model)
    try:
        with torch.enable_grad():
            output = model(tensor)
            pred_idx = int(output.argmax(dim=1).item())
            cls_to_explain = target_class if target_class is not None else pred_idx
            cam = gradcam_engine.generate_cam(tensor, target_class=cls_to_explain)

        overlay_pil, heatmap_pil = overlay_heatmap(image_pil, cam)
        return overlay_pil, heatmap_pil, cam, pred_idx
    finally:
        gradcam_engine.remove_hooks()
