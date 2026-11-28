"""
InfraVision AI - Generate Multi-Class Grad-CAM Explainability Panel
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\NNDL PROJECT")
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

from src.utils.config import Config
from src.utils.device import get_device
from src.data.dataset import get_transforms
from src.explainability.gradcam import compute_gradcam
from app.app import model, CLASS_NAMES

DEVICE = get_device()
_, eval_transform = get_transforms(Config.IMG_SIZE, Config.NORM_MEAN, Config.NORM_STD)

samples = {
    "Pothole": PROJECT_ROOT / "app" / "examples" / "pothole_sample.jpg",
    "Crack": PROJECT_ROOT / "app" / "examples" / "crack_sample.jpg",
    "Manhole": PROJECT_ROOT / "app" / "examples" / "manhole_sample.jpg"
}

fig, axes = plt.subplots(3, 3, figsize=(12, 11))

for row_idx, (class_title, img_path) in enumerate(samples.items()):
    if not img_path.exists():
        continue
    img = Image.open(img_path)
    overlay_pil, heatmap_pil, cam, pred_idx = compute_gradcam(
        model=model,
        image_pil=img,
        transform=eval_transform,
        device=DEVICE
    )
    pred_name = CLASS_NAMES[pred_idx].upper()

    # Column 1: Original
    axes[row_idx, 0].imshow(img)
    axes[row_idx, 0].set_title(f"Target: {class_title} (Original)", fontsize=11, fontweight="bold")
    axes[row_idx, 0].axis("off")

    # Column 2: Raw Heatmap
    axes[row_idx, 1].imshow(heatmap_pil)
    axes[row_idx, 1].set_title(f"Grad-CAM Heatmap", fontsize=11, fontweight="bold")
    axes[row_idx, 1].axis("off")

    # Column 3: Blended Overlay
    axes[row_idx, 2].imshow(overlay_pil)
    axes[row_idx, 2].set_title(f"Pred: {pred_name} (Overlay)", fontsize=11, fontweight="bold", color="darkgreen")
    axes[row_idx, 2].axis("off")

plt.suptitle("InfraVision AI — Grad-CAM Visual Explainability & Pavement Feature Localization", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()

save_path = PROJECT_ROOT / "results" / "figures" / "gradcam_explainability.png"
plt.savefig(save_path, dpi=300)
plt.close()
print(f"[Grad-CAM] Successfully saved explainability figure: {save_path}")
