"""
InfraVision AI - Inference Pipeline & Risk Prioritization
Provides standalone single-image prediction, confidence calibration,
AI municipal risk scoring, and model serialization artifacts.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

def calculate_risk_score(predicted_class: str, confidence: float, risk_weights: Dict[str, float] = None) -> float:
    """
    Computes a transparent AI risk-priority score (0 to 100) for municipal road repair teams.
    Combines damage severity weighting with model confidence.
    """
    if risk_weights is None:
        risk_weights = {
            "pothole": 0.80,   # Potholes pose immediate tire/axle & vehicular safety hazards
            "manhole": 0.70,   # Uneven/damaged manhole covers pose vehicular & pedestrian hazards
            "crack": 0.60      # Cracks require proactive sealing to prevent moisture ingress
        }

    base_weight = risk_weights.get(predicted_class.lower(), 0.50)
    score = 100.0 * base_weight * confidence
    return round(min(100.0, max(0.0, score)), 2)

def predict_image(
    model: nn.Module,
    image_input: Union[str, Path, Image.Image],
    transform: transforms.Compose,
    device: torch.device,
    class_names: list
) -> Dict[str, Any]:
    """
    Runs inference on an input image (path or PIL image) and returns:
    - predicted_class: string label
    - confidence: float (0.0 to 1.0)
    - probabilities: dictionary mapping class_name -> percentage
    - risk_score: float (0 to 100)
    """
    model.eval()

    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input).convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    prob_dict = {
        class_names[i]: round(float(probs[i]) * 100.0, 2)
        for i in range(len(class_names))
    }

    risk_score = calculate_risk_score(pred_class, confidence)

    return {
        "predicted_class": pred_class,
        "confidence": round(confidence * 100.0, 2),
        "probabilities": prob_dict,
        "risk_score": risk_score
    }

def save_deployment_artifacts(
    model: nn.Module,
    model_name: str,
    class_names: list,
    img_size: int,
    norm_mean: list,
    norm_std: list,
    save_dir: Path
):
    """
    Saves complete deployment package required for zero-retraining inference
    and Gradio web application deployment.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weights
    torch.save(model.state_dict(), save_dir / "best_model.pth")

    # 2. Class names
    with open(save_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=4)

    # 3. Model config
    with open(save_dir / "model_config.json", "w") as f:
        json.dump({
            "model_name": model_name,
            "num_classes": len(class_names),
            "input_size": [3, img_size, img_size]
        }, f, indent=4)

    # 4. Normalization info
    with open(save_dir / "normalization_info.json", "w") as f:
        json.dump({
            "mean": norm_mean,
            "std": norm_std,
            "img_size": img_size
        }, f, indent=4)

    print(f"[Deployment] Saved complete deployment package to: {save_dir}")
