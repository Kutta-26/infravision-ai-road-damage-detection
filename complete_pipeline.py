"""
InfraVision AI - Final Evaluation, Comparative Benchmarking & Deployment Serialization
Loads all 4 trained models, runs rigorous test evaluation, generates benchmark charts/CSVs,
and serializes the deployment package.
"""

import sys
import os
import time
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(r"d:\NNDL PROJECT")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

from src.utils.config import Config
from src.utils.device import get_device, print_environment_info
from src.data.dataset import build_dataloaders, compute_class_weights
from src.models.custom_cnn import InfraVisionCNN
from src.models.transfer_models import get_resnet50, get_efficientnet_b0, get_vit_b16
from src.evaluation.metrics import evaluate_and_report, create_comparison_charts
from src.inference.predict import predict_image, save_deployment_artifacts

def main():
    print("=" * 80)
    print("INFRAVISION AI: FINAL BENCHMARKING & DEPLOYMENT SERIALIZATION")
    print("=" * 80)

    DEVICE = get_device()
    print(f"[Device] Using compute device: {DEVICE}")

    paths = Config.get_paths(PROJECT_ROOT)

    # 1. Build Test DataLoader
    loaders = build_dataloaders(
        crops_dir=paths["crops_dir"],
        img_size=Config.IMG_SIZE,
        batch_size=Config.BATCH_SIZE,
        num_workers=0,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD
    )
    test_loader = loaders["test_loader"]
    class_names = loaders["class_names"]
    class_weights = compute_class_weights(loaders["train_dataset"], DEVICE)

    print(f"[Dataset] Test Set Size: {len(test_loader.dataset)} samples across classes: {class_names}")

    # 2. Define Model Configurations & Checkpoint Paths
    model_configs = [
        {
            "name": "Custom CNN",
            "key": "custom_cnn",
            "model_fn": lambda: InfraVisionCNN(num_classes=Config.NUM_CLASSES),
            "ckpt": paths["custom_cnn_dir"] / "custom_cnn_best.pth",
            "cm_path": paths["confusion_matrices_dir"] / "cm_custom_cnn.png",
            "metrics_path": paths["metrics_dir"] / "custom_cnn_metrics.json"
        },
        {
            "name": "ResNet-50",
            "key": "resnet50",
            "model_fn": lambda: get_resnet50(num_classes=Config.NUM_CLASSES, pretrained=False),
            "ckpt": paths["resnet50_dir"] / "resnet50_best.pth",
            "cm_path": paths["confusion_matrices_dir"] / "cm_resnet50.png",
            "metrics_path": paths["metrics_dir"] / "resnet50_metrics.json"
        },
        {
            "name": "EfficientNet-B0",
            "key": "efficientnet_b0",
            "model_fn": lambda: get_efficientnet_b0(num_classes=Config.NUM_CLASSES, pretrained=False),
            "ckpt": paths["efficientnet_dir"] / "efficientnet_b0_best.pth",
            "cm_path": paths["confusion_matrices_dir"] / "cm_efficientnet_b0.png",
            "metrics_path": paths["metrics_dir"] / "efficientnet_b0_metrics.json"
        },
        {
            "name": "ViT-B/16",
            "key": "vit_b16",
            "model_fn": lambda: get_vit_b16(num_classes=Config.NUM_CLASSES, pretrained=False),
            "ckpt": paths["vit_dir"] / "vit_b16_best.pth",
            "cm_path": paths["confusion_matrices_dir"] / "cm_vit_b16.png",
            "metrics_path": paths["metrics_dir"] / "vit_b16_metrics.json"
        }
    ]

    benchmarks = []
    loaded_models = {}

    # 3. Evaluate Each Model
    for cfg in model_configs:
        print(f"\n--- Evaluating {cfg['name']} on Test Set ---")
        model = cfg["model_fn"]()
        if cfg["ckpt"].exists():
            checkpoint = torch.load(cfg["ckpt"], map_location=DEVICE)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model.load_state_dict(checkpoint)
            print(f" -> Successfully loaded checkpoint: {cfg['ckpt'].name}")
        else:
            print(f" -> Checkpoint {cfg['ckpt'].name} not found, initializing fresh weights.")

        model = model.to(DEVICE)
        loaded_models[cfg["name"]] = model

        report = evaluate_and_report(
            model=model,
            model_name=cfg["name"],
            test_loader=test_loader,
            device=DEVICE,
            class_weights=class_weights,
            class_names=class_names,
            save_cm_path=cfg["cm_path"],
            save_metrics_path=cfg["metrics_path"]
        )
        benchmarks.append(report)

    # 4. Consolidated Comparison Table & Ranking
    df_comp = pd.DataFrame(benchmarks)
    df_comp = df_comp.sort_values("macro_f1", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 90)
    print("CONSOLIDATED MODEL BENCHMARK COMPARISON TABLE (TEST SET)")
    print("=" * 90)
    print(df_comp.to_string(index=False))
    print("=" * 90)

    comparison_csv = paths["metrics_dir"] / "final_model_comparison.csv"
    df_comp.to_csv(comparison_csv, index=False)
    print(f"\n[Artifacts] Saved comparison CSV to: {comparison_csv}")

    # 5. Generate Multi-Metric Comparison Charts
    comparison_chart_path = paths["figures_dir"] / "model_benchmark_comparison.png"
    create_comparison_charts(df_comp, comparison_chart_path)
    print(f"[Artifacts] Saved benchmark chart to: {comparison_chart_path}")

    # 6. Select Best Model & Save Deployment Artifacts
    best_model_name = df_comp.iloc[0]["model"]
    best_macro_f1 = df_comp.iloc[0]["macro_f1"]
    print(f"\n[Selection] Winning Model: {best_model_name} (Macro F1 = {best_macro_f1:.4f})")

    best_model_obj = loaded_models[best_model_name]
    save_deployment_artifacts(
        model=best_model_obj,
        model_name=best_model_name,
        class_names=class_names,
        img_size=Config.IMG_SIZE,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD,
        save_dir=paths["models_dir"]
    )

    # 7. Qualitative Unseen Test Predictions
    print("\n[Inference Demo] Running qualitative predictions on unseen test samples...")
    test_crops = list((paths["crops_dir"] / "test").glob("*/*.jpg"))[:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    pred_records = []

    for idx, c_path in enumerate(test_crops):
        pred_res = predict_image(
            model=best_model_obj,
            image_input=c_path,
            transform=loaders["eval_transform"],
            device=DEVICE,
            class_names=class_names
        )
        actual = c_path.parent.name
        pred_class = pred_res["predicted_class"]
        conf = pred_res["confidence"]
        r_score = pred_res["risk_score"]

        pred_records.append({
            "image": c_path.name,
            "actual_class": actual,
            "predicted_class": pred_class,
            "confidence_pct": conf,
            "risk_score": r_score
        })

        ax = axes[idx // 3, idx % 3]
        img = Image.open(c_path)
        ax.imshow(img)
        is_match = (pred_class.lower() == actual.lower())
        color = "darkgreen" if is_match else "crimson"
        ax.set_title(
            f"Pred: {pred_class.upper()} ({conf:.1f}%)\nActual: {actual.upper()} | Risk: {r_score}",
            fontweight="bold", color=color, fontsize=10
        )
        ax.axis("off")

    plt.suptitle(f"InfraVision AI — Unseen Test Set Predictions ({best_model_name})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    pred_fig_path = paths["figures_dir"] / "unseen_test_predictions.png"
    plt.savefig(pred_fig_path, dpi=300)
    plt.close()
    print(f"[Artifacts] Saved test predictions visualization: {pred_fig_path}")

    pred_csv_path = paths["predictions_dir"] / "test_predictions_sample.csv"
    pd.DataFrame(pred_records).to_csv(pred_csv_path, index=False)
    print(f"[Artifacts] Saved test predictions CSV: {pred_csv_path}")

    print("\n" + "=" * 80)
    print("SUCCESS: ALL BENCHMARKS, EVALUATIONS & DEPLOYMENT ARTIFACTS FINALIZED!")
    print("=" * 80)

if __name__ == "__main__":
    main()
