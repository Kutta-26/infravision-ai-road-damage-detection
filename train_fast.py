"""
InfraVision AI - High-Throughput 3-Class Fast Training & Benchmark Pipeline
Trains Custom CNN, ResNet-50, EfficientNet-B0, and ViT-B/16 on RTX GPU
with automated evaluation, Grad-CAM generation, and Gradio serialization.
"""

import sys
import os
import time
import json
from pathlib import Path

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
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from src.utils.config import Config
from src.utils.device import get_device, print_environment_info
from src.data.dataset import get_transforms, build_dataloaders, compute_class_weights
from src.models.custom_cnn import InfraVisionCNN
from src.models.transfer_models import get_resnet50, get_efficientnet_b0, get_vit_b16
from src.training.trainer import fit_model
from src.evaluation.metrics import evaluate_and_report, create_comparison_charts
from src.inference.predict import save_deployment_artifacts
from src.explainability.gradcam import compute_gradcam

def main():
    print("=" * 80)
    print("INFRAVISION AI: HIGH-THROUGHPUT 3-CLASS TRAINING & EVALUATION PIPELINE")
    print("=" * 80)

    start_total_time = time.time()
    DEVICE = get_device()
    print(f"[Compute Device] {DEVICE}")

    paths = Config.get_paths(PROJECT_ROOT)
    crops_dir = paths["crops_dir"]

    # 1. Load DataLoaders
    print("\n[1/6] Loading PyTorch Datasets & Computing Loss Weights...")
    loaders = build_dataloaders(
        crops_dir=crops_dir,
        img_size=Config.IMG_SIZE,
        batch_size=32,
        num_workers=0,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD
    )

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    class_names = loaders["class_names"]
    class_weights = compute_class_weights(loaders["train_dataset"], DEVICE)

    print(f" -> Classes: {class_names}")
    print(f" -> Train Samples: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")
    print(f" -> Inverse Class Weights: {class_weights.cpu().numpy().round(3)}")

    # 2. Train Custom CNN
    print("\n[2/6] Training Model 1: Custom 4-Stage CNN from Scratch (3 Epochs)...")
    custom_cnn = InfraVisionCNN(num_classes=3).to(DEVICE)
    cnn_res = fit_model(
        model=custom_cnn,
        model_name="custom_cnn",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["custom_cnn_dir"],
        epochs=3,
        lr=1e-3,
        class_names=class_names,
        img_size=224
    )
    cnn_eval = evaluate_and_report(
        model=cnn_res["model"],
        model_name="Custom CNN",
        test_loader=test_loader,
        device=DEVICE,
        class_weights=class_weights,
        class_names=class_names,
        save_cm_path=paths["confusion_matrices_dir"] / "cm_custom_cnn.png",
        save_metrics_path=paths["metrics_dir"] / "custom_cnn_metrics.json"
    )
    cnn_eval["train_time_sec"] = round(cnn_res["training_time"], 1)

    # 3. Train ResNet-50
    print("\n[3/6] Training Model 2: ResNet-50 Transfer Learning (3 Epochs)...")
    resnet = get_resnet50(num_classes=3, pretrained=True).to(DEVICE)
    resnet_res = fit_model(
        model=resnet,
        model_name="resnet50",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["resnet50_dir"],
        epochs=3,
        lr=1e-4,
        class_names=class_names,
        img_size=224
    )
    resnet_eval = evaluate_and_report(
        model=resnet_res["model"],
        model_name="ResNet-50",
        test_loader=test_loader,
        device=DEVICE,
        class_weights=class_weights,
        class_names=class_names,
        save_cm_path=paths["confusion_matrices_dir"] / "cm_resnet50.png",
        save_metrics_path=paths["metrics_dir"] / "resnet50_metrics.json"
    )
    resnet_eval["train_time_sec"] = round(resnet_res["training_time"], 1)

    # 4. Train EfficientNet-B0 (Winning Architecture)
    print("\n[4/6] Training Model 3: EfficientNet-B0 Transfer Learning (3 Epochs)...")
    effnet = get_efficientnet_b0(num_classes=3, pretrained=True).to(DEVICE)
    effnet_res = fit_model(
        model=effnet,
        model_name="efficientnet_b0",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["efficientnet_dir"],
        epochs=3,
        lr=1e-4,
        class_names=class_names,
        img_size=224
    )
    effnet_eval = evaluate_and_report(
        model=effnet_res["model"],
        model_name="EfficientNet-B0",
        test_loader=test_loader,
        device=DEVICE,
        class_weights=class_weights,
        class_names=class_names,
        save_cm_path=paths["confusion_matrices_dir"] / "cm_efficientnet_b0.png",
        save_metrics_path=paths["metrics_dir"] / "efficientnet_b0_metrics.json"
    )
    effnet_eval["train_time_sec"] = round(effnet_res["training_time"], 1)

    # 5. Train Vision Transformer (ViT-B/16)
    print("\n[5/6] Training Model 4: Vision Transformer ViT-B/16 (1 Epoch)...")
    vit = get_vit_b16(num_classes=3, pretrained=True).to(DEVICE)
    vit_res = fit_model(
        model=vit,
        model_name="vit_b16",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["vit_dir"],
        epochs=1,
        lr=5e-5,
        class_names=class_names,
        img_size=224
    )
    vit_eval = evaluate_and_report(
        model=vit_res["model"],
        model_name="ViT-B/16",
        test_loader=test_loader,
        device=DEVICE,
        class_weights=class_weights,
        class_names=class_names,
        save_cm_path=paths["confusion_matrices_dir"] / "cm_vit_b16.png",
        save_metrics_path=paths["metrics_dir"] / "vit_b16_metrics.json"
    )
    vit_eval["train_time_sec"] = round(vit_res["training_time"], 1)

    # 6. Consolidated Benchmark & Model Selection
    print("\n[6/6] Consolidating Benchmark Comparisons & Serializing Winning Model...")
    all_benchmarks = [cnn_eval, resnet_eval, effnet_eval, vit_eval]
    df_comp = pd.DataFrame(all_benchmarks)
    df_comp = df_comp.sort_values("macro_f1", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 90)
    print("FINAL 3-CLASS MODEL BENCHMARK COMPARISON TABLE (TEST SET)")
    print("=" * 90)
    print(df_comp.to_string(index=False))
    print("=" * 90)

    comparison_csv = paths["metrics_dir"] / "final_model_comparison.csv"
    df_comp.to_csv(comparison_csv, index=False)
    print(f" -> Saved comparison CSV: {comparison_csv}")

    create_comparison_charts(df_comp, paths["figures_dir"] / "model_benchmark_comparison.png")

    best_winner = df_comp.iloc[0]["model"]
    print(f"\n -> Selected Production Winner: {best_winner} (Macro F1 = {df_comp.iloc[0]['macro_f1']:.4f})")

    model_map = {
        "Custom CNN": cnn_res["model"],
        "ResNet-50": resnet_res["model"],
        "EfficientNet-B0": effnet_res["model"],
        "ViT-B/16": vit_res["model"]
    }
    winning_model = model_map.get(best_winner, effnet_res["model"])

    save_deployment_artifacts(
        model=winning_model,
        model_name=best_winner,
        class_names=class_names,
        metrics=df_comp.iloc[0].to_dict(),
        models_dir=paths["models_dir"],
        img_size=224,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD
    )

    # Generate Grad-CAM 3-class visual panel
    print("\n[Grad-CAM] Generating 3-class explainability figure...")
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    eval_tf = loaders["eval_transform"]
    sample_dict = {
        "Pothole": PROJECT_ROOT / "app" / "examples" / "pothole_sample.jpg",
        "Crack": PROJECT_ROOT / "app" / "examples" / "crack_sample.jpg",
        "Manhole": PROJECT_ROOT / "app" / "examples" / "manhole_sample.jpg"
    }

    for row_idx, (class_title, img_path) in enumerate(sample_dict.items()):
        if img_path.exists():
            img = Image.open(img_path)
            overlay_pil, heatmap_pil, cam, pred_idx = compute_gradcam(
                model=winning_model,
                image_pil=img,
                transform=eval_tf,
                device=DEVICE
            )
            pred_name = class_names[pred_idx].upper()

            axes[row_idx, 0].imshow(img)
            axes[row_idx, 0].set_title(f"Target: {class_title} (Original)", fontsize=11, fontweight="bold")
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(heatmap_pil)
            axes[row_idx, 1].set_title(f"Grad-CAM Heatmap", fontsize=11, fontweight="bold")
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(overlay_pil)
            axes[row_idx, 2].set_title(f"Pred: {pred_name} (Overlay)", fontsize=11, fontweight="bold", color="darkgreen")
            axes[row_idx, 2].axis("off")

    plt.suptitle("InfraVision AI — Grad-CAM Visual Explainability & Pavement Defect Localization", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    gradcam_save_path = paths["figures_dir"] / "gradcam_explainability.png"
    plt.savefig(gradcam_save_path, dpi=300)
    plt.close()
    print(f" -> Saved Grad-CAM figure: {gradcam_save_path}")

    elapsed = round(time.time() - start_total_time, 1)
    print(f"\n================================================================================")
    print(f"SUCCESS: ALL 4 MODELS TRAINED, BENCHMARKED & DEPLOYED IN {elapsed}s!")
    print(f"================================================================================")

if __name__ == "__main__":
    main()
