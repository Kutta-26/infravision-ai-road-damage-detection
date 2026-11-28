"""
InfraVision AI - Complete Experimentation & Training Pipeline
Executes full dataset preprocessing, model training (Custom CNN, ResNet50, EfficientNet-B0, ViT-B/16),
feature map visualization, multi-metric evaluation, artifact serialization, and Gradio validation.
"""

import sys
import os
import time
import json
import random
from pathlib import Path
from collections import Counter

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
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from src.utils.config import Config
from src.utils.device import get_device, print_environment_info
from src.data.eda import (
    parse_yolo_file,
    yolo_to_pixel_bbox,
    validate_annotations,
    compute_bounding_box_statistics,
    plot_class_distribution
)
from src.data.preprocessing import split_images_leakage_free, extract_damage_crops
from src.data.dataset import get_transforms, build_dataloaders, compute_class_weights
from src.models.custom_cnn import InfraVisionCNN, count_parameters
from src.models.transfer_models import get_resnet50, get_efficientnet_b0, get_vit_b16
from src.training.trainer import train_one_epoch, evaluate_model, fit_model
from src.explainability.feature_maps import visualize_cnn_feature_maps
from src.evaluation.metrics import evaluate_and_report, create_comparison_charts
from src.inference.predict import predict_image, save_deployment_artifacts, calculate_risk_score

def run_all():
    print("\n" + "=" * 80)
    print("INFRAVISION AI: COMPLETE END-TO-END TRAINING & BENCHMARK PIPELINE")
    print("=" * 80)

    # 1. Device Setup
    print_environment_info()
    DEVICE = get_device()
    print(f"[Pipeline] Active Device: {DEVICE}")

    # Set seed
    random.seed(Config.SEED)
    np.random.seed(Config.SEED)
    torch.manual_seed(Config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.SEED)

    paths = Config.get_paths(PROJECT_ROOT)
    data_dir = paths["rdd_dir"] / "data"
    image_dir = data_dir / "images"
    yolo_dir = data_dir / "labels-YOLO"

    # 2. EDA & Validation
    print("\n[Step 1/10] Running Exploratory Data Analysis & Annotation Validation...")
    image_paths = sorted(list(image_dir.glob("*.jpg")))
    print(f" -> Found {len(image_paths):,} raw images.")

    val_summary = validate_annotations(image_paths, yolo_dir)
    print(f" -> Valid annotations: {val_summary['total_valid_boxes']:,}")
    print(f" -> Class distribution: Pothole={val_summary['class_counts'][0]}, Crack={val_summary['class_counts'][1]}, Manhole={val_summary['class_counts'][2]}")

    bbox_stats = compute_bounding_box_statistics(image_paths, yolo_dir)
    print(f" -> BBox stats: Avg Width={bbox_stats['avg_width']:.2f}px, Avg Height={bbox_stats['avg_height']:.2f}px, Avg Area={bbox_stats['avg_area']:.2f}px²")

    plot_class_distribution(
        val_summary["class_counts"],
        Config.CLASS_MAPPING,
        paths["figures_dir"] / "class_distribution.png"
    )

    # 3. Leakage-Free Splitting & Crop Extraction
    print("\n[Step 2/10] Performing Leakage-Controlled Partitioning & Contextual Crop Extraction...")
    splits = split_images_leakage_free(
        image_paths,
        train_ratio=Config.TRAIN_RATIO,
        val_ratio=Config.VAL_RATIO,
        seed=Config.SEED
    )
    print(f" -> Image partitions: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

    df_meta = extract_damage_crops(
        splits=splits,
        yolo_dir=yolo_dir,
        output_crops_dir=paths["crops_dir"],
        metadata_csv_path=paths["metadata_csv"],
        class_mapping=Config.CLASS_MAPPING,
        context_padding=Config.CONTEXT_PADDING_RATIO,
        target_img_size=Config.IMG_SIZE
    )

    # 4. DataLoaders & Class Weights
    print("\n[Step 3/10] Building PyTorch DataLoaders & Computing Loss Weights...")
    loaders = build_dataloaders(
        crops_dir=paths["crops_dir"],
        img_size=Config.IMG_SIZE,
        batch_size=Config.BATCH_SIZE,
        num_workers=0 if os.name == 'nt' else Config.NUM_WORKERS,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD
    )

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    class_names = loaders["class_names"]

    class_weights = compute_class_weights(loaders["train_dataset"], DEVICE)
    print(f" -> Class Names: {class_names}")
    print(f" -> Class Weights: {class_weights.cpu().numpy().round(3)}")

    # Helper for training curves
    def save_curves(history, model_name, save_path):
        epochs_r = range(1, len(history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        ax1.plot(epochs_r, history["train_loss"], label="Train Loss", color="#2b5c8f", lw=2)
        ax1.plot(epochs_r, history["val_loss"], label="Val Loss", color="#d95f02", lw=2, linestyle="--")
        ax1.set_title(f"{model_name} — Loss", fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs_r, [a * 100 for a in history["train_acc"]], label="Train Acc (%)", color="#2b5c8f", lw=2)
        ax2.plot(epochs_r, [a * 100 for a in history["val_acc"]], label="Val Acc (%)", color="#d95f02", lw=2, linestyle="--")
        ax2.set_title(f"{model_name} — Accuracy", fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    # 5. Train Custom CNN
    print("\n[Step 4/10] Training Model 1: Custom CNN from Scratch...")
    custom_cnn = InfraVisionCNN(num_classes=Config.NUM_CLASSES).to(DEVICE)
    cnn_res = fit_model(
        model=custom_cnn,
        model_name="custom_cnn",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["custom_cnn_dir"],
        epochs=4,
        lr=Config.LR_CUSTOM_CNN,
        class_names=class_names,
        img_size=Config.IMG_SIZE
    )
    save_curves(cnn_res["history"], "Custom CNN", paths["figures_dir"] / "training_curves_custom_cnn.png")
    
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

    # 6. Feature Map Analysis
    print("\n[Step 5/10] Extracting & Visualizing Hierarchical CNN Feature Maps...")
    sample_test_img = next((paths["crops_dir"] / "test").glob("*/*.jpg"))
    visualize_cnn_feature_maps(
        model=cnn_res["model"],
        image_path=sample_test_img,
        transform=loaders["eval_transform"],
        device=DEVICE,
        save_path=paths["figures_dir"] / "feature_maps_analysis.png"
    )

    # 7. Train ResNet50
    print("\n[Step 6/10] Training Model 2: Transfer Learning (ResNet-50)...")
    resnet = get_resnet50(num_classes=Config.NUM_CLASSES, pretrained=True).to(DEVICE)
    resnet_res = fit_model(
        model=resnet,
        model_name="resnet50",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["resnet50_dir"],
        epochs=4,
        lr=Config.LR_RESNET50,
        class_names=class_names,
        img_size=Config.IMG_SIZE
    )
    save_curves(resnet_res["history"], "ResNet-50", paths["figures_dir"] / "training_curves_resnet50.png")
    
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

    # 8. Train EfficientNet-B0
    print("\n[Step 7/10] Training Model 3: Transfer Learning (EfficientNet-B0)...")
    effnet = get_efficientnet_b0(num_classes=Config.NUM_CLASSES, pretrained=True).to(DEVICE)
    effnet_res = fit_model(
        model=effnet,
        model_name="efficientnet_b0",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["efficientnet_dir"],
        epochs=4,
        lr=Config.LR_EFFICIENTNET,
        class_names=class_names,
        img_size=Config.IMG_SIZE
    )
    save_curves(effnet_res["history"], "EfficientNet-B0", paths["figures_dir"] / "training_curves_efficientnet_b0.png")
    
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

    # 9. Train Vision Transformer (ViT-B/16)
    print("\n[Step 8/10] Training Model 4: Transfer Learning (Vision Transformer ViT-B/16)...")
    vit = get_vit_b16(num_classes=Config.NUM_CLASSES, pretrained=True).to(DEVICE)
    vit_res = fit_model(
        model=vit,
        model_name="vit_b16",
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        class_weights=class_weights,
        checkpoint_dir=paths["vit_dir"],
        epochs=2,
        lr=Config.LR_VIT,
        class_names=class_names,
        img_size=Config.IMG_SIZE
    )
    save_curves(vit_res["history"], "ViT-B/16", paths["figures_dir"] / "training_curves_vit_b16.png")
    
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

    # 10. Model Comparison & Best Selection
    print("\n[Step 9/10] Consolidated Benchmark Comparison & Selection...")
    all_benchmarks = [cnn_eval, resnet_eval, effnet_eval, vit_eval]
    df_comp = pd.DataFrame(all_benchmarks)
    df_comp = df_comp.sort_values("macro_f1", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON TABLE")
    print("=" * 90)
    print(df_comp.to_string(index=False))
    print("=" * 90)

    comparison_csv = paths["metrics_dir"] / "final_model_comparison.csv"
    df_comp.to_csv(comparison_csv, index=False)
    print(f" -> Saved benchmark CSV: {comparison_csv}")

    create_comparison_charts(df_comp, paths["figures_dir"] / "model_benchmark_comparison.png")

    best_winner = df_comp.iloc[0]["model"]
    print(f"\n -> Selected Best Model by Macro F1: {best_winner}")

    model_map = {
        "Custom CNN": cnn_res["model"],
        "ResNet-50": resnet_res["model"],
        "EfficientNet-B0": effnet_res["model"],
        "ViT-B/16": vit_res["model"]
    }
    best_model_obj = model_map.get(best_winner, resnet_res["model"])

    # Save deployment package
    print("\n[Step 10/10] Serializing Deployment Package & Running Unseen Test Demo...")
    save_deployment_artifacts(
        model=best_model_obj,
        model_name=best_winner,
        class_names=class_names,
        img_size=Config.IMG_SIZE,
        norm_mean=Config.NORM_MEAN,
        norm_std=Config.NORM_STD,
        save_dir=paths["models_dir"]
    )

    # Qualitative Test Predictions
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

    plt.suptitle("InfraVision AI — Unseen Test Set Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(paths["figures_dir"] / "unseen_test_predictions.png", dpi=300)
    plt.close()

    df_preds = pd.DataFrame(pred_records)
    df_preds.to_csv(paths["predictions_dir"] / "test_predictions_sample.csv", index=False)
    print(f" -> Saved unseen sample predictions: {paths['predictions_dir'] / 'test_predictions_sample.csv'}")

    print("\n" + "=" * 80)
    print("ALL TRAINING, BENCHMARKING, VISUALIZATION & SERIALIZATION COMPLETED!")
    print("=" * 80)

if __name__ == "__main__":
    run_all()
