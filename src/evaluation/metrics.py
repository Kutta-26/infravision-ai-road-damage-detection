"""
InfraVision AI - Model Evaluation & Performance Comparison
Computes multi-metric performance evaluations (Accuracy, Precision, Recall, Macro F1,
Weighted F1, Confusion Matrix, Classification Report) and creates comparison charts.
"""

import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.training.trainer import evaluate_model
from src.models.custom_cnn import count_parameters

def evaluate_and_report(
    model: nn.Module,
    model_name: str,
    test_loader,
    device: torch.device,
    class_weights: torch.Tensor,
    class_names: List[str],
    save_cm_path: Path = None,
    save_metrics_path: Path = None
) -> Dict[str, Any]:
    """
    Evaluates a trained model on the unseen test set, calculates all academic metrics,
    measures inference latency per sample, and plots/saves the confusion matrix.
    """
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    start_eval = time.time()
    test_loss, test_acc, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)
    eval_duration = time.time() - start_eval

    num_samples = len(y_true)
    latency_ms = (eval_duration / max(num_samples, 1)) * 1000.0

    # Macro & Weighted metrics
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    total_params, trainable_params = count_parameters(model)

    print(f"\n{'=' * 60}")
    print(f"TEST EVALUATION REPORT: {model_name}")
    print(f"{'=' * 60}")
    print(f"Test Loss            : {test_loss:.4f}")
    print(f"Test Accuracy        : {test_acc * 100:.2f}%")
    print(f"Macro Precision      : {prec_macro * 100:.2f}%")
    print(f"Macro Recall         : {rec_macro * 100:.2f}%")
    print(f"Macro F1-Score       : {f1_macro * 100:.2f}%")
    print(f"Weighted F1-Score    : {f1_weighted * 100:.2f}%")
    print(f"Trainable Parameters : {trainable_params:,}")
    print(f"Inference Latency    : {latency_ms:.2f} ms / image")
    print(f"\nPer-Class Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[c.capitalize() for c in class_names])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()

    if save_cm_path:
        save_cm_path = Path(save_cm_path)
        save_cm_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_cm_path, dpi=300)
        print(f"[Evaluation] Saved confusion matrix to: {save_cm_path}")
    plt.close()

    result_dict = {
        "model": model_name,
        "test_loss": round(float(test_loss), 4),
        "accuracy": round(float(test_acc), 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "parameters": trainable_params,
        "latency_ms": round(float(latency_ms), 2)
    }

    if save_metrics_path:
        save_metrics_path = Path(save_metrics_path)
        save_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        pd.Series(result_dict).to_json(save_metrics_path, indent=4)
        print(f"[Evaluation] Saved metrics JSON to: {save_metrics_path}")

    return result_dict

def create_comparison_charts(results_df: pd.DataFrame, save_path: Path):
    """Generates comparison bar charts across all tested architectures."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Macro F1 and Accuracy
    models = results_df["model"]
    x = np.arange(len(models))
    width = 0.35

    axes[0].bar(x - width/2, results_df["macro_f1"] * 100, width, label="Macro F1 (%)", color="#2b5c8f")
    axes[0].bar(x + width/2, results_df["accuracy"] * 100, width, label="Accuracy (%)", color="#d95f02")
    axes[0].set_ylabel("Score (%)", fontsize=11)
    axes[0].set_title("Model Comparison — Macro F1 vs Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha="right")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Plot 2: Model Complexity vs Latency
    axes[1].bar(x - width/2, results_df["parameters"] / 1e6, width, label="Params (M)", color="#7570b3")
    axes[1].bar(x + width/2, results_df["latency_ms"], width, label="Latency (ms)", color="#1b9e77")
    axes[1].set_ylabel("Metric Value", fontsize=11)
    axes[1].set_title("Model Complexity & Inference Speed", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15, ha="right")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Evaluation] Saved comparison chart to: {save_path}")
