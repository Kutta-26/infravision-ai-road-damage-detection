"""
InfraVision AI - High-Accuracy 3-Class Training & Benchmark Pipeline
Trains EfficientNet-B0, ResNet-50, ViT-B/16, and Custom CNN with:
- Rich geometric & photometric augmentations + RandomErasing
- Dampened class weighting + Label Smoothing (0.05)
- Differential learning rates + Linear Warmup + Cosine Annealing LR
- Mixed-Precision (AMP) GPU acceleration & Gradient Clipping
- Validation-accuracy checkpointing & 2x Test-Time Augmentation (TTA)
"""
import sys
import csv
import time
import json
import random
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(r"d:\NNDL PROJECT")
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.utils.config import Config
from src.utils.device import get_device
from src.models.custom_cnn import InfraVisionCNN, count_parameters
from src.models.transfer_models import get_resnet50, get_efficientnet_b0, get_vit_b16
from src.explainability.gradcam import compute_gradcam


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CachedImageDataset(Dataset):
    """Preloads an ImageFolder dataset into RAM once to eliminate disk I/O bottlenecks."""
    def __init__(self, root: Path, transform=None):
        folder = datasets.ImageFolder(root)
        self.classes = folder.classes
        self.targets = folder.targets
        self.transform = transform
        self.images = []
        for path, _ in folder.samples:
            with Image.open(path) as img:
                self.images.append(img.convert("RGB").copy())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def evaluate_with_tta(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_tta: bool = True
):
    """Evaluates model on a DataLoader, optionally averaging with horizontal-flip TTA."""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            logits = model(imgs)
            loss = criterion(logits, lbls)
            running_loss += loss.item() * imgs.size(0)

            probs = torch.softmax(logits, dim=1)
            if use_tta:
                imgs_flip = torch.flip(imgs, dims=[3])
                logits_flip = model(imgs_flip)
                probs = 0.5 * (probs + torch.softmax(logits_flip, dim=1))

            preds = probs.argmax(dim=1)
            all_labels.extend(lbls.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    total = len(all_labels)
    avg_loss = running_loss / max(total, 1)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    acc = accuracy_score(y_true, y_pred)
    return avg_loss, acc, y_true, y_pred


def full_test_report(
    model: nn.Module,
    model_name: str,
    test_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    class_names: list,
    save_cm_path: Path,
    save_metrics_path: Path,
    use_tta: bool = True
):
    """Runs final test evaluation, prints report, and saves confusion matrix & JSON."""
    start_eval = time.time()
    test_loss, test_acc, y_true, y_pred = evaluate_with_tta(
        model, test_loader, criterion, device, use_tta=use_tta
    )
    eval_duration = time.time() - start_eval
    latency_ms = (eval_duration / max(len(y_true), 1)) * 1000.0

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    _, trainable_params = count_parameters(model)

    print(f"\n{'=' * 65}", flush=True)
    print(f"TEST EVALUATION REPORT: {model_name} (TTA={use_tta})", flush=True)
    print(f"{'=' * 65}", flush=True)
    print(f"Test Loss            : {test_loss:.4f}", flush=True)
    print(f"Test Accuracy        : {test_acc * 100:.2f}%", flush=True)
    print(f"Macro Precision      : {prec_macro * 100:.2f}%", flush=True)
    print(f"Macro Recall         : {rec_macro * 100:.2f}%", flush=True)
    print(f"Macro F1-Score       : {f1_macro * 100:.2f}%", flush=True)
    print(f"Weighted F1-Score    : {f1_weighted * 100:.2f}%", flush=True)
    print(f"Trainable Parameters : {trainable_params:,}", flush=True)
    print(f"Inference Latency    : {latency_ms:.2f} ms / image", flush=True)
    print("\nPer-Class Classification Report:\n", flush=True)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0), flush=True)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[c.capitalize() for c in class_names])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_cm_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_cm_path, dpi=300)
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

    save_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_metrics_path, "w") as f:
        json.dump(result_dict, f, indent=4)

    return result_dict


def build_optimizer(model: nn.Module, name: str, base_lr: float) -> optim.Optimizer:
    """Builds AdamW with higher LR on the classification head for transfer models."""
    if "EfficientNet" in name:
        head_params = list(model.classifier.parameters())
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
        param_groups = [
            {"params": backbone_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * 2.5},
        ]
    elif "ResNet" in name:
        head_params = list(model.fc.parameters())
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        param_groups = [
            {"params": backbone_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * 2.5},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": base_lr}]

    return optim.AdamW(param_groups, lr=base_lr, weight_decay=1e-4)


def train_model(
    model: nn.Module,
    name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    lr: float
):
    print(f"\n--- Training {name} ({epochs} epochs, base_lr={lr}) ---", flush=True)
    optimizer = build_optimizer(model, name, lr)

    warmup_epochs = min(2, max(1, epochs // 6))
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None
    start = time.time()

    for ep in range(epochs):
        model.train()
        r_loss, correct, total_s = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(imgs)
                loss = criterion(out, lbls)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            r_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == lbls).sum().item()
            total_s += lbls.size(0)

        scheduler.step()
        t_loss = r_loss / max(total_s, 1)
        t_acc = correct / max(total_s, 1)

        v_loss, v_acc, _, _ = evaluate_with_tta(model, val_loader, criterion, device, use_tta=False)
        print(
            f" Epoch [{ep+1:02d}/{epochs:02d}] | "
            f"Train Loss: {t_loss:.4f}, Acc: {t_acc*100:.2f}% | "
            f"Val Loss: {v_loss:.4f}, Acc: {v_acc*100:.2f}%",
            flush=True
        )

        # Save best checkpoint by validation accuracy (tie-break by validation loss)
        if (v_acc > best_val_acc) or (v_acc == best_val_acc and v_loss < best_val_loss):
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    duration = time.time() - start
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f" -> Best Val Acc for {name}: {best_val_acc*100:.2f}% (Loss: {best_val_loss:.4f}) in {duration:.1f}s", flush=True)
    return model, duration


def main():
    set_seed(Config.SEED)
    print("=" * 80, flush=True)
    print("INFRAVISION AI: HIGH-ACCURACY 3-CLASS TRAINING & BENCHMARK", flush=True)
    print("=" * 80, flush=True)

    DEVICE = get_device()
    print(f"[Device] Compute target: {DEVICE}", flush=True)

    paths = Config.get_paths(PROJECT_ROOT)
    crops_dir = paths["crops_dir"]

    # 1. Transforms
    eval_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD)
    ])

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(Config.IMG_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomAffine(degrees=15, translate=(0.06, 0.06)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12))
    ])

    # 2. Datasets & DataLoaders (preloaded in RAM for fast GPU training)
    print("[Data] Preloading dataset crops into memory...", flush=True)
    train_dataset = CachedImageDataset(crops_dir / "train", transform=train_transform)
    val_dataset = CachedImageDataset(crops_dir / "val", transform=eval_transform)
    test_dataset = CachedImageDataset(crops_dir / "test", transform=eval_transform)

    pin_mem = DEVICE.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=pin_mem)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=pin_mem)

    class_names = train_dataset.classes
    print(f" -> Class Names: {class_names}", flush=True)
    print(f" -> Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}", flush=True)

    # Dampened inverse-frequency weights (sqrt) + label smoothing for higher accuracy & balanced F1
    counts = Counter(train_dataset.targets)
    total = len(train_dataset)
    n_classes = len(class_names)
    weights = [(total / (n_classes * counts[i])) ** 0.5 for i in range(n_classes)]
    class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    print(f" -> Dampened Class Weights: {class_weights.cpu().numpy().round(3)}", flush=True)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    # 3. Train & Evaluate All 4 Architectures
    model_specs = [
        ("EfficientNet-B0", get_efficientnet_b0(num_classes=3, pretrained=True), 22, 2e-4,
         paths["efficientnet_dir"] / "efficientnet_b0_best.pth",
         paths["confusion_matrices_dir"] / "cm_efficientnet_b0.png",
         paths["metrics_dir"] / "efficientnet_b0_metrics.json"),
        ("ResNet-50", get_resnet50(num_classes=3, pretrained=True), 20, 1.5e-4,
         paths["resnet50_dir"] / "resnet50_best.pth",
         paths["confusion_matrices_dir"] / "cm_resnet50.png",
         paths["metrics_dir"] / "resnet50_metrics.json"),
        ("ViT-B/16", get_vit_b16(num_classes=3, pretrained=True), 8, 5e-5,
         paths["vit_dir"] / "vit_b16_best.pth",
         paths["confusion_matrices_dir"] / "cm_vit_b16.png",
         paths["metrics_dir"] / "vit_b16_metrics.json"),
        ("Custom CNN", InfraVisionCNN(num_classes=3), 15, 1e-3,
         paths["custom_cnn_dir"] / "custom_cnn_best.pth",
         paths["confusion_matrices_dir"] / "cm_custom_cnn.png",
         paths["metrics_dir"] / "custom_cnn_metrics.json"),
    ]

    trained_models = {}
    benchmarks = []

    for name, model, epochs, lr, ckpt_path, cm_path, metrics_path in model_specs:
        model = model.to(DEVICE)
        if name in ("EfficientNet-B0", "ResNet-50") and ckpt_path.exists():
            print(f"\n[Skip] Loading recently trained {name} from {ckpt_path}", flush=True)
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
            duration = 0.0
        else:
            model, duration = train_model(
                model, name, train_loader, val_loader, criterion, DEVICE, epochs=epochs, lr=lr
            )
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        eval_res = full_test_report(
            model=model,
            model_name=name,
            test_loader=test_loader,
            device=DEVICE,
            criterion=criterion,
            class_names=class_names,
            save_cm_path=cm_path,
            save_metrics_path=metrics_path,
            use_tta=True
        )
        eval_res["train_time_sec"] = round(duration, 1)
        benchmarks.append(eval_res)
        trained_models[name] = model

    # 4. Evaluate Soft-Voting Ensemble (EfficientNet-B0 + ResNet-50 + ViT-B/16) with 2x TTA
    ens_models = [trained_models["EfficientNet-B0"], trained_models["ResNet-50"], trained_models["ViT-B/16"]]
    for m in ens_models:
        m.eval()
    all_labels, all_preds = [], []
    t_ens_start = time.time()
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            imgs_flip = torch.flip(imgs, dims=[3])
            probs_sum = None
            for m in ens_models:
                p = 0.5 * (torch.softmax(m(imgs), dim=1) + torch.softmax(m(imgs_flip), dim=1))
                probs_sum = p if probs_sum is None else (probs_sum + p)
            preds = (probs_sum / len(ens_models)).argmax(dim=1)
            all_labels.extend(lbls.numpy())
            all_preds.extend(preds.cpu().numpy())
    ens_lat = ((time.time() - t_ens_start) / max(len(all_labels), 1)) * 1000.0
    y_true_ens, y_pred_ens = np.array(all_labels), np.array(all_preds)
    ens_acc = accuracy_score(y_true_ens, y_pred_ens)
    ens_p, ens_r, ens_f1, _ = precision_recall_fscore_support(y_true_ens, y_pred_ens, average="macro", zero_division=0)
    _, _, ens_wf1, _ = precision_recall_fscore_support(y_true_ens, y_pred_ens, average="weighted", zero_division=0)
    print(f"\n{'=' * 65}", flush=True)
    print(f"ENSEMBLE (EfficientNet-B0 + ResNet-50 + ViT-B/16, 2x TTA)", flush=True)
    print(f"Test Accuracy: {ens_acc*100:.2f}% | Macro F1: {ens_f1*100:.2f}% | Weighted F1: {ens_wf1*100:.2f}% | Latency: {ens_lat:.2f} ms", flush=True)
    print(classification_report(y_true_ens, y_pred_ens, target_names=class_names, zero_division=0), flush=True)

    cm_ens = confusion_matrix(y_true_ens, y_pred_ens)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm_ens, display_labels=[c.capitalize() for c in class_names]).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix — 3-Model Ensemble (TTA)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(paths["confusion_matrices_dir"] / "cm_ensemble.png", dpi=300)
    plt.close()

    with open(paths["metrics_dir"] / "ensemble_metrics.json", "w") as f:
        json.dump({
            "model": "Ensemble (EffNet+ResNet+ViT)",
            "accuracy": round(float(ens_acc), 4),
            "macro_precision": round(float(ens_p), 4),
            "macro_recall": round(float(ens_r), 4),
            "macro_f1": round(float(ens_f1), 4),
            "weighted_f1": round(float(ens_wf1), 4),
            "latency_ms": round(float(ens_lat), 2)
        }, f, indent=4)

    # 5. Consolidated Benchmark Table
    benchmarks.sort(key=lambda x: x["accuracy"], reverse=True)
    print("\n" + "=" * 95, flush=True)
    print("FINAL 3-CLASS TEST BENCHMARK COMPARISON (WITH 2x TTA)", flush=True)
    print("=" * 95, flush=True)
    header = f"{'Model':<18} {'Loss':>8} {'Acc (%)':>9} {'Macro P':>9} {'Macro R':>9} {'Macro F1':>9} {'Wtd F1':>9} {'Params':>11} {'Lat(ms)':>8}"
    print(header, flush=True)
    print("-" * 95, flush=True)
    for r in benchmarks:
        print(
            f"{r['model']:<18} {r['test_loss']:>8.4f} {r['accuracy']*100:>8.2f}% "
            f"{r['macro_precision']*100:>8.2f}% {r['macro_recall']*100:>8.2f}% "
            f"{r['macro_f1']*100:>8.2f}% {r['weighted_f1']*100:>8.2f}% "
            f"{r['parameters']:>11,} {r['latency_ms']:>8.2f}",
            flush=True
        )
    print("=" * 95, flush=True)

    csv_path = paths["metrics_dir"] / "final_model_comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "test_loss", "accuracy", "macro_precision", "macro_recall",
        "macro_f1", "weighted_f1", "parameters", "latency_ms", "train_time_sec"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(benchmarks)

    # Plot comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    m_names = [r["model"] for r in benchmarks]
    x = np.arange(len(m_names))
    w = 0.35
    axes[0].bar(x - w/2, [r["accuracy"] * 100 for r in benchmarks], w, label="Accuracy (%)", color="#1f77b4")
    axes[0].bar(x + w/2, [r["macro_f1"] * 100 for r in benchmarks], w, label="Macro F1 (%)", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_names)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Test Accuracy & Macro F1 Comparison", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(m_names, [r["latency_ms"] for r in benchmarks], color="#ff7f0e")
    axes[1].set_ylabel("Latency (ms / image)")
    axes[1].set_title("Inference Latency Comparison", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart_path = paths["figures_dir"] / "model_benchmark_comparison.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=300)
    plt.close()

    # 5. Select Winner & Save Deployment Package
    winner_row = benchmarks[0]
    winner_name = winner_row["model"]
    winner_model = trained_models[winner_name]

    models_dir = paths["models_dir"]
    torch.save(winner_model.state_dict(), models_dir / "best_model.pth")
    with open(models_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    model_config = {
        "model_name": winner_name,
        "num_classes": 3,
        "class_names": class_names,
        "img_size": Config.IMG_SIZE,
        "norm_mean": Config.NORM_MEAN,
        "norm_std": Config.NORM_STD,
        "plain_road_null_activation_threshold": 0.50,
        "tta_enabled": True,
        "test_accuracy": float(winner_row["accuracy"]),
        "macro_f1": float(winner_row["macro_f1"]),
        "weighted_f1": float(winner_row["weighted_f1"])
    }
    with open(models_dir / "model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)
    print(f"\n[Deployment] Winner: {winner_name} ({winner_row['accuracy']*100:.2f}% Acc) saved to {models_dir / 'best_model.pth'}", flush=True)

    # 6. Generate Grad-CAM Panel (only for CNN/ViT-compatible CNN models; fallback to EfficientNet-B0 if ViT won)
    gradcam_model_name = winner_name if "ViT" not in winner_name else "EfficientNet-B0"
    gradcam_model = trained_models[gradcam_model_name]

    sample_dict = {
        "Pothole": PROJECT_ROOT / "app" / "examples" / "pothole_sample.jpg",
        "Crack": PROJECT_ROOT / "app" / "examples" / "crack_sample.jpg",
        "Manhole": PROJECT_ROOT / "app" / "examples" / "manhole_sample.jpg"
    }
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    for row_idx, (class_title, img_path) in enumerate(sample_dict.items()):
        if img_path.exists():
            img = Image.open(img_path)
            overlay_pil, heatmap_pil, _, pred_idx = compute_gradcam(
                model=gradcam_model,
                image_pil=img,
                transform=eval_transform,
                device=DEVICE
            )
            pred_name = class_names[pred_idx].upper()

            axes[row_idx, 0].imshow(img)
            axes[row_idx, 0].set_title(f"Target: {class_title} (Original)", fontsize=11, fontweight="bold")
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(heatmap_pil)
            axes[row_idx, 1].set_title("Grad-CAM Heatmap", fontsize=11, fontweight="bold")
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(overlay_pil)
            axes[row_idx, 2].set_title(f"Pred: {pred_name} (Overlay)", fontsize=11, fontweight="bold", color="darkgreen")
            axes[row_idx, 2].axis("off")

    plt.suptitle(f"InfraVision AI — Grad-CAM Visual Explainability ({gradcam_model_name})", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(paths["figures_dir"] / "gradcam_explainability.png", dpi=300)
    plt.close()
    print("[Grad-CAM] Saved explainability figure to results/figures/gradcam_explainability.png", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("HIGH-ACCURACY TRAINING, BENCHMARK & DEPLOYMENT COMPLETE!", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
