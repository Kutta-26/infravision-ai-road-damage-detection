"""
InfraVision AI - PyTorch Dataset, Transforms & DataLoaders
Implements training augmentations, validation/testing evaluation pipelines, and class weighting.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, List
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_transforms(img_size: int = 224, norm_mean=None, norm_std=None) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns train and evaluation torchvision transforms.
    Train transforms include robust data augmentation (flips, rotations, color jitter).
    Evaluation transforms contain only resizing and deterministic normalization.
    """
    if norm_mean is None:
        norm_mean = [0.485, 0.456, 0.406]
    if norm_std is None:
        norm_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    return train_transform, eval_transform

def build_dataloaders(
    crops_dir: Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    norm_mean=None,
    norm_std=None
) -> Dict[str, Any]:
    """
    Creates train, val, and test PyTorch datasets and DataLoaders using ImageFolder.
    """
    crops_dir = Path(crops_dir)
    train_transform, eval_transform = get_transforms(img_size, norm_mean, norm_std)

    train_dir = crops_dir / "train"
    val_dir = crops_dir / "val"
    test_dir = crops_dir / "test"

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    is_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=is_cuda
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=is_cuda
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=is_cuda
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "class_names": train_dataset.classes,
        "num_classes": len(train_dataset.classes),
        "train_transform": train_transform,
        "eval_transform": eval_transform
    }

def compute_class_weights(train_dataset: datasets.ImageFolder, device: torch.device) -> torch.Tensor:
    """
    Calculates inverse-frequency class weights for CrossEntropyLoss:
    w_j = N_total / (N_classes * N_j)
    """
    targets = train_dataset.targets
    counts = Counter(targets)
    num_classes = len(train_dataset.classes)
    total_samples = len(targets)

    weights = []
    for cls_idx in range(num_classes):
        cnt = counts.get(cls_idx, 1)
        w = total_samples / (num_classes * max(cnt, 1))
        weights.append(w)

    return torch.tensor(weights, dtype=torch.float32, device=device)
