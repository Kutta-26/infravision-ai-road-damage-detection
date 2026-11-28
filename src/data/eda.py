"""
InfraVision AI - Exploratory Data Analysis & Annotation Processing
Handles YOLO coordinate conversion, validation, bounding-box statistics, and visualizations.
"""

from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

def yolo_to_pixel_bbox(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_width: int,
    img_height: int
) -> Tuple[int, int, int, int]:
    """
    Converts normalized YOLO coordinates (x_center, y_center, width, height)
    to pixel bounding box coordinates (xmin, ymin, xmax, ymax).
    """
    abs_xc = x_center * img_width
    abs_yc = y_center * img_height
    abs_w = width * img_width
    abs_h = height * img_height

    xmin = max(0, int(abs_xc - abs_w / 2.0))
    ymin = max(0, int(abs_yc - abs_h / 2.0))
    xmax = min(img_width, int(abs_xc + abs_w / 2.0))
    ymax = min(img_height, int(abs_yc + abs_h / 2.0))

    return xmin, ymin, xmax, ymax

def parse_yolo_file(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Reads a YOLO txt file and returns list of (class_id, xc, yc, w, h)."""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                    boxes.append((cls_id, xc, yc, w, h))
                except ValueError:
                    continue
    return boxes

def validate_annotations(
    image_paths: List[Path],
    yolo_dir: Path,
    img_width: int = 640,
    img_height: int = 360
) -> Dict[str, Any]:
    """
    Validates dataset integrity: checks missing labels, malformed rows,
    out-of-bounds bounding boxes, and image-label mismatches.
    """
    total_images = len(image_paths)
    missing_labels = 0
    malformed_rows = 0
    out_of_bounds_boxes = 0
    total_valid_boxes = 0
    class_counts = {0: 0, 1: 0, 2: 0}

    for img_path in image_paths:
        lbl_path = yolo_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels += 1
            continue
        
        boxes = parse_yolo_file(lbl_path)
        for cls_id, xc, yc, w, h in boxes:
            if cls_id not in [0, 1, 2]:
                malformed_rows += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                out_of_bounds_boxes += 1
                continue
            
            xmin, ymin, xmax, ymax = yolo_to_pixel_bbox(xc, yc, w, h, img_width, img_height)
            if xmax <= xmin or ymax <= ymin:
                out_of_bounds_boxes += 1
                continue
            
            total_valid_boxes += 1
            class_counts[cls_id] += 1

    return {
        "total_images": total_images,
        "missing_labels": missing_labels,
        "malformed_rows": malformed_rows,
        "out_of_bounds_boxes": out_of_bounds_boxes,
        "total_valid_boxes": total_valid_boxes,
        "class_counts": class_counts
    }

def compute_bounding_box_statistics(
    image_paths: List[Path],
    yolo_dir: Path,
    img_width: int = 640,
    img_height: int = 360
) -> Dict[str, float]:
    """Computes academic summary statistics for all bounding boxes."""
    widths, heights, areas, objects_per_img = [], [], [], []

    for img_path in image_paths:
        lbl_path = yolo_dir / f"{img_path.stem}.txt"
        boxes = parse_yolo_file(lbl_path)
        objects_per_img.append(len(boxes))

        for cls_id, xc, yc, w, h in boxes:
            xmin, ymin, xmax, ymax = yolo_to_pixel_bbox(xc, yc, w, h, img_width, img_height)
            bw = xmax - xmin
            bh = ymax - ymin
            if bw > 0 and bh > 0:
                widths.append(bw)
                heights.append(bh)
                areas.append(bw * bh)

    return {
        "count": len(widths),
        "avg_width": float(np.mean(widths)) if widths else 0.0,
        "avg_height": float(np.mean(heights)) if heights else 0.0,
        "min_width": float(np.min(widths)) if widths else 0.0,
        "max_width": float(np.max(widths)) if widths else 0.0,
        "min_height": float(np.min(heights)) if heights else 0.0,
        "max_height": float(np.max(heights)) if heights else 0.0,
        "avg_area": float(np.mean(areas)) if areas else 0.0,
        "avg_objects_per_image": float(np.mean(objects_per_img)) if objects_per_img else 0.0
    }

def plot_class_distribution(
    class_counts: Dict[int, int],
    class_mapping: Dict[int, str],
    save_path: Path
):
    """Plots and saves the dataset class distribution chart."""
    labels = [class_mapping[k].capitalize() for k in sorted(class_counts.keys())]
    values = [class_counts[k] for k in sorted(class_counts.keys())]
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=colors, edgecolor="black", alpha=0.85)
    plt.title("InfraVision AI — Road Damage Class Distribution", fontsize=13, fontweight="bold")
    plt.xlabel("Damage Category", fontsize=11)
    plt.ylabel("Number of Bounding Box Annotations", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        plt.annotate(
            f"{height:,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
