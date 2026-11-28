"""
InfraVision AI - Leakage-Controlled Dataset Preparation & Contextual Crop Extraction
Extracts padded contextual damage crops (Pothole, Crack, Manhole)
with guaranteed disjoint image-level splits.
"""

import os
import random
from pathlib import Path
from typing import List, Dict, Tuple, Any
import pandas as pd
from PIL import Image

from src.data.eda import parse_yolo_file, yolo_to_pixel_bbox

def split_images_leakage_free(
    image_paths: List[Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[Path]]:
    """
    Performs deterministic image-level splitting to prevent data leakage.
    Ensures that all objects from a single original image belong to the exact same split.
    """
    sorted_paths = sorted(image_paths)
    rng = random.Random(seed)
    shuffled_paths = sorted_paths.copy()
    rng.shuffle(shuffled_paths)

    total = len(shuffled_paths)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_imgs = shuffled_paths[:train_end]
    val_imgs = shuffled_paths[train_end:val_end]
    test_imgs = shuffled_paths[val_end:]

    # Mathematical disjointness validation
    set_train = set(p.name for p in train_imgs)
    set_val = set(p.name for p in val_imgs)
    set_test = set(p.name for p in test_imgs)

    assert len(set_train & set_val) == 0, "Data leakage detected: Train and Val sets overlap!"
    assert len(set_train & set_test) == 0, "Data leakage detected: Train and Test sets overlap!"
    assert len(set_val & set_test) == 0, "Data leakage detected: Val and Test sets overlap!"

    return {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }

def extract_damage_crops(
    splits: Dict[str, List[Path]],
    yolo_dir: Path,
    output_crops_dir: Path,
    metadata_csv_path: Path,
    class_mapping: Dict[int, str],
    context_padding: float = 0.50,
    target_img_size: int = 224
) -> pd.DataFrame:
    """
    Extracts damage bounding boxes (Pothole, Crack, Manhole) with 50% contextual padding.
    """
    metadata_rows = []
    output_crops_dir = Path(output_crops_dir)
    
    # Create target directories
    for split_name in ["train", "val", "test"]:
        for cls_name in class_mapping.values():
            (output_crops_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    crop_counter = 0
    total_imgs = sum(len(v) for v in splits.values())
    processed_imgs = 0

    print(f"[Preprocessing] Extracting contextual damage crops from {total_imgs} images...", flush=True)

    for split_name, img_paths in splits.items():
        for img_path in img_paths:
            processed_imgs += 1
            if processed_imgs % 500 == 0 or processed_imgs == total_imgs:
                print(f"[Preprocessing] Processed {processed_imgs}/{total_imgs} images (Total crops: {crop_counter})...", flush=True)

            lbl_path = yolo_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_file(lbl_path) if lbl_path.exists() else []

            try:
                with Image.open(img_path) as full_img:
                    w_img, h_img = full_img.size

                    for box_idx, (cls_id, xc, yc, bw, bh) in enumerate(boxes):
                        if cls_id not in class_mapping:
                            continue
                        
                        cls_name = class_mapping[cls_id]
                        xmin, ymin, xmax, ymax = yolo_to_pixel_bbox(xc, yc, bw, bh, w_img, h_img)
                        
                        box_w = xmax - xmin
                        box_h = ymax - ymin
                        if box_w <= 0 or box_h <= 0:
                            continue

                        # Add contextual padding
                        pad_x = int(box_w * context_padding)
                        pad_y = int(box_h * context_padding)

                        crop_xmin = max(0, xmin - pad_x)
                        crop_ymin = max(0, ymin - pad_y)
                        crop_xmax = min(w_img, xmax + pad_x)
                        crop_ymax = min(h_img, ymax + pad_y)

                        crop_img = full_img.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))
                        crop_resized = crop_img.resize((target_img_size, target_img_size), Image.Resampling.BILINEAR)

                        crop_filename = f"{img_path.stem}_crop_{box_idx}_{cls_name}.jpg"
                        crop_save_path = output_crops_dir / split_name / cls_name / crop_filename
                        
                        crop_resized.save(crop_save_path, quality=95)
                        crop_counter += 1

                        metadata_rows.append({
                            "crop_id": crop_counter,
                            "source_image": img_path.name,
                            "split": split_name,
                            "class_id": cls_id,
                            "class_name": cls_name,
                            "crop_filename": crop_filename,
                            "crop_relative_path": str(crop_save_path.relative_to(output_crops_dir)),
                            "bbox_xmin": xmin,
                            "bbox_ymin": ymin,
                            "bbox_xmax": xmax,
                            "bbox_ymax": ymax
                        })

            except Exception as e:
                print(f"[Preprocessing] Warning: Error processing {img_path.name}: {e}", flush=True)

    df_meta = pd.DataFrame(metadata_rows)
    metadata_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_meta.to_csv(metadata_csv_path, index=False)
    print(f"[Preprocessing] Successfully created {len(df_meta)} total damage crops.", flush=True)
    print(f"[Preprocessing] Saved metadata to: {metadata_csv_path}", flush=True)
    return df_meta
