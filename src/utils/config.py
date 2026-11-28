"""
InfraVision AI - Global Configuration & Path Management
Centralizes all hyperparameters, directory paths, and runtime settings.
"""

from pathlib import Path
from typing import Dict, Any, List

class Config:
    # Dataset metadata
    DATASET_DOI = "10.5281/zenodo.17834373"
    ZENODO_RECORD_ID = "17834373"
    NUM_CLASSES = 3
    CLASS_MAPPING = {
        0: "pothole",
        1: "crack",
        2: "manhole"
    }
    CLASS_NAMES = ["crack", "manhole", "pothole"]

    # Image preprocessing
    IMG_SIZE = 224
    CONTEXT_PADDING_RATIO = 0.50
    NORM_MEAN = [0.485, 0.456, 0.406]
    NORM_STD = [0.229, 0.224, 0.225]

    # Data partitioning
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    SEED = 42

    # Training hyperparameters
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    EPOCHS_CUSTOM_CNN = 6
    EPOCHS_TRANSFER = 6
    EPOCHS_VIT = 3

    LR_CUSTOM_CNN = 1e-3
    LR_RESNET50 = 1e-4
    LR_EFFICIENTNET = 1e-4
    LR_VIT = 5e-5

    WEIGHT_DECAY = 1e-4
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 2

    # Plain Road Threshold (when crack, manhole, pothole activations are low/ambiguous)
    PLAIN_ROAD_THRESHOLD = 0.45

    @classmethod
    def get_paths(cls, base_path: Path) -> Dict[str, Path]:
        base = Path(base_path)
        return {
            "root": base,
            "raw_dir": base / "dataset" / "raw",
            "rdd_dir": base / "dataset" / "RDD2022",
            "crops_dir": base / "dataset" / "damage_crops",
            "metadata_csv": base / "dataset" / "metadata.csv",
            "models_dir": base / "models",
            "custom_cnn_dir": base / "models" / "custom_cnn",
            "resnet50_dir": base / "models" / "resnet50",
            "efficientnet_dir": base / "models" / "efficientnet",
            "vit_dir": base / "models" / "vit",
            "results_dir": base / "results",
            "figures_dir": base / "results" / "figures",
            "metrics_dir": base / "results" / "metrics",
            "confusion_matrices_dir": base / "results" / "confusion_matrices",
            "predictions_dir": base / "results" / "predictions",
            "reports_dir": base / "results" / "reports"
        }
