"""
InfraVision AI - Curate Test Sample Images
Picks clear, representative road damage test samples across all 3 classes
and packages them into a dedicated 'test_samples/' directory.
"""
import shutil
from pathlib import Path

PROJECT_ROOT = Path(r"d:\NNDL PROJECT")
test_crops_dir = PROJECT_ROOT / "dataset" / "damage_crops" / "test"
raw_images_dir = PROJECT_ROOT / "dataset" / "RDD2022" / "data" / "images"

target_dir = PROJECT_ROOT / "test_samples"
target_dir.mkdir(parents=True, exist_ok=True)

# Create class subdirectories
for c in ["pothole", "crack", "manhole", "full_street_scenes"]:
    (target_dir / c).mkdir(parents=True, exist_ok=True)

curated_samples = []

# 1. Potholes
pothole_crops = sorted(list((test_crops_dir / "pothole").glob("*.jpg")))
for i, p in enumerate(pothole_crops[:5]):
    dest = target_dir / "pothole" / f"sample_pothole_{i+1:02d}.jpg"
    shutil.copy2(p, dest)
    curated_samples.append(("Pothole", dest))

# 2. Cracks
crack_crops = sorted(list((test_crops_dir / "crack").glob("*.jpg")))
for i, p in enumerate(crack_crops[:5]):
    dest = target_dir / "crack" / f"sample_crack_{i+1:02d}.jpg"
    shutil.copy2(p, dest)
    curated_samples.append(("Crack", dest))

# 3. Manholes
manhole_crops = sorted(list((test_crops_dir / "manhole").glob("*.jpg")))
for i, p in enumerate(manhole_crops[:5]):
    dest = target_dir / "manhole" / f"sample_manhole_{i+1:02d}.jpg"
    shutil.copy2(p, dest)
    curated_samples.append(("Manhole", dest))

# 4. Full uncropped street views
raw_imgs = sorted(list(raw_images_dir.glob("*.jpg")))
for i, p in enumerate(raw_imgs[:3]):
    dest = target_dir / "full_street_scenes" / f"sample_street_view_{i+1:02d}.jpg"
    shutil.copy2(p, dest)
    curated_samples.append(("Full Street Scene", dest))

print(f"Successfully curated {len(curated_samples)} sample test images into {target_dir}:")
for cls_type, path in curated_samples:
    print(f" - [{cls_type:18s}] {path.relative_to(PROJECT_ROOT)}")
