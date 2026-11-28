"""
InfraVision AI - Programmatic Dataset Acquisition
Handles resolving Zenodo record 17834373 (DOI: 10.5281/zenodo.17834373),
verifying existing files, downloading, and extracting archives.
"""

import os
import json
import zipfile
import urllib.request
from pathlib import Path
from typing import Optional, Dict, Any

ZENODO_RECORD_ID = "17834373"
ZENODO_DOI = "10.5281/zenodo.17834373"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

def fetch_zenodo_metadata() -> Optional[Dict[str, Any]]:
    """Fetches Zenodo record metadata using urllib with custom user-agent."""
    req = urllib.request.Request(
        ZENODO_API_URL,
        headers={"User-Agent": "InfraVision-AI/1.0 (Academic Research; MSc Data Science)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as e:
        print(f"[Zenodo] Notice: Direct API query returned: {e}")
        return None

def acquire_dataset(target_dir: Path, archive_path: Optional[Path] = None) -> Path:
    """
    Acquires and extracts the road damage dataset.
    Checks for existing extracted folders and archives first to avoid redundant downloads.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    extracted_data_dir = target_dir / "RDD2022" / "data"
    if extracted_data_dir.exists() and (extracted_data_dir / "images").exists():
        num_images = len(list((extracted_data_dir / "images").glob("*.jpg")))
        print(f"[Dataset] Verified existing extracted dataset at: {extracted_data_dir}")
        print(f"[Dataset] Found {num_images} images.")
        return extracted_data_dir

    # Check for archive
    possible_archives = [
        archive_path,
        target_dir / "archive (1).zip",
        target_dir / "archive.zip",
        target_dir / "raw" / "archive.zip",
        target_dir / "raw" / "archive (1).zip"
    ]
    
    found_zip = None
    for p in possible_archives:
        if p and Path(p).exists() and Path(p).stat().st_size > 1024 * 1024:
            found_zip = Path(p)
            break
            
    if found_zip:
        print(f"[Dataset] Found existing archive: {found_zip} ({round(found_zip.stat().st_size / (1024*1024), 2)} MB)")
        extract_to = target_dir / "RDD2022"
        extract_to.mkdir(parents=True, exist_ok=True)
        print(f"[Dataset] Extracting to {extract_to}...")
        with zipfile.ZipFile(found_zip, "r") as zip_ref:
            zip_ref.extractall(extract_to)
        print("[Dataset] Extraction complete.")
        return extract_to / "data" if (extract_to / "data").exists() else extract_to

    print(f"[Dataset] Archive not found locally. Authoritative source: Zenodo DOI {ZENODO_DOI}")
    print(f"[Dataset] Please ensure dataset archive is located at {target_dir / 'archive (1).zip'}")
    return extracted_data_dir
