"""
InfraVision AI - Device and Environment Verification
"""

import sys
import torch

def get_device() -> torch.device:
    """Detects and returns the available compute device (CUDA / CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_environment_info():
    """Prints comprehensive environment and GPU verification details."""
    print("=" * 60)
    print("InfraVision AI - Execution Environment Verification")
    print("=" * 60)
    print(f"Python Version      : {sys.version.split()[0]}")
    print(f"PyTorch Version     : {torch.__version__}")
    print(f"CUDA Available      : {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        total_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"GPU Device Name     : {gpu_name}")
        print(f"CUDA Version        : {cuda_version}")
        print(f"Total GPU Memory    : {total_mem} GB")
        print(f"Allocated Memory    : {round(torch.cuda.memory_allocated(0) / (1024**3), 2)} GB")
        print(f"Cached Memory       : {round(torch.cuda.memory_reserved(0) / (1024**3), 2)} GB")
    else:
        print("Running on CPU mode (No GPU detected).")
    print("=" * 60)

if __name__ == "__main__":
    print_environment_info()
