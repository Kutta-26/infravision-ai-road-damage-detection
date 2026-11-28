"""
InfraVision AI - Direct Web App Launcher
Run: python launch_app.py
"""
import sys
import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Auto-switch to .venv python if running under global python without torch
venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if venv_py.exists() and sys.executable.lower() != str(venv_py).lower():
    try:
        import torch
    except ImportError:
        res = subprocess.run([str(venv_py)] + sys.argv, cwd=str(PROJECT_ROOT))
        sys.exit(res.returncode)

sys.path.insert(0, str(PROJECT_ROOT))

from app.app import demo, MODEL_NAME, DEVICE

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(f"INFRAVISION AI - LAUNCHING GRADIO WEB APPLICATION")
    print("=" * 70)
    print(f" -> Active Model   : {MODEL_NAME}")
    print(f" -> Compute Device : {DEVICE}")
    print(f" -> Local URL      : http://127.0.0.1:7860")
    print("=" * 70 + "\n")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
