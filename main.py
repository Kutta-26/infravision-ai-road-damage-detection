"""
InfraVision AI - Master Command Line Interface (CLI)
Unified entry point for VS Code development, training, benchmarking, inference, Grad-CAM explainability, and web deployment.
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

import argparse

def launch_app():
    """Launches the interactive Gradio web application."""
    print("\n[InfraVision AI] Launching interactive Gradio Web Application with Grad-CAM...")
    from app.app import demo
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860, inbrowser=True)

def run_evaluation():
    """Runs the test evaluation and benchmark comparison suite."""
    print("\n[InfraVision AI] Running Test Set Evaluation & Benchmarking...")
    from complete_pipeline import main as run_eval_main
    run_eval_main()

def run_training():
    """Runs the complete training and experimentation pipeline."""
    print("\n[InfraVision AI] Starting Complete Training Pipeline...")
    from run_experiments import run_all
    run_all()

def run_predict(image_path: str, save_gradcam: bool = True):
    """Executes single-image inference, Grad-CAM generation, and risk scoring."""
    p = Path(image_path)
    if not p.exists():
        print(f"[Error] Image path not found: {p}")
        sys.exit(1)

    print(f"\n[InfraVision AI] Running inference on: {p}")
    from PIL import Image
    from app.app import predict_road_damage, MODEL_NAME
    
    img = Image.open(p)
    top_label, top_conf, conf_dict, risk_disp, gradcam_img, rec = predict_road_damage(img)

    print("=" * 60)
    print(f"Active Architecture    : {MODEL_NAME}")
    print(f"Predicted Damage Class : {top_label}")
    print(f"Confidence             : {top_conf}")
    print(f"Risk Assessment Index  : {risk_disp}")
    print("-" * 60)
    print("Class Probabilities:")
    for k, v in conf_dict.items():
        print(f"  - {k:8s}: {v * 100:.2f}%")
    print("-" * 60)
    print("Civil Engineering Maintenance Protocol:")
    try:
        print(rec)
    except UnicodeEncodeError:
        print(rec.encode("ascii", "ignore").decode("ascii"))
    print("=" * 60)

    if save_gradcam and gradcam_img is not None:
        out_dir = PROJECT_ROOT / "results" / "predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        gradcam_out_path = out_dir / f"gradcam_{p.stem}.png"
        gradcam_img.save(gradcam_out_path)
        print(f"[Grad-CAM] Saved explainability overlay to: {gradcam_out_path}\n")

def run_gradcam_panel():
    """Generates the multi-class Grad-CAM explainability comparison figure."""
    print("\n[InfraVision AI] Generating Multi-Class Grad-CAM Explainability Panel...")
    from src.explainability.generate_gradcam_panel import main as run_panel
    from subprocess import run as srun
    srun([str(venv_py), str(PROJECT_ROOT / "src" / "explainability" / "generate_gradcam_panel.py")])

def show_info():
    """Displays project configuration, dataset audit, and hardware compute info."""
    from src.utils.device import print_environment_info
    from src.utils.config import Config
    print_environment_info()
    paths = Config.get_paths(PROJECT_ROOT)
    crops_dir = paths["crops_dir"]
    print("\n--- Dataset Summary ---")
    if crops_dir.exists():
        for s in ["train", "val", "test"]:
            total_s = sum(len(list((crops_dir / s / c).glob("*.jpg"))) for c in ["crack", "manhole", "pothole"] if (crops_dir / s / c).exists())
            print(f" Split {s:5s}: {total_s:4d} damage crops")
    print("\n--- Serialized Checkpoints ---")
    for f in (PROJECT_ROOT / "models").rglob("*.pth"):
        print(f" Checkpoint: {f.name} ({round(f.stat().st_size / (1024*1024), 2)} MB)")

def main():
    parser = argparse.ArgumentParser(
        description="InfraVision AI: Deep Learning-Based Road Damage Detection & Grad-CAM Explainability",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py app                 # Launch Gradio Web UI with Grad-CAM on http://127.0.0.1:7860
  python main.py predict --image img.jpg  # Single-image classification, Grad-CAM & risk index
  python main.py gradcam             # Generate multi-class Grad-CAM comparison figure
  python main.py evaluate            # Evaluate all 4 models and generate benchmark tables
  python main.py train               # Train models from scratch & transfer learning
  python main.py info                # Print compute environment & dataset audit
        """
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # App command
    subparsers.add_parser("app", help="Launch interactive Gradio Web Application with Grad-CAM")

    # Predict command
    pred_parser = subparsers.add_parser("predict", help="Predict on a single image and generate Grad-CAM")
    pred_parser.add_argument("--image", type=str, required=True, help="Path to input road image")

    # GradCAM command
    subparsers.add_parser("gradcam", help="Generate multi-class Grad-CAM explainability comparison figure")

    # Evaluate command
    subparsers.add_parser("evaluate", help="Run test evaluation & benchmark comparison")

    # Train command
    subparsers.add_parser("train", help="Run full model training pipeline")

    # Info command
    subparsers.add_parser("info", help="Display environment, hardware, and dataset info")

    args = parser.parse_args()

    if args.command == "app":
        launch_app()
    elif args.command == "predict":
        run_predict(args.image)
    elif args.command == "gradcam":
        run_gradcam_panel()
    elif args.command == "evaluate":
        run_evaluation()
    elif args.command == "train":
        run_training()
    elif args.command == "info":
        show_info()
    else:
        launch_app()  # Default to launching app if no command provided

if __name__ == "__main__":
    main()
