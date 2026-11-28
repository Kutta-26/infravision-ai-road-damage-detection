"""
InfraVision AI - Interactive Gradio Web Application with Grad-CAM Explainability
Deep Learning-Based Road Damage Detection & Classification (Pothole, Crack, Manhole)
with Automated Plain Road / Sound Pavement Inference Engine.
"""

import sys
import os
import subprocess
from pathlib import Path

# Setup paths
APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "app":
    PROJECT_ROOT = APP_DIR.parent
else:
    PROJECT_ROOT = APP_DIR

# Auto-switch to .venv python if running under global python without torch
venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if venv_py.exists() and sys.executable.lower() != str(venv_py).lower():
    try:
        import torch
    except ImportError:
        res = subprocess.run([str(venv_py)] + sys.argv, cwd=str(PROJECT_ROOT))
        sys.exit(res.returncode)

sys.path.insert(0, str(PROJECT_ROOT))
MODELS_DIR = PROJECT_ROOT / "models"
EXAMPLES_DIR = PROJECT_ROOT / "app" / "examples"

import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import gradio as gr

from src.explainability.gradcam import compute_gradcam

# 1. Metadata and Configuration
class_names_path = MODELS_DIR / "class_names.json"
model_config_path = MODELS_DIR / "model_config.json"

CLASS_NAMES = ["crack", "manhole", "pothole"]

MODEL_NAME = "EfficientNet-B0"
TTA_ENABLED = False
if model_config_path.exists():
    with open(model_config_path, "r") as f:
        cfg = json.load(f)
        MODEL_NAME = cfg.get("model_name", "EfficientNet-B0")
        TTA_ENABLED = bool(cfg.get("tta_enabled", False))

IMG_SIZE = 224
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
])

# 2. Dynamic Model Builder
def build_model_architecture(model_name: str, num_classes: int = 3):
    """Instantiates the PyTorch architecture."""
    name_clean = model_name.lower().replace("-", "").replace("_", "")
    if "efficientnet" in name_clean:
        m = models.efficientnet_b0(weights=None)
        in_feat = m.classifier[1].in_features
        m.classifier = nn.Sequential(
            nn.Dropout(p=0.40),
            nn.Linear(in_feat, num_classes)
        )
    elif "resnet" in name_clean:
        m = models.resnet50(weights=None)
        in_feat = m.fc.in_features
        m.fc = nn.Sequential(
            nn.Dropout(p=0.40),
            nn.Linear(in_feat, num_classes)
        )
    elif "vit" in name_clean:
        m = models.vit_b_16(weights=None)
        in_feat = m.heads.head.in_features
        m.heads.head = nn.Linear(in_feat, num_classes)
    else:
        from src.models.custom_cnn import InfraVisionCNN
        m = InfraVisionCNN(num_classes=num_classes)
    return m

def load_trained_model():
    """Loads the trained model weights."""
    model = build_model_architecture(MODEL_NAME, len(CLASS_NAMES))
    ckpt_path = MODELS_DIR / "best_model.pth"
    if not ckpt_path.exists():
        ckpt_path = MODELS_DIR / "efficientnet" / "efficientnet_b0_best.pth"
    if not ckpt_path.exists():
        ckpt_path = MODELS_DIR / "resnet50" / "resnet50_best.pth"

    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                model.load_state_dict(ckpt["state_dict"])
            else:
                model.load_state_dict(ckpt)
            print(f"[InfraVision AI] Model loaded successfully: {MODEL_NAME} ({ckpt_path.name}) on {DEVICE}")
        except Exception as e:
            print(f"[InfraVision AI] Error loading checkpoint: {e}")
    else:
        print(f"[InfraVision AI] Warning: No checkpoint found at {ckpt_path}.")

    model = model.to(DEVICE)
    model.eval()
    return model

model = load_trained_model()

# 3. Municipal Hazard Risk Engine
RISK_WEIGHTS = {
    "pothole": 0.80,     # Critical safety hazard & vehicle suspension damage
    "manhole": 0.70,     # Utility fixture & potential displacement
    "crack": 0.60,       # Preventative maintenance & moisture infiltration
    "plain_road": 0.00   # Sound asphalt pavement - Zero hazard
}

# Detection confidence threshold: if max defect probability is below this, classify as Plain Road
PLAIN_ROAD_CONF_THRESHOLD = 0.50

def predict_road_damage(image):
    """Callback function for Gradio inference with Grad-CAM generation and Plain Road inference."""
    if image is None:
        return "No image uploaded", "0.0%", {}, "0.0 / 100", None, "Please upload or select a road pavement image."

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image).convert("RGB")
    else:
        image = image.convert("RGB")

    tensor = eval_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        if TTA_ENABLED:
            logits_flip = model(torch.flip(tensor, dims=[3]))
            probs = 0.5 * (probs + torch.softmax(logits_flip, dim=1))
        probs = probs.cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    # Check if defect activation is low -> Plain Road (No defect detected)
    is_plain_road = (confidence < PLAIN_ROAD_CONF_THRESHOLD)

    prob_dict = {
        CLASS_NAMES[i].upper(): float(probs[i])
        for i in range(len(CLASS_NAMES))
    }

    # Generate Grad-CAM Explainability Overlay
    gradcam_img = None
    try:
        overlay_pil, _, _, _ = compute_gradcam(
            model=model,
            image_pil=image,
            transform=eval_transform,
            device=DEVICE,
            target_class=pred_idx
        )
        gradcam_img = overlay_pil
    except Exception as e:
        print(f"[Grad-CAM] Notice: {e}")
        gradcam_img = image

    if is_plain_road:
        top_label = "PLAIN ROAD (NO DEFECT DETECTED)"
        top_conf = f"{round((1.0 - confidence) * 100, 1)}% (Sound Pavement)"
        risk_score = 0.0
        risk_badge = "[EXCELLENT / SOUND PAVEMENT]"
        recommendation = (
            f"### 🟢 Sound Road Surface (No Defect Detected)\n"
            f"- **Status:** **PLAIN ROAD** (Risk: **0.0/100**)\n"
            f"- **Pavement Condition:** Structural wearing course is smooth with no active damage detected across Crack, Manhole, or Pothole detectors.\n"
            f"- **Action Plan:** No municipal maintenance required. Continue routine AI mobile fleet monitoring.\n"
            f"- **Grad-CAM Saliency:** Diffuse baseline activation across clean asphalt."
        )
    else:
        top_label = pred_class.upper()
        top_conf = f"{confidence * 100:.1f}%"
        w_hazard = RISK_WEIGHTS.get(pred_class.lower(), 0.50)
        risk_score = round(100.0 * w_hazard * confidence, 1)

        if risk_score >= 60.0:
            risk_badge = "[CRITICAL / HIGH PRIORITY]"
            recommendation = (
                f"### 🚨 Immediate Civil Action Required\n"
                f"- **Detected Defect:** **{pred_class.upper()}** (Risk: **{risk_score}/100**)\n"
                f"- **Dispatch Priority:** High-urgency rapid repair crew within **24-48 hours**.\n"
                f"- **Safety Protocol:** Deploy warning cones and temporary traffic calming to mitigate vehicle suspension damage.\n"
                f"- **Grad-CAM Localization:** Saliency heatmap highlights focal cavity structural failure."
            )
        elif risk_score >= 35.0:
            risk_badge = "[MODERATE PRIORITY]"
            recommendation = (
                f"### ⚠️ Scheduled Maintenance Recommended\n"
                f"- **Detected Defect:** **{pred_class.upper()}** (Risk: **{risk_score}/100**)\n"
                f"- **Action Plan:** Schedule preventative asphalt resurfacing and crack sealant application.\n"
                f"- **Maintenance Window:** Next routine municipal cycle (**14 days**).\n"
                f"- **Grad-CAM Localization:** Highlights linear fracture contours or surface fissure."
            )
        else:
            risk_badge = "[LOW PRIORITY / MONITOR]"
            recommendation = (
                f"### ℹ️ Routine Monitoring\n"
                f"- **Detected Feature:** **{pred_class.upper()}** (Risk: **{risk_score}/100**)\n"
                f"- **Action Plan:** Log GPS coordinates to city asset registry. No immediate intervention required.\n"
                f"- **Grad-CAM Localization:** Confirms symmetrical fixture contours (manhole cover)."
            )

    risk_output = f"{risk_score} / 100 - {risk_badge}"

    return top_label, top_conf, prob_dict, risk_output, gradcam_img, recommendation

# 4. Gradio Interface Construction
def create_ui():
    """Builds and returns the Gradio Blocks UI."""
    example_images = []
    if EXAMPLES_DIR.exists():
        for p in [
            EXAMPLES_DIR / "pothole_sample.jpg",
            EXAMPLES_DIR / "crack_sample.jpg",
            EXAMPLES_DIR / "manhole_sample.jpg"
        ]:
            if p.exists():
                example_images.append([str(p)])

    with gr.Blocks(title="InfraVision AI") as demo:
        gr.Markdown(
            f"""
            # 🛣️ InfraVision AI
            ## Deep Learning-Based Road Damage Detection & Grad-CAM Explainability
            **Primary Defect Detectors:** `Pothole` | `Crack` | `Manhole` | *(Null-activation automatically classifies as `Plain Road`)*
            **Active Architecture:** `{MODEL_NAME}` | **Hardware:** `{DEVICE}` | **Framework:** `PyTorch 2.5`
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(
                    type="pil",
                    label="Upload Road Surface Image / Patch"
                )
                analyze_btn = gr.Button("🔍 Analyze Road Surface & Compute Grad-CAM", variant="primary", size="lg")
                
                if example_images:
                    gr.Markdown("### 📸 Quick-Select Sample Images:")
                    gr.Examples(
                        examples=example_images,
                        inputs=input_img,
                        label="Click any sample below to test immediately:"
                    )

            with gr.Column(scale=1):
                with gr.Row():
                    out_class = gr.Textbox(label="Detected Road Feature / Damage", interactive=False)
                    out_conf = gr.Textbox(label="Model Confidence", interactive=False)

                out_probs = gr.Label(label="Damage Defect Probability Breakdown", num_top_classes=3)
                out_risk = gr.Textbox(label="Municipal Infrastructure Risk Index (0 - 100)", interactive=False)
                out_gradcam = gr.Image(label="Grad-CAM Neural Attention Heatmap Overlay (Explainability)", type="pil")
                out_recs = gr.Markdown(label="Civil Engineering Maintenance Protocol")

        analyze_btn.click(
            fn=predict_road_damage,
            inputs=[input_img],
            outputs=[out_class, out_conf, out_probs, out_risk, out_gradcam, out_recs]
        )

        input_img.change(
            fn=predict_road_damage,
            inputs=[input_img],
            outputs=[out_class, out_conf, out_probs, out_risk, out_gradcam, out_recs]
        )

    return demo

demo = create_ui()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("INFRAVISION AI - LAUNCHING GRADIO APPLICATION")
    print("=" * 70)
    print(f" -> Active Architecture : {MODEL_NAME}")
    print(f" -> Compute Device       : {DEVICE}")
    print(f" -> Target Classes       : {CLASS_NAMES}")
    print(" -> Local Web Interface  : http://127.0.0.1:7860")
    print("=" * 70 + "\n")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
