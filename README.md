# InfraVision AI
## Deep Learning-Based Road Damage Detection and Classification

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Hardware](https://img.shields.io/badge/Target%20GPU-Tesla%20T4-green.svg)]()
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.17834373-blue)](https://doi.org/10.5281/zenodo.17834373)
[![Gradio](https://img.shields.io/badge/Deployment-Gradio%20App-orange.svg)](https://gradio.app/)

---

## 1. Project Overview

**InfraVision AI** is an academic Deep Learning research framework designed to automate the visual inspection, damage localization, and classification of transportation infrastructure pavement defects. Maintaining road quality is vital for public safety, vehicular health, and sustainable municipal infrastructure budgeting.

InfraVision AI processes real-world road pavement imagery collected via moving vehicle-mounted cameras and stationary smartphones across urban and rural road networks in **Rome and Sacrofano, Italy**. The system implements an end-to-end Deep Learning pipeline:
1. Converting object-level YOLO road damage annotations into standardized **contextual damage crops** (with 50% contextual margin).
2. Enforcing a strict **image-level disjoint partitioning scheme** to guarantee zero data leakage between training, validation, and test sets.
3. Training and evaluating four diverse neural architectures: a baseline **Custom 4-stage CNN** trained from scratch, **ResNet-50**, **EfficientNet-B0**, and a **Vision Transformer (ViT-B/16)**.
4. Performing **hierarchical feature-map analysis** using PyTorch forward hooks to analyze what spatial features early vs. deep convolutional layers learn.
5. Packaging the optimal model into an interactive **Gradio** web application providing automated damage classification, confidence calibration, and an **AI Municipal Risk-Priority Score**.

---

## 2. Problem Statement

Civil road inspection networks face three structural challenges:
- **Manual Survey Bottlenecks:** Human surveys across thousands of roadway kilometers are labor-intensive, hazardous to surveyors in traffic, slow, and infrequent.
- **Subjectivity & Inter-Rater Inconsistency:** Pavement distress ratings often depend on subjective human estimation rather than standardized quantitative metrics.
- **Benign Infrastructure Confusion:** Standard automated computer vision models frequently misclassify legitimate municipal hardware (such as maintenance holes / manholes) as hazardous structural potholes, generating costly false-positive repair dispatches.

**Deep Learning Rationale:**
By formulating multi-class classification over **Potholes**, **Cracks**, and **Manholes**, InfraVision AI explicitly models both hazardous pavement degradation and benign utility hardware, reducing false alarms and supporting targeted municipal prioritization.

---

## 3. Core Academic Objectives

1. **Analyze a real-world road damage image dataset:** Conduct comprehensive Exploratory Data Analysis (EDA) on real-world asphalt captures.
2. **Preprocess YOLO-based road damage annotations:** Validate, normalize, and transform YOLO bounding boxes to pixel coordinate domains.
3. **Prepare training, validation, and testing datasets:** Implement image-level disjoint partitioning (70% Train / 15% Val / 15% Test) with 50% contextual padding to eliminate data leakage.
4. **Develop a CNN-based classification model:** Build a 4-stage Convolutional Neural Network from scratch with Batch Normalization, ReLU, Max Pooling, and Adaptive Average Pooling.
5. **Analyze CNN feature maps:** Extract and visualize activation maps across early and deep convolutional layers via PyTorch forward hooks.
6. **Apply transfer learning using pretrained architectures:** Fine-tune ImageNet-pretrained ResNet-50 and EfficientNet-B0 backbones.
7. **Compare model performance using multiple evaluation metrics:** Evaluate all models on held-out test data using Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, and Inference Latency.
8. **Select the best-performing model:** Scientifically justify optimal model selection using unweighted Macro F1 and minority-class recall.
9. **Develop an interactive Gradio application:** Deploy the serialized optimal model into a zero-retraining web application.
10. **Demonstrate automated road damage classification:** Verify end-to-end classification on unseen real-world road damage images.

---

## 4. Dataset Description & Authoritative Source

The dataset used in this project is the **Real-World Road Damage Dataset with Potholes, Cracks, and Maintenance Holes**:

- **Authoritative DOI:** [10.5281/zenodo.17834373](https://doi.org/10.5281/zenodo.17834373) (Zenodo Record: `17834373`)
- **Geographical Context:** Rome and Sacrofano, Italy (mixed urban asphalt and rural roads)
- **Capture Instrumentation:**
  - *GoPro HERO7* mounted on a moving vehicle (dynamic perspective, illumination variation, road vibration)
  - *Samsung Galaxy A14* smartphone (high-detail stationary pavement captures)
- **Native Image Resolution:** $640 \times 360$ pixels (RGB)
- **Image Inventory:** 2,009 raw images and 2,009 YOLO annotation files
- **Annotation Count:** 4,737 total bounding box instances

### Target Classes:
| Class ID | Class Name | Description | Annotation Count |
| :---: | :---: | :--- | :---: |
| **0** | **Pothole** | Structural cavity in asphalt wearing course requiring urgent patching | 1,261 |
| **1** | **Crack** | Longitudinal, transverse, or fatigue/alligator surface fissure | 2,519 |
| **2** | **Manhole** | Pre-fabricated cast-iron/concrete municipal utility access cover | 957 |

---

## 5. Project Directory Structure

```
InfraVision-AI/
│
├── dataset/
│   ├── raw/                           # Raw downloaded archives
│   ├── RDD2022/                       # Extracted images & YOLO labels
│   ├── damage_crops/                  # Extracted 224x224 contextual crops
│   │   ├── train/ (pothole, crack, manhole)
│   │   ├── val/   (pothole, crack, manhole)
│   │   └── test/  (pothole, crack, manhole)
│   └── metadata.csv                   # Full crop lineage & bbox metadata catalog
│
├── models/
│   ├── custom_cnn/                    # Custom CNN checkpoints
│   ├── resnet50/                      # ResNet50 checkpoints
│   ├── efficientnet/                  # EfficientNet checkpoints
│   ├── vit/                           # Vision Transformer checkpoints
│   ├── best_model.pth                 # Serialized optimal deployment weights
│   ├── class_names.json               # Ordered class index mapping
│   ├── model_config.json              # Model configuration metadata
│   └── normalization_info.json        # Preprocessing normalization parameters
│
├── results/
│   ├── figures/                       # EDA, training curves, feature maps
│   ├── metrics/                       # JSON/CSV evaluation metrics & benchmarks
│   ├── confusion_matrices/            # Confusion matrix plots per model
│   ├── predictions/                   # Unseen test sample prediction logs
│   └── reports/                       # Summary experiment reports
│
├── notebooks/
│   └── InfraVision_AI.ipynb           # Master 31-section presentation-ready Colab notebook
│
├── src/
│   ├── data/                          # Dataset acquisition, EDA, and preprocessing
│   ├── models/                        # Custom CNN and transfer learning definitions
│   ├── training/                      # Modular training loop with ReduceLROnPlateau
│   ├── evaluation/                    # Multi-metric evaluation and plotting
│   ├── explainability/                # CNN feature map extraction & Grad-CAM
│   ├── inference/                     # Predict pipeline and municipal risk engine
│   └── utils/                         # Device verification and configuration
│
├── app/
│   └── app.py                         # Standalone interactive Gradio web application
│
└── README.md                          # Comprehensive academic documentation
```

---

## 6. Methodological Framework

### 6.1 Data Leakage Prevention (Image-Level Partitioning)
In road damage datasets, a single road image frequently contains multiple damage objects. **Splitting crops randomly across train/test partitions creates severe data leakage** because crops from the same image share identical camera perspective, lighting, and asphalt background.

To prevent leakage, InfraVision AI enforces strict **image-level disjoint partitioning**:
1. The 2,009 raw images are partitioned into **70% Training (1,406 images)**, **15% Validation (301 images)**, and **15% Test (302 images)**.
2. All crops originating from image $I_k$ are assigned strictly to the split containing $I_k$.
3. Data leakage absence is verified via set intersection:
$$\text{Train}_{\text{images}} \cap \text{Val}_{\text{images}} = \emptyset, \quad \text{Train}_{\text{images}} \cap \text{Test}_{\text{images}} = \emptyset, \quad \text{Val}_{\text{images}} \cap \text{Test}_{\text{images}} = \emptyset$$

### 6.2 Contextual Crop Extraction
Given that average damage bounding boxes occupy only $\approx 2.0\%$ of native image area (avg width: 80.31 px, avg height: 37.91 px), bounding boxes are extracted with **50% contextual padding**:
$$x_{\min}' = \max(0, x_{\min} - 0.50 \cdot w_{\text{box}}), \quad x_{\max}' = \min(W, x_{\max} + 0.50 \cdot w_{\text{box}})$$
$$y_{\min}' = \max(0, y_{\min} - 0.50 \cdot h_{\text{box}}), \quad y_{\max}' = \min(H, y_{\max} + 0.50 \cdot h_{\text{box}})$$
Crops are resized to $224 \times 224$ pixels.

### 6.3 Class Imbalance Handling
To prevent majority-class bias during backpropagation, inverse-frequency class weights are incorporated into the Cross-Entropy loss:
$$w_j = \frac{N_{\text{total}}}{C \times N_j}$$

---

## 7. Model Architectures & Deep Learning Progression

| Model | Architecture Type | Key Characteristics | Trainable Parameters |
| :--- | :--- | :--- | :---: |
| **Custom CNN** | 4-Stage ConvNet (Scratch) | Conv-BN-ReLU-MaxPool stages (32 $\to$ 64 $\to$ 128 $\to$ 256), AdaptiveAvgPool2d, Dropout (0.40), Linear | $\approx 413\text{K}$ |
| **ResNet-50** | Residual Network (Pretrained) | Deep residual bottleneck blocks, skip connections, custom 3-class classification head | $\approx 23.5\text{M}$ |
| **EfficientNet-B0** | MBConv (Pretrained) | Depthwise separable convolutions, compound scaling, inverted residual blocks | $\approx 4.0\text{M}$ |
| **ViT-B/16** | Vision Transformer (Pretrained) | $16 \times 16$ patch projection, multi-head self-attention encoders, adapted MLP head | $\approx 85.8\text{M}$ |

---

## 8. Explainability & Feature Map Analysis

Using PyTorch forward hooks, intermediate activations are captured during inference:
- **Stage 1 (Early Layers, 32 channels):** Captures high-frequency spatial primitives, asphalt grain roughness, and edge discontinuities.
- **Stage 2 (Intermediate Layers, 64 channels):** Filters highlight linear crack contours and fissure boundaries.
- **Stage 3 & 4 (Deep Layers, 128 & 256 channels):** Synthesizes high-level structural semantics (cohesive pothole cavity depressions vs. circular cast-iron manhole geometries).

---

## 9. Evaluation Protocol & Scientific Model Selection

### Evaluation Metrics:
- **Macro F1-Score (Primary Metric):** Equal weighting across minority and majority classes, preventing misleading accuracy inflation.
- **Test Accuracy (Secondary Metric):** Overall correct prediction proportion.
- **Macro Precision & Recall:** Quantifies false discovery and omission rates per class.
- **Inference Latency:** Milliseconds per image on Tesla T4 GPU / CPU.

---

## 10. AI Municipal Risk-Priority Engine

To support municipal public works departments in prioritizing road repairs, InfraVision AI maps classification outputs to a transparent **AI Municipal Risk Score** ($0$ to $100$):
$$\text{Risk Score} = 100 \times w_{\text{hazard}} \times \text{Confidence}$$

- **Pothole ($w=0.80$):** High hazard — immediate tire/rim damage and vehicular trajectory loss risk.
- **Manhole ($w=0.70$):** Infrastructure element — monitoring pavement subsidence and leveling.
- **Crack ($w=0.60$):** Proactive maintenance — crack sealing prevents water infiltration and base deterioration.

---

---

## 11. VS Code Development & Execution Guide

The workspace is configured for native **VS Code** development on Windows, macOS, and Linux:

### A. Environment Setup in VS Code
1. Open the project root folder in VS Code (`File > Open Folder... > d:\NNDL PROJECT`).
2. Open any `.py` file or press `Ctrl + Shift + P` $\to$ **Python: Select Interpreter**.
3. Choose the project virtual environment:
   ```
   .\.venv\Scripts\python.exe (Python 3.11)
   ```

### B. Master CLI Commands (VS Code Terminal)
Run any project workflow directly from the integrated terminal (`Ctrl + ~`):

```bash
# 1. Launch the Interactive Gradio Web Application (http://127.0.0.1:7860)
python main.py app

# 2. Run Test Set Evaluation & Generate Benchmark Comparisons
python main.py evaluate

# 3. Predict Single Image & Calculate Municipal Hazard Index
python main.py predict --image "dataset/damage_crops/test/crack/sample.jpg"

# 4. Run Full End-to-End Training Pipeline (Custom CNN, ResNet50, EfficientNet, ViT)
python main.py train

# 5. Display Environment, CUDA GPU, and Dataset Audit
python main.py info
```

### C. One-Click Launchers (Windows)
- **`run_app.bat`**: Double-click to launch the Gradio Web Application.
- **`run_evaluation.bat`**: Double-click to evaluate all models on the test set.
- **`run_training.bat`**: Double-click to execute the full multi-model training pipeline.

### D. VS Code Run & Debug (F5)
Press `F5` or navigate to **Run and Debug** (`Ctrl + Shift + D`) and select:
- **`InfraVision: Launch Gradio Web App`**
- **`InfraVision: Run Complete Training Pipeline`**
- **`InfraVision: Run Evaluation & Benchmarking`**

### E. Interactive Jupyter Notebook in VS Code
1. Open [`notebooks/InfraVision_AI.ipynb`](notebooks/InfraVision_AI.ipynb) directly in VS Code.
2. In the top-right corner, click **Select Kernel** $\to$ **Python Environments...** $\to$ select `.venv (Python 3.11)`.
3. Execute and inspect each of the 31 academic sections interactively with inline visualizations, mathematical formulas, and live metrics.

---

## 12. Interactive Gradio Deployment

The project includes an interactive Gradio web application (`app/app.py`) featuring:
- Drag-and-drop road surface image upload.
- Automated damage classification with top-3 probability breakdown.
- AI Municipal Risk-Priority score calculation ($0-100$).
- Automated civil engineering maintenance recommendations.

### Running the Gradio App:
```bash
python app/app.py
```
Open `http://127.0.0.1:7860` in any web browser.


---

## 13. Limitations & Future Scope

### Limitations:
- Current labels represent **damage type** rather than quantitative physical depth or volumetric severity.
- Dataset is limited to stationary and vehicle-mounted photographs rather than multi-spectral or LiDAR point clouds.

### Future Scope:
- **Real-Time Video Integration:** Edge deployment (NVIDIA Jetson) for 60 FPS vehicle dashcam streaming.
- **Full-Frame Object Detection:** Integrating YOLOv8/v10 for simultaneous localization and classification.
- **GPS GIS Heatmapping:** Associating damage predictions with NMEA GPS coordinate logs for city-wide road degradation mapping.
- **Volumetric Severity Estimation:** Fusing stereo vision or LiDAR depth sensors for physical asphalt volume loss estimation.

---

## 14. Academic Citation

If you use this dataset or project in your research, please cite:

```bibtex
@dataset{infravision_ai_2026,
  author       = {MSc Data Science Research Group},
  title        = {Real-world road damage dataset with potholes, cracks, and maintenance holes},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.17834373},
  url          = {https://doi.org/10.5281/zenodo.17834373}
}
```
