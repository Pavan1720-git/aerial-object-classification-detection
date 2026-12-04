# 🛰️ AeroVision AI — Aerial Object Classification & Detection (Bird vs. Drone)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-38BDF8.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-10B981.svg)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command%20Center-F97316.svg)](https://streamlit.io/)

**AeroVision AI** is an end-to-end computer vision and deep learning system built for **aerial surveillance, wildlife protection, airport bird-strike prevention, and restricted airspace defense**. It combines **Custom CNN** and **Transfer Learning** (`MobileNetV2`, `EfficientNet-B0`, `ResNet50`) binary image classifiers with **YOLOv8** real-time multi-object localization inside a sleek, interactive **Streamlit Command Center** featuring **Grad-CAM** visual explainability and batch scanning.

---

## 📌 Real-World Business Use Cases
1. **Wildlife Protection:** Detect avian activity near wind turbines and ecological sanctuaries to prevent wildlife collisions.
2. **Security & Defense Surveillance:** Identify unauthorized Unmanned Aerial Systems (drones) entering restricted airspace for timely perimeter alerts.
3. **Airport Bird-Strike Prevention:** Continuously monitor runway corridors for bird flocks to mitigate aviation hazards.
4. **Environmental Research:** Track bird populations in aerial surveys without misclassifying drones as wildlife.

---

## 📂 Repository Structure

```text
aerial-object-classification-detection/
├── app.py                              # Interactive Streamlit Surveillance Command Center
├── run_pipeline.py                     # End-to-end orchestrator (EDA -> Train -> Eval -> YOLO -> Report)
├── generate_notebooks.py               # Reproducible Jupyter notebook generator
├── sanity_check.py                     # Module compilation & forward-pass verification
├── requirements.txt
├── MODEL_COMPARISON_REPORT.md          # Generated quantitative benchmark report
├── src/
│   ├── config.py                       # Paths, hyperparameters, normalization & model registry
│   ├── data_pipeline.py                # Dataset verification, EDA plots, transforms & DataLoaders
│   ├── models.py                       # AerialCustomCNN + Transfer Learning builders + Grad-CAM
│   ├── train_classifiers.py            # Two-phase training, EarlyStopping, ModelCheckpoint, CosineLR
│   ├── evaluate.py                     # Confusion matrices, ROC/PR curves & training trajectory plots
│   ├── train_yolo.py                   # YOLOv8 data_local.yaml builder, training & val/test evaluation
│   ├── inference.py                    # Unified classification, Grad-CAM & YOLOv8 inference engine
│   └── generate_report.py              # Automated report generator from JSON/CSV results
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Classification_Models_Custom_and_TL.ipynb
│   ├── 03_Model_Evaluation_and_Comparison.ipynb
│   └── 04_YOLOv8_Object_Detection.ipynb
├── models/                             # Saved checkpoints (custom_cnn, mobilenetv2, resnet50, efficientnet_b0, yolov8n)
└── results/                            # EDA JSON, training metrics JSON, comparison CSV & plots
```

---

## 📊 Datasets

- **Classification Dataset (3,319 RGB `.jpg` images, `416×416` resized to `224×224`):**
  - **Train:** `1,414` Bird / `1,248` Drone (`2,662` total)
  - **Validation:** `217` Bird / `225` Drone (`442` total)
  - **Test:** `121` Bird / `94` Drone (`215` total)
- **Object Detection Dataset (YOLOv8 Format):**
  - `3,319` images with corresponding `.txt` bounding-box labels (`<class_id> <x_center> <y_center> <width> <height>`), split identically (`2,662` Train / `442` Validation / `215` Test).
  - Classes: `0: Bird`, `1: drone`.

---

## 🧠 Modeling & Training Strategy

1. **Preprocessing & Augmentation (`src/data_pipeline.py`):**
   - Pixel normalization to `[0, 1]` via `ToTensor()` (plus ImageNet channel normalization for pretrained backbones).
   - Training augmentations: `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(±20°)`, `ColorJitter`, and `RandomAffine`.
   - Inverse-frequency class weighting + `label_smoothing=0.05` in `CrossEntropyLoss` to counter the `1.133:1` training class ratio.
2. **Architectures (`src/models.py`):**
   - **Custom CNN (`AerialCustomCNN`):** 4-stage double-conv blocks (`32→64→128→256`) with `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Dropout2d`, `AdaptiveAvgPool2d`, and a regularized MLP head.
   - **Transfer Learning:** `MobileNetV2`, `EfficientNet-B0`, and `ResNet50` trained in two phases (frozen backbone head warmup followed by differential-LR full fine-tuning) with `EarlyStopping`, `ModelCheckpoint`, and `CosineAnnealingLR`.
3. **Object Detection (`src/train_yolo.py`):**
   - `YOLOv8n` trained at `416×416` resolution and benchmarked on both Validation (`442`) and Test (`215`) splits (`mAP@50`, `mAP@50-95`, Precision, Recall, per-class `AP@50`).

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline (EDA → Classification → Evaluation → YOLOv8 → Report)
```bash
python run_pipeline.py
```

### 3. Launch the Streamlit Command Center
```bash
streamlit run app.py
```

---

## 🎤 Capstone Evaluation Highlights
- **Why Transfer Learning + Custom CNN?** Benchmarking a from-scratch CNN against `MobileNetV2`, `EfficientNet-B0`, and `ResNet50` quantifies the exact accuracy, convergence speed, and latency trade-off before deployment.
- **Why Grad-CAM + YOLOv8?** Grad-CAM verifies the classifier focuses on wings/rotors rather than sky artifacts, while YOLOv8 localizes multiple targets in cluttered scenes with bounding boxes.
- **For Full Quantitative Results:** See [MODEL_COMPARISON_REPORT.md](MODEL_COMPARISON_REPORT.md) after running the training pipeline.
