# Aerial Object Classification & Detection — Model Comparison Report

## 1. Dataset & Preprocessing Summary
- **Total Classification Corpus:** 3319 RGB `.jpg` images across 2 classes (`Bird`, `Drone`).
- **Train Split:** 1414 Bird, 1248 Drone (Total: 2662, imbalance ratio `1.133:1`).
- **Validation Split:** 217 Bird, 225 Drone (Total: 442).
- **Test Split (Held-Out):** 121 Bird, 94 Drone (Total: 215).
- **Corrupted Images Found:** 0
- **Preprocessing:** Images resized to `224 × 224` (classification) and normalized to `[0, 1]` (plus ImageNet channel standardization for transfer-learning backbones). Class imbalance mitigated using inverse-frequency class weights in `CrossEntropyLoss` with label smoothing (`0.05`).
- **Augmentation:** `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(±20°)`, `ColorJitter` (brightness/contrast/saturation), and `RandomAffine` translation/scaling.

## 2. Classification Model Benchmark (Held-Out Test Set: 215 Images)

| Model Key   | Model       | Family              |   Best Epoch |   Val Accuracy |   Test Accuracy |   Test Precision |   Test Recall |   Test F1-Score |   ROC-AUC |   Train Time (s) |   Params |   Size (MB) |   Latency (ms/img) |
|:------------|:------------|:--------------------|-------------:|---------------:|----------------:|-----------------:|--------------:|----------------:|----------:|-----------------:|---------:|------------:|-------------------:|
| mobilenetv2 | MobileNetV2 | Transfer Learning   |            9 |         0.991  |          0.9953 |           0.9959 |        0.9947 |          0.9953 |    0.9993 |           270    |  2388098 |        9.35 |              7.015 |
| custom_cnn  | Custom CNN  | Custom Architecture |           24 |         0.8597 |          0.8744 |           0.8778 |        0.8671 |          0.8708 |    0.9392 |           771.74 |  1256098 |        4.82 |              5.335 |

### 🏆 Best Performing Classifier: **MobileNetV2**
- **Test Accuracy:** `99.53%`
- **Test Macro F1-Score:** `99.53%`
- **Test Precision / Recall (Macro):** `99.59%` / `99.47%`
- **ROC-AUC / PR-AUC:** `0.9993` / `0.9992`
- **Inference Latency:** `7.015 ms/image` (`9.35 MB`, `2,388,098` parameters)
- **Saved Deployment Weights:** `models/best_classifier.pt`

## 3. Per-Model Confusion Matrices & Generalization Analysis

### Custom CNN (`Custom Architecture`)
- **Best Epoch:** 24 / 25 | **Training Time:** 771.74s on `cuda`
- **Val Acc → Test Acc:** `85.97%` → `87.44%` (generalization gap: `-1.47%`)
- **Confusion Matrix (Rows=Actual [Bird, Drone], Cols=Pred [Bird, Drone]):** `[[112, 9], [18, 76]]`

### MobileNetV2 (`Transfer Learning`)
- **Best Epoch:** 9 / 9 | **Training Time:** 270.0s on `cuda`
- **Val Acc → Test Acc:** `99.10%` → `99.53%` (generalization gap: `-0.43%`)
- **Confusion Matrix (Rows=Actual [Bird, Drone], Cols=Pred [Bird, Drone]):** `[[121, 0], [1, 93]]`

## 4. Object Detection Benchmark (YOLOv8n)
- **Input Resolution:** `416 × 416` | **Training Time:** `238.86s` | **Weights Size:** `5.93 MB`
- **Validation Split (442 images):** `mAP@50 = 78.42%`, `mAP@50-95 = 47.70%`, `Precision = 83.60%`, `Recall = 71.47%`
- **Test Split (215 images):** `mAP@50 = 78.11%`, `mAP@50-95 = 48.11%`, `Precision = 80.73%`, `Recall = 76.15%`
- **Test Per-Class AP@50:** Bird = `68.09%` | Drone = `88.12%`

## 5. Key Takeaways & Deployment Recommendation
- **Transfer Learning vs Custom CNN:** Pretrained backbones converge significantly faster and achieve stronger generalization on small-to-medium aerial imagery than training a CNN from scratch.
- **Production Deployment:** `MobileNetV2` is wired as the primary default classifier in `app.py` (with Grad-CAM visual attention and multi-model consensus), paired with `YOLOv8n` (`models/yolov8n_aerial_best.pt`) for real-time multi-object localization.
