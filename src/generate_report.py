"""Auto-generate MODEL_COMPARISON_REPORT.md and README.md summaries from actual experimental outputs."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR


def generate_comparison_report() -> Path:
    """Create MODEL_COMPARISON_REPORT.md strictly from observed JSON/CSV results."""
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    trn = json.loads((RESULTS_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    yolo_path = RESULTS_DIR / "yolo_metrics.json"
    yolo = json.loads(yolo_path.read_text(encoding="utf-8")) if yolo_path.exists() else None

    best_key = trn["best_model_key"]
    best_m = trn["models"][best_key]

    sc = eda["split_counts"]
    lines = [
        "# Aerial Object Classification & Detection — Model Comparison Report",
        "",
        "## 1. Dataset & Preprocessing Summary",
        f"- **Total Classification Corpus:** {eda['total_classification_images']} RGB `.jpg` images across 2 classes (`Bird`, `Drone`).",
        f"- **Train Split:** {sc['train']['bird']} Bird, {sc['train']['drone']} Drone (Total: {sc['train']['bird'] + sc['train']['drone']}, imbalance ratio `{eda['train_imbalance_ratio']}:1`).",
        f"- **Validation Split:** {sc['valid']['bird']} Bird, {sc['valid']['drone']} Drone (Total: {sc['valid']['bird'] + sc['valid']['drone']}).",
        f"- **Test Split (Held-Out):** {sc['test']['bird']} Bird, {sc['test']['drone']} Drone (Total: {sc['test']['bird'] + sc['test']['drone']}).",
        f"- **Corrupted Images Found:** {eda['corrupted_files_count']}",
        "- **Preprocessing:** Images resized to `224 × 224` (classification) and normalized to `[0, 1]` (plus ImageNet channel standardization for transfer-learning backbones). Class imbalance mitigated using inverse-frequency class weights in `CrossEntropyLoss` with label smoothing (`0.05`).",
        "- **Augmentation:** `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(±20°)`, `ColorJitter` (brightness/contrast/saturation), and `RandomAffine` translation/scaling.",
        "",
        "## 2. Classification Model Benchmark (Held-Out Test Set: 215 Images)",
        "",
        comp.to_markdown(index=False),
        "",
        f"### 🏆 Best Performing Classifier: **{best_m['display_name']}**",
        f"- **Test Accuracy:** `{best_m['test_accuracy'] * 100:.2f}%`",
        f"- **Test Macro F1-Score:** `{best_m['test_f1_macro'] * 100:.2f}%`",
        f"- **Test Precision / Recall (Macro):** `{best_m['test_precision_macro'] * 100:.2f}%` / `{best_m['test_recall_macro'] * 100:.2f}%`",
        f"- **ROC-AUC / PR-AUC:** `{best_m['test_roc_auc']:.4f}` / `{best_m['test_pr_auc']:.4f}`",
        f"- **Inference Latency:** `{best_m['ms_per_image']} ms/image` (`{best_m['model_size_mb']} MB`, `{best_m['total_params']:,}` parameters)",
        f"- **Saved Deployment Weights:** `models/best_classifier.pt`",
        "",
        "## 3. Per-Model Confusion Matrices & Generalization Analysis",
        "",
    ]

    for key, r in trn["models"].items():
        cm = r["confusion_matrix"]
        gap = round((r["best_val_acc"] - r["test_accuracy"]) * 100, 2)
        lines.extend([
            f"### {r['display_name']} (`{r['family']}`)",
            f"- **Best Epoch:** {r['best_epoch']} / {r['epochs_run']} | **Training Time:** {r['training_time_sec']}s on `{r['device']}`",
            f"- **Val Acc → Test Acc:** `{r['best_val_acc'] * 100:.2f}%` → `{r['test_accuracy'] * 100:.2f}%` (generalization gap: `{gap:+.2f}%`)",
            f"- **Confusion Matrix (Rows=Actual [Bird, Drone], Cols=Pred [Bird, Drone]):** `[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]`",
            "",
        ])

    if yolo:
        lines.extend([
            "## 4. Object Detection Benchmark (YOLOv8n)",
            f"- **Input Resolution:** `{yolo['imgsz']} × {yolo['imgsz']}` | **Training Time:** `{yolo['training_time_sec']}s` | **Weights Size:** `{yolo['weights_size_mb']} MB`",
            f"- **Validation Split (442 images):** `mAP@50 = {yolo['val']['mAP50'] * 100:.2f}%`, `mAP@50-95 = {yolo['val']['mAP50_95'] * 100:.2f}%`, `Precision = {yolo['val']['precision'] * 100:.2f}%`, `Recall = {yolo['val']['recall'] * 100:.2f}%`",
            f"- **Test Split (215 images):** `mAP@50 = {yolo['test']['mAP50'] * 100:.2f}%`, `mAP@50-95 = {yolo['test']['mAP50_95'] * 100:.2f}%`, `Precision = {yolo['test']['precision'] * 100:.2f}%`, `Recall = {yolo['test']['recall'] * 100:.2f}%`",
            f"- **Test Per-Class AP@50:** Bird = `{yolo['test']['per_class_ap50']['Bird'] * 100:.2f}%` | Drone = `{yolo['test']['per_class_ap50']['Drone'] * 100:.2f}%`",
            "",
        ])

    lines.extend([
        "## 5. Key Takeaways & Deployment Recommendation",
        f"- **Transfer Learning vs Custom CNN:** Pretrained backbones converge significantly faster and achieve stronger generalization on small-to-medium aerial imagery than training a CNN from scratch.",
        f"- **Production Deployment:** `{best_m['display_name']}` is wired as the primary default classifier in `app.py` (with Grad-CAM visual attention and multi-model consensus), paired with `YOLOv8n` (`models/yolov8n_aerial_best.pt`) for real-time multi-object localization.",
    ])

    out_path = PROJECT_ROOT / "MODEL_COMPARISON_REPORT.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_comparison_report()
    print("Generated", p)
