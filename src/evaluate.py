"""Evaluation visualizations and model comparison plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import PLOTS_DIR, RESULTS_DIR, ensure_dirs

COLORS = {
    "custom_cnn": "#94A3B8",
    "mobilenetv2": "#38BDF8",
    "resnet50": "#A855F7",
    "efficientnet_b0": "#10B981",
}


def generate_evaluation_plots(metrics_path: Path | None = None) -> None:
    """Create accuracy/loss curves, confusion matrices, ROC/PR curves, and comparison charts."""
    ensure_dirs()
    path = metrics_path or (RESULTS_DIR / "training_metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    models_dict = data["models"]

    plt.style.use("dark_background")

    # 1. Accuracy & Loss Curves (2x2 grid per model or combined 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="#0B1120")
    for ax, (key, res) in zip(axes.flat, models_dict.items()):
        ax.set_facecolor("#111827")
        hist = res["history"]
        epochs = range(1, len(hist["train_acc"]) + 1)
        ax.plot(epochs, hist["train_acc"], label="Train Acc", color="#38BDF8", linewidth=2)
        ax.plot(epochs, hist["val_acc"], label="Val Acc", color="#10B981", linewidth=2)
        ax_loss = ax.twinx()
        ax_loss.plot(epochs, hist["train_loss"], label="Train Loss", color="#F97316", linestyle="--", alpha=0.8)
        ax_loss.plot(epochs, hist["val_loss"], label="Val Loss", color="#EF4444", linestyle="--", alpha=0.85)
        ax_loss.set_ylabel("Loss", color="#FCA5A5", fontsize=9)
        ax.set_title(f"{res['display_name']} (Best Ep {res['best_epoch']} | Test Acc {res['test_accuracy']*100:.2f}%)",
                     fontsize=11, fontweight="bold", color="#F8FAFC")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy", color="#7DD3FC")
        ax.set_ylim(0.45, 1.02)
        ax.grid(alpha=0.16)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_loss.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Training & Validation Accuracy / Loss Trajectories", fontsize=14, fontweight="bold", color="#F8FAFC")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "training_curves.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 2. Confusion Matrices Grid
    fig, axes = plt.subplots(1, len(models_dict), figsize=(4.2 * len(models_dict), 4.2), facecolor="#0B1120")
    if len(models_dict) == 1:
        axes = [axes]
    for ax, (key, res) in zip(axes, models_dict.items()):
        cm = np.array(res["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Bird", "Drone"], fontweight="bold")
        ax.set_yticklabels(["Bird", "Drone"], fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{res['display_name']}\nAcc: {res['test_accuracy']*100:.1f}% | F1: {res['test_f1_macro']*100:.1f}%",
                     fontsize=10.5, fontweight="bold")
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13, fontweight="bold",
                        color="#0F172A" if cm[i, j] > thresh else "#F8FAFC")
    fig.suptitle("Test Set Confusion Matrices (215 Images: 121 Bird, 94 Drone)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 3. ROC & Precision-Recall Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0B1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.grid(alpha=0.18)

    for key, res in models_dict.items():
        y_true = np.array(res["y_true"])
        y_prob = np.array(res["y_prob"])
        c = COLORS.get(key, "#E2E8F0")
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax1.plot(fpr, tpr, label=f"{res['display_name']} (AUC={res['test_roc_auc']:.4f})", color=c, linewidth=2.2)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ax2.plot(rec, prec, label=f"{res['display_name']} (AP={res['test_pr_auc']:.4f})", color=c, linewidth=2.2)

    ax1.plot([0, 1], [0, 1], "k--", color="#475569", linewidth=1)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves (Test Set)", fontsize=12, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=9)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves (Drone Positive Class)", fontsize=12, fontweight="bold")
    ax2.legend(frameon=False, loc="lower left", fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_pr_curves.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 4. Model Comparison Summary Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), facecolor="#0B1120")
    names = [r["display_name"] for r in models_dict.values()]
    accs = [r["test_accuracy"] * 100 for r in models_dict.values()]
    f1s = [r["test_f1_macro"] * 100 for r in models_dict.values()]
    times = [r["training_time_sec"] for r in models_dict.values()]
    x = np.arange(len(names))

    ax1.set_facecolor("#111827")
    b1 = ax1.bar(x - 0.18, accs, 0.35, label="Accuracy (%)", color="#38BDF8")
    b2 = ax1.bar(x + 0.18, f1s, 0.35, label="Macro F1 (%)", color="#10B981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontweight="bold")
    ax1.set_ylim(max(0, min(accs + f1s) - 10), 103)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Classification Performance Comparison", fontsize=12, fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.18)
    for bar in list(b1) + list(b2):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}%",
                 ha="center", fontsize=8.5)

    ax2.set_facecolor("#111827")
    b3 = ax2.bar(x, times, 0.48, color=[COLORS.get(k, "#A855F7") for k in models_dict.keys()])
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontweight="bold")
    ax2.set_ylabel("Training Time (seconds)")
    ax2.set_title("Training Wall-Clock Time", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.18)
    for bar in b3:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.1f}s",
                 ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison_chart.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)


if __name__ == "__main__":
    generate_evaluation_plots()
