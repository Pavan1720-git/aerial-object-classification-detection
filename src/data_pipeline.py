"""Dataset inspection, EDA, preprocessing, and DataLoader utilities."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLS_DATA_DIR,
    DET_DATA_DIR,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLOTS_DIR,
    RESULTS_DIR,
    SEED,
    ensure_dirs,
)


def set_seed(seed: int = SEED) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(norm_type: str = "imagenet") -> Tuple[transforms.Compose, transforms.Compose]:
    """Build training (augmented) and evaluation (deterministic) image transforms.

    Args:
        norm_type: 'unit' keeps pixels in [0, 1]; 'imagenet' applies ImageNet mean/std normalization.
    """
    norm_layer = (
        [transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        if norm_type == "imagenet"
        else []
    )

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.78, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.15, hue=0.03),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        *norm_layer,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        *norm_layer,
    ])
    return train_tf, eval_tf


def build_dataloaders(
    norm_type: str = "imagenet",
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> Tuple[Dict[str, DataLoader], Dict[str, datasets.ImageFolder], torch.Tensor]:
    """Create train, valid, and test DataLoaders plus inverse-frequency class weights."""
    train_tf, eval_tf = get_transforms(norm_type=norm_type)

    ds_map = {
        "train": datasets.ImageFolder(CLS_DATA_DIR / "train", transform=train_tf),
        "valid": datasets.ImageFolder(CLS_DATA_DIR / "valid", transform=eval_tf),
        "test": datasets.ImageFolder(CLS_DATA_DIR / "test", transform=eval_tf),
    }

    counts = Counter(ds_map["train"].targets)
    total_train = sum(counts.values())
    class_weights = torch.tensor(
        [total_train / (len(counts) * max(counts[i], 1)) for i in range(len(counts))],
        dtype=torch.float32,
    )

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(ds_map["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        "valid": DataLoader(ds_map["valid"], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(ds_map["test"], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    }
    return loaders, ds_map, class_weights


def run_eda(save_plots: bool = True) -> dict:
    """Inspect classification and object-detection datasets, check integrity, and generate EDA plots."""
    ensure_dirs()
    set_seed(SEED)

    splits = ["train", "valid", "test"]
    split_counts: Dict[str, Dict[str, int]] = {}
    corrupted_files: List[str] = []
    widths, heights, file_sizes_kb = [], [], []
    rgb_means = {cls: [] for cls in CLASS_NAMES}
    sample_paths = {cls: [] for cls in CLASS_NAMES}

    for split in splits:
        split_counts[split] = {}
        for cls in CLASS_NAMES:
            cls_dir = CLS_DATA_DIR / split / cls
            imgs = sorted(cls_dir.glob("*.jpg")) + sorted(cls_dir.glob("*.jpeg")) + sorted(cls_dir.glob("*.png"))
            split_counts[split][cls] = len(imgs)
            for p in imgs:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        w, h = im.size
                        widths.append(w)
                        heights.append(h)
                        file_sizes_kb.append(p.stat().st_size / 1024.0)
                        if split == "train":
                            arr = np.asarray(im, dtype=np.float32) / 255.0
                            rgb_means[cls].append(arr.mean(axis=(0, 1)).tolist())
                            if len(sample_paths[cls]) < 8:
                                sample_paths[cls].append(str(p))
                except Exception as exc:
                    corrupted_files.append(f"{p}: {exc}")

    # YOLOv8 label inspection
    yolo_stats: Dict[str, dict] = {}
    for split in splits:
        img_dir = DET_DATA_DIR / split / "images"
        lbl_dir = DET_DATA_DIR / split / "labels"
        img_files = list(img_dir.glob("*.*")) if img_dir.exists() else []
        lbl_files = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        box_counts = Counter()
        boxes_per_image = []
        box_areas = []
        empty_labels = 0
        for lf in lbl_files:
            lines = [ln.strip() for ln in lf.read_text(encoding="utf-8").splitlines() if ln.strip()]
            boxes_per_image.append(len(lines))
            if not lines:
                empty_labels += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) >= 5:
                    cid = int(float(parts[0]))
                    bw, bh = float(parts[3]), float(parts[4])
                    box_counts[CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)] += 1
                    box_areas.append(bw * bh)
        yolo_stats[split] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "empty_labels": empty_labels,
            "total_boxes": sum(box_counts.values()),
            "class_boxes": dict(box_counts),
            "avg_boxes_per_image": round(float(np.mean(boxes_per_image)) if boxes_per_image else 0.0, 3),
            "mean_box_area_ratio": round(float(np.mean(box_areas)) if box_areas else 0.0, 4),
            "median_box_area_ratio": round(float(np.median(box_areas)) if box_areas else 0.0, 4),
        }

    total_cls = sum(sum(v.values()) for v in split_counts.values())
    train_bird = split_counts["train"].get("bird", 0)
    train_drone = split_counts["train"].get("drone", 0)
    imbalance_ratio = round(max(train_bird, train_drone) / max(min(train_bird, train_drone), 1), 3)

    summary = {
        "total_classification_images": total_cls,
        "split_counts": split_counts,
        "train_imbalance_ratio": imbalance_ratio,
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "image_dimensions": {
            "unique_widths": sorted(set(widths))[:10],
            "unique_heights": sorted(set(heights))[:10],
            "min_width": int(min(widths)) if widths else 0,
            "max_width": int(max(widths)) if widths else 0,
            "min_height": int(min(heights)) if heights else 0,
            "max_height": int(max(heights)) if heights else 0,
            "mean_file_size_kb": round(float(np.mean(file_sizes_kb)) if file_sizes_kb else 0.0, 2),
        },
        "channel_stats_train": {
            cls: {
                "mean_rgb": [round(float(x), 4) for x in np.mean(vals, axis=0)] if vals else [0, 0, 0],
                "std_rgb": [round(float(x), 4) for x in np.std(vals, axis=0)] if vals else [0, 0, 0],
            }
            for cls, vals in rgb_means.items()
        },
        "yolo_detection_stats": yolo_stats,
    }

    (RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if save_plots:
        _plot_eda(split_counts, sample_paths, rgb_means, yolo_stats)

    return summary


def _plot_eda(split_counts: dict, sample_paths: dict, rgb_means: dict, yolo_stats: dict) -> None:
    plt.style.use("dark_background")
    palette = {"bird": "#38BDF8", "drone": "#F97316"}

    # 1. Class distribution across splits
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#0B1120")
    splits = ["train", "valid", "test"]
    x = np.arange(len(splits))
    w = 0.34
    birds = [split_counts[s]["bird"] for s in splits]
    drones = [split_counts[s]["drone"] for s in splits]

    ax = axes[0]
    ax.set_facecolor("#111827")
    b1 = ax.bar(x - w / 2, birds, w, label="Bird", color=palette["bird"], edgecolor="#0F172A")
    b2 = ax.bar(x + w / 2, drones, w, label="Drone", color=palette["drone"], edgecolor="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits], fontweight="bold")
    ax.set_ylabel("Image Count")
    ax.set_title("Classification Dataset Split & Class Balance", fontsize=12, fontweight="bold", pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{int(bar.get_height())}",
                ha="center", va="bottom", fontsize=9, color="#E2E8F0")

    ax2 = axes[1]
    ax2.set_facecolor("#111827")
    total_b = sum(birds)
    total_d = sum(drones)
    ax2.pie(
        [total_b, total_d],
        labels=[f"Bird ({total_b})", f"Drone ({total_d})"],
        colors=[palette["bird"], palette["drone"]],
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"width": 0.44, "edgecolor": "#0B1120", "linewidth": 2},
        textprops={"color": "#F8FAFC", "fontsize": 10, "fontweight": "bold"},
    )
    ax2.set_title("Overall Class Share (3,319 Images)", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_class_distribution.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 2. Sample Grid (4 Birds + 4 Drones)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), facecolor="#0B1120")
    for row_idx, cls in enumerate(CLASS_NAMES):
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            if col_idx < len(sample_paths[cls]):
                img = Image.open(sample_paths[cls][col_idx]).convert("RGB")
                ax.imshow(img)
                ax.set_title(f"{cls.upper()} #{col_idx + 1}", color=palette[cls], fontsize=10, fontweight="bold")
            ax.axis("off")
    fig.suptitle("Aerial Dataset Sample Inspection (Bird vs Drone)", fontsize=14, fontweight="bold", color="#F8FAFC")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_sample_grid.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 3. Augmentation Showcase
    train_tf, _ = get_transforms("unit")
    if sample_paths["drone"]:
        src_img = Image.open(sample_paths["drone"][0]).convert("RGB")
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), facecolor="#0B1120")
        axes[0, 0].imshow(src_img.resize((IMG_SIZE, IMG_SIZE)))
        axes[0, 0].set_title("Original (224x224)", color="#38BDF8", fontsize=10, fontweight="bold")
        axes[0, 0].axis("off")
        for idx in range(1, 8):
            r, c = divmod(idx, 4)
            aug = train_tf(src_img).permute(1, 2, 0).numpy().clip(0, 1)
            axes[r, c].imshow(aug)
            axes[r, c].set_title(f"Augmented #{idx}", color="#94A3B8", fontsize=10)
            axes[r, c].axis("off")
        fig.suptitle("Training Data Augmentation Pipeline (Crop, Flip, Rotate, Brightness/Zoom)",
                     fontsize=13, fontweight="bold", color="#F8FAFC")
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / "eda_augmentation_showcase.png", dpi=160, facecolor="#0B1120")
        plt.close(fig)

    # 4. Channel intensity distribution
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#0B1120")
    ax.set_facecolor("#111827")
    for cls in CLASS_NAMES:
        arr = np.array(rgb_means[cls])
        if len(arr) > 0:
            lum = 0.299 * arr[:, 0] + 0.587 * arr[:, 1] + 0.114 * arr[:, 2]
            ax.hist(lum, bins=30, alpha=0.55, label=f"{cls.title()} Mean Luminance", color=palette[cls], density=True)
    ax.set_xlabel("Normalized Luminance [0, 1]")
    ax.set_ylabel("Density")
    ax.set_title("Training Set Luminance Distribution by Class", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_pixel_intensity.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)

    # 5. YOLOv8 bbox stats
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#0B1120")
    ax.set_facecolor("#111827")
    x = np.arange(len(splits))
    b_boxes = [yolo_stats[s]["class_boxes"].get("bird", 0) for s in splits]
    d_boxes = [yolo_stats[s]["class_boxes"].get("drone", 0) for s in splits]
    ax.bar(x - 0.17, b_boxes, 0.34, label="Bird Boxes", color=palette["bird"])
    ax.bar(x + 0.17, d_boxes, 0.34, label="Drone Boxes", color=palette["drone"])
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits], fontweight="bold")
    ax.set_ylabel("Bounding Box Count")
    ax.set_title("YOLOv8 Object Detection Ground-Truth Annotation Counts", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)
    for i, (vb, vd) in enumerate(zip(b_boxes, d_boxes)):
        ax.text(i - 0.17, vb + 20, str(vb), ha="center", fontsize=9)
        ax.text(i + 0.17, vd + 20, str(vd), ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_yolo_bbox_stats.png", dpi=160, facecolor="#0B1120")
    plt.close(fig)


if __name__ == "__main__":
    report = run_eda(save_plots=True)
    print(json.dumps(report, indent=2))
