"""Training pipeline for Custom CNN and Transfer Learning classifiers."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    MODEL_SPECS,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    ensure_dirs,
)
from src.data_pipeline import build_dataloaders, set_seed
from src.models import build_model, count_parameters


def _run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer=None,
    device: torch.device = DEVICE,
    scaler=None,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[float] = []

    use_amp = is_train and device.type == "cuda" and scaler is not None

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, targets)
                if is_train:
                    loss.backward()
                    optimizer.step()

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            total_loss += loss.item() * images.size(0)
            all_targets.extend(targets.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())
            all_probs.extend(probs.detach().cpu().tolist())

    n = max(len(all_targets), 1)
    avg_loss = total_loss / n
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    acc = accuracy_score(y_true, y_pred)
    return avg_loss, float(acc), y_true, y_pred, y_prob


def _set_backbone_trainable(model: nn.Module, model_key: str, trainable: bool) -> None:
    if model_key == "custom_cnn":
        for p in model.parameters():
            p.requires_grad = True
        return

    head_attr = "fc" if model_key == "resnet50" else "classifier"
    for name, param in model.named_parameters():
        if name.startswith(head_attr):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def train_single_model(
    model_key: str,
    epochs: int = 18,
    warmup_epochs: int = 3,
    patience: int = 5,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Train and evaluate a single model with EarlyStopping and ModelCheckpoint."""
    ensure_dirs()
    set_seed(SEED)
    spec = MODEL_SPECS[model_key]
    norm_type = spec["norm"]
    ckpt_path: Path = spec["checkpoint"]

    loaders, _, class_weights = build_dataloaders(norm_type=norm_type, batch_size=batch_size, num_workers=0)
    model = build_model(model_key, pretrained=(model_key != "custom_cnn")).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE), label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda") if DEVICE.type == "cuda" else None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }

    best_val_score = -1.0
    best_epoch = 0
    no_improve = 0
    start_time = time.time()

    if model_key == "custom_cnn":
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        phase_epochs = [(epochs, optimizer, scheduler)]
    else:
        # Phase 1: train classification head while freezing backbone
        _set_backbone_trainable(model, model_key, trainable=False)
        opt_head = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
        sched_head = CosineAnnealingLR(opt_head, T_max=max(warmup_epochs, 1), eta_min=2e-4)

        # Phase 2 will unfreeze backbone with lower LR
        phase_epochs = [
            (warmup_epochs, opt_head, sched_head),
            (max(epochs - warmup_epochs, 1), None, None),
        ]

    epoch_idx = 0
    stop_early = False

    for p_idx, (n_ep, opt, sched) in enumerate(phase_epochs):
        if stop_early:
            break
        if p_idx == 1 and model_key != "custom_cnn":
            _set_backbone_trainable(model, model_key, trainable=True)
            head_attr = "fc" if model_key == "resnet50" else "classifier"
            head_params = [p for n, p in model.named_parameters() if n.startswith(head_attr)]
            body_params = [p for n, p in model.named_parameters() if not n.startswith(head_attr)]
            opt = AdamW(
                [
                    {"params": body_params, "lr": 1.5e-4},
                    {"params": head_params, "lr": 5e-4},
                ],
                weight_decay=1e-4,
            )
            sched = CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)

        for _ in range(n_ep):
            epoch_idx += 1
            tr_loss, tr_acc, _, _, _ = _run_epoch(model, loaders["train"], criterion, optimizer=opt, scaler=scaler)
            val_loss, val_acc, vy_true, vy_pred, _ = _run_epoch(model, loaders["valid"], criterion, optimizer=None)
            sched.step()

            v_prec = float(precision_score(vy_true, vy_pred, average="macro", zero_division=0))
            v_rec = float(recall_score(vy_true, vy_pred, average="macro", zero_division=0))
            v_f1 = float(f1_score(vy_true, vy_pred, average="macro", zero_division=0))

            history["train_loss"].append(round(tr_loss, 5))
            history["train_acc"].append(round(tr_acc, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["val_acc"].append(round(val_acc, 5))
            history["val_precision"].append(round(v_prec, 5))
            history["val_recall"].append(round(v_rec, 5))
            history["val_f1"].append(round(v_f1, 5))

            print(
                f"[{spec['display_name']}] Epoch {epoch_idx:02d}/{epochs} | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={v_f1:.4f}",
                flush=True,
            )

            # Checkpoint on best macro-F1 (tie-break on val_acc)
            score = v_f1 + 0.001 * val_acc
            if score > best_val_score:
                best_val_score = score
                best_epoch = epoch_idx
                no_improve = 0
                torch.save(
                    {
                        "model_key": model_key,
                        "display_name": spec["display_name"],
                        "norm": norm_type,
                        "class_names": CLASS_NAMES,
                        "model_state_dict": model.state_dict(),
                        "val_acc": val_acc,
                        "val_f1": v_f1,
                        "best_epoch": best_epoch,
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1
                if p_idx > 0 or model_key == "custom_cnn":
                    if no_improve >= patience:
                        print(f"[{spec['display_name']}] EarlyStopping triggered at epoch {epoch_idx}.", flush=True)
                        stop_early = True
                        break

    train_time_sec = round(time.time() - start_time, 2)

    # Load best checkpoint and evaluate on test split
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Measure inference latency (ms/image) on test set
    t_inf0 = time.time()
    test_loss, test_acc, ty_true, ty_pred, ty_prob = _run_epoch(model, loaders["test"], criterion, optimizer=None)
    inf_total_ms = (time.time() - t_inf0) * 1000.0
    ms_per_image = round(inf_total_ms / max(len(ty_true), 1), 3)

    total_params, trainable_params = count_parameters(model)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    test_precision = float(precision_score(ty_true, ty_pred, average="macro", zero_division=0))
    test_recall = float(recall_score(ty_true, ty_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(ty_true, ty_pred, average="macro", zero_division=0))
    test_roc_auc = float(roc_auc_score(ty_true, ty_prob))
    test_pr_auc = float(average_precision_score(ty_true, ty_prob))
    cm = confusion_matrix(ty_true, ty_pred).tolist()
    cls_rep = classification_report(ty_true, ty_pred, target_names=["Bird", "Drone"], output_dict=True, zero_division=0)

    result = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "norm": norm_type,
        "device": str(DEVICE),
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "training_time_sec": train_time_sec,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": model_size_mb,
        "ms_per_image": ms_per_image,
        "best_val_acc": round(float(ckpt["val_acc"]), 4),
        "best_val_f1": round(float(ckpt["val_f1"]), 4),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision_macro": round(test_precision, 4),
        "test_recall_macro": round(test_recall, 4),
        "test_f1_macro": round(test_f1, 4),
        "test_roc_auc": round(test_roc_auc, 4),
        "test_pr_auc": round(test_pr_auc, 4),
        "confusion_matrix": cm,
        "classification_report": cls_rep,
        "y_true": ty_true.tolist(),
        "y_pred": ty_pred.tolist(),
        "y_prob": [round(float(p), 5) for p in ty_prob],
        "history": history,
    }
    return result


def train_all_classifiers(epochs_custom: int = 18, epochs_tl: int = 12) -> dict:
    """Train Custom CNN + MobileNetV2 + ResNet50 + EfficientNet-B0 and persist comparison artifacts."""
    ensure_dirs()
    if DEVICE.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 8)

    all_results: Dict[str, dict] = {}

    schedules = [
        ("custom_cnn", epochs_custom, 0, 6),
        ("mobilenetv2", epochs_tl, 3, 5),
        ("efficientnet_b0", epochs_tl, 3, 5),
        ("resnet50", max(epochs_tl - 2, 8), 2, 4),
    ]

    for key, ep, warm, pat in schedules:
        print(f"\n=== Training {MODEL_SPECS[key]['display_name']} on {DEVICE} ===", flush=True)
        res = train_single_model(key, epochs=ep, warmup_epochs=warm, patience=pat)
        all_results[key] = res
        # Persist incremental progress after each model completes
        (RESULTS_DIR / "training_metrics_partial.json").write_text(
            json.dumps({"device": str(DEVICE), "models": all_results}, indent=2),
            encoding="utf-8",
        )

    # Select best overall model by test F1 then test Accuracy
    best_key = max(
        all_results.keys(),
        key=lambda k: (all_results[k]["test_f1_macro"], all_results[k]["test_accuracy"]),
    )
    best_src = MODEL_SPECS[best_key]["checkpoint"]
    best_dst = MODELS_DIR / "best_classifier.pt"
    shutil.copy2(best_src, best_dst)

    meta = {
        "best_model_key": best_key,
        "display_name": all_results[best_key]["display_name"],
        "test_accuracy": all_results[best_key]["test_accuracy"],
        "test_f1_macro": all_results[best_key]["test_f1_macro"],
        "test_roc_auc": all_results[best_key]["test_roc_auc"],
    }
    (MODELS_DIR / "best_classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    payload = {
        "device": str(DEVICE),
        "best_model_key": best_key,
        "models": all_results,
    }
    (RESULTS_DIR / "training_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = []
    for k, r in all_results.items():
        rows.append({
            "Model Key": k,
            "Model": r["display_name"],
            "Family": r["family"],
            "Best Epoch": r["best_epoch"],
            "Val Accuracy": r["best_val_acc"],
            "Test Accuracy": r["test_accuracy"],
            "Test Precision": r["test_precision_macro"],
            "Test Recall": r["test_recall_macro"],
            "Test F1-Score": r["test_f1_macro"],
            "ROC-AUC": r["test_roc_auc"],
            "Train Time (s)": r["training_time_sec"],
            "Params": r["total_params"],
            "Size (MB)": r["model_size_mb"],
            "Latency (ms/img)": r["ms_per_image"],
        })
    pd.DataFrame(rows).sort_values(by=["Test F1-Score", "Test Accuracy"], ascending=False).to_csv(
        RESULTS_DIR / "model_comparison.csv", index=False
    )
    print(f"\nBest model selected: {all_results[best_key]['display_name']} (F1={meta['test_f1_macro']}, Acc={meta['test_accuracy']})")
    return payload


if __name__ == "__main__":
    train_all_classifiers()
