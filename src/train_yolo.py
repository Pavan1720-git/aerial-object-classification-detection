"""YOLOv8 object detection training, validation, and metrics export."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.modules["mlflow"] = None  # Prevent ultralytics from importing mlflow/pyarrow on Windows

import torch
import yaml
from ultralytics import YOLO, settings

from src.config import (
    DET_DATA_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    SEED,
    YOLO_DATA_YAML,
    YOLO_WEIGHTS,
    ensure_dirs,
)


def prepare_yolo_yaml() -> Path:
    """Create a local absolute-path data.yaml compatible with Ultralytics YOLOv8."""
    cfg = {
        "path": str(DET_DATA_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": ["Bird", "drone"],
    }
    YOLO_DATA_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return YOLO_DATA_YAML


def train_and_evaluate_yolo(epochs: int = 20, imgsz: int = 416, batch: int = 16) -> dict:
    """Train YOLOv8n on the aerial Bird/Drone dataset, validate on val/test, and export metrics."""
    ensure_dirs()
    settings.update({"mlflow": False, "wandb": False, "tensorboard": False})
    yaml_path = prepare_yolo_yaml()
    device = 0 if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    model = YOLO("yolov8n.pt")
    train_res = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=SEED,
        patience=8,
        project=str(RESULTS_DIR / "yolo_runs"),
        name="aerial_yolov8n",
        exist_ok=True,
        verbose=True,
        workers=0,
    )
    train_time_sec = round(time.time() - t0, 2)

    run_dir = Path(train_res.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, YOLO_WEIGHTS)

    # Copy key Ultralytics plots to PLOTS_DIR for dashboard visibility
    for fname in ["results.png", "confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png"]:
        src_p = run_dir / fname
        if src_p.exists():
            shutil.copy2(src_p, PLOTS_DIR / f"yolo_{fname}")

    best_model = YOLO(str(YOLO_WEIGHTS))
    val_metrics = best_model.val(data=str(yaml_path), split="val", imgsz=imgsz, device=device, verbose=False)
    test_metrics = best_model.val(data=str(yaml_path), split="test", imgsz=imgsz, device=device, verbose=False)

    def _extract(m) -> dict:
        box = m.box
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
            "per_class_ap50": {
                "Bird": round(float(box.ap50[0]), 4) if len(box.ap50) > 0 else 0.0,
                "Drone": round(float(box.ap50[1]), 4) if len(box.ap50) > 1 else 0.0,
            },
        }

    # Save sample test predictions image gallery
    test_imgs = sorted((DET_DATA_DIR / "test" / "images").glob("*.jpg"))[:6]
    if test_imgs:
        pred_dir = PLOTS_DIR / "yolo_samples"
        if pred_dir.exists():
            shutil.rmtree(pred_dir)
        best_model.predict(
            source=[str(p) for p in test_imgs],
            imgsz=imgsz,
            conf=0.25,
            save=True,
            project=str(PLOTS_DIR),
            name="yolo_samples",
            exist_ok=True,
            verbose=False,
        )

    payload = {
        "model": "YOLOv8n",
        "imgsz": imgsz,
        "epochs_requested": epochs,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "training_time_sec": train_time_sec,
        "weights_size_mb": round(YOLO_WEIGHTS.stat().st_size / (1024 * 1024), 2) if YOLO_WEIGHTS.exists() else 0.0,
        "val": _extract(val_metrics),
        "test": _extract(test_metrics),
    }
    (RESULTS_DIR / "yolo_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("YOLOv8 summary:", json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    train_and_evaluate_yolo()
