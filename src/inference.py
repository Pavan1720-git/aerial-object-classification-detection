"""Unified inference engine for Classification, Grad-CAM, and YOLOv8 Detection."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms
from ultralytics import YOLO

from src.config import (
    CLASS_NAMES,
    DEVICE,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_SPECS,
    YOLO_WEIGHTS,
)
from src.models import build_model, compute_gradcam


def _build_eval_transform(norm_type: str) -> transforms.Compose:
    layers = [transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()]
    if norm_type == "imagenet":
        layers.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(layers)


def load_classifier(model_key: str) -> Tuple[torch.nn.Module, dict]:
    """Load a trained classifier checkpoint from disk."""
    spec = MODEL_SPECS[model_key]
    ckpt_path = spec["checkpoint"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = build_model(model_key, pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_classification(
    image: Image.Image,
    model_key: str,
    model: Optional[torch.nn.Module] = None,
    with_gradcam: bool = True,
) -> dict:
    """Run Bird vs Drone classification and optional Grad-CAM on a PIL image."""
    rgb_img = image.convert("RGB")
    spec = MODEL_SPECS[model_key]
    tf = _build_eval_transform(spec["norm"])

    if model is None:
        model, _ = load_classifier(model_key)

    tensor = tf(rgb_img).unsqueeze(0).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx].title()
    confidence = float(probs[pred_idx])

    cam_overlay = None
    if with_gradcam:
        orig_resized = np.array(rgb_img.resize((IMG_SIZE, IMG_SIZE)))
        _, cam_overlay = compute_gradcam(model, model_key, tensor, pred_idx, orig_resized)

    return {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "predicted_class": pred_label,
        "confidence": confidence,
        "probabilities": {
            "Bird": float(probs[0]),
            "Drone": float(probs[1]),
        },
        "latency_ms": latency_ms,
        "gradcam_overlay": cam_overlay,
    }


def load_yolo_detector() -> YOLO:
    """Load the trained YOLOv8n aerial object detector."""
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLOv8 weights not found: {YOLO_WEIGHTS}")
    return YOLO(str(YOLO_WEIGHTS))


def predict_detection(
    image: Image.Image,
    yolo_model: Optional[YOLO] = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> dict:
    """Run YOLOv8 object detection and return annotated image plus structured detections."""
    if yolo_model is None:
        yolo_model = load_yolo_detector()

    rgb_img = image.convert("RGB")
    arr = np.array(rgb_img)
    t0 = time.perf_counter()
    results = yolo_model.predict(
        source=arr,
        conf=conf_thresh,
        iou=iou_thresh,
        imgsz=416,
        verbose=False,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    res = results[0]
    detections: List[dict] = []
    annotated = arr.copy()

    # Tactical colors: Bird -> Cyan (#38BDF8), Drone -> Amber/Orange (#F97316)
    color_map = {"Bird": (56, 189, 248), "Drone": (249, 115, 22)}

    if res.boxes is not None and len(res.boxes) > 0:
        h_img, w_img = annotated.shape[:2]
        thickness = max(2, int(round(min(h_img, w_img) / 180)))
        font_scale = max(0.5, min(h_img, w_img) / 550.0)

        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            raw_name = res.names.get(cls_id, str(cls_id))
            label = "Bird" if raw_name.lower() == "bird" else "Drone"
            col = color_map.get(label, (16, 185, 129))

            detections.append({
                "class": label,
                "confidence": round(conf, 4),
                "bbox_xyxy": [x1, y1, x2, y2],
                "area_pct": round(((x2 - x1) * (y2 - y1)) / max(w_img * h_img, 1) * 100.0, 2),
            })

            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, thickness)
            # Corner reticles for surveillance aesthetic
            corner = max(10, int(min(x2 - x1, y2 - y1) * 0.22))
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(annotated, (cx, cy), (cx + dx * corner, cy), (255, 255, 255), thickness)
                cv2.line(annotated, (cx, cy), (cx, cy + dy * corner), (255, 255, 255), thickness)

            txt = f"{label.upper()} {conf * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            y_text = max(y1 - 8, th + 6)
            cv2.rectangle(annotated, (x1, y_text - th - 6), (x1 + tw + 10, y_text + 4), col, -1)
            cv2.putText(annotated, txt, (x1 + 5, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 15, 28), 2)

    bird_count = sum(1 for d in detections if d["class"] == "Bird")
    drone_count = sum(1 for d in detections if d["class"] == "Drone")

    return {
        "annotated_image": Image.fromarray(annotated),
        "detections": detections,
        "counts": {"Bird": bird_count, "Drone": drone_count, "Total": len(detections)},
        "latency_ms": latency_ms,
    }
