"""Classification model architectures (Custom CNN + Transfer Learning) and Grad-CAM."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES


class ConvBlock(nn.Module):
    """Double-conv residual-friendly block with BatchNorm, GELU/ReLU, and MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AerialCustomCNN(nn.Module):
    """Purpose-built 4-stage CNN for aerial Bird vs Drone classification."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout=0.05),      # 224 -> 112
            ConvBlock(32, 64, dropout=0.10),     # 112 -> 56
            ConvBlock(64, 128, dropout=0.15),    # 56 -> 28
            ConvBlock(128, 256, dropout=0.20),   # 28 -> 14
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.45),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(model_key: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Instantiate a classification model by key."""
    if model_key == "custom_cnn":
        return AerialCustomCNN(num_classes=num_classes)

    if model_key == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )
        return model

    if model_key == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )
        return model

    if model_key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
        return model

    raise ValueError(f"Unknown model key: {model_key}")


def get_target_conv_layer(model: nn.Module, model_key: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM visualization."""
    if model_key == "custom_cnn":
        return model.features[-1].block[3]
    if model_key == "mobilenetv2":
        return model.features[-1]
    if model_key == "resnet50":
        return model.layer4[-1]
    if model_key == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target layer configured for {model_key}")


def compute_gradcam(
    model: nn.Module,
    model_key: str,
    input_tensor: torch.Tensor,
    class_idx: int,
    orig_rgb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a Grad-CAM heatmap and blended RGB overlay for visual interpretability."""
    model.eval()
    target_layer = get_target_conv_layer(model, model_key)

    activations = []
    gradients = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        score = logits[0, class_idx]
        model.zero_grad()
        score.backward()

        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        h, w = orig_rgb.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_TURBO)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.62 * orig_rgb + 0.38 * heatmap_rgb)
        return cam_resized, overlay
    finally:
        h1.remove()
        h2.remove()


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
