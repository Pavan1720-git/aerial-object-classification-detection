"""Central configuration for Aerial Object Classification & Detection."""

from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CLS_DATA_DIR = DATA_DIR / "classification"
DET_DATA_DIR = DATA_DIR / "object_detection"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

CLASS_NAMES = ["bird", "drone"]
DISPLAY_NAMES = {"bird": "Bird", "drone": "Drone"}
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SPECS = {
    "custom_cnn": {
        "display_name": "Custom CNN",
        "family": "Custom Architecture",
        "checkpoint": MODELS_DIR / "custom_cnn_best.pt",
        "norm": "unit",  # pixel values normalized to [0, 1]
    },
    "mobilenetv2": {
        "display_name": "MobileNetV2",
        "family": "Transfer Learning",
        "checkpoint": MODELS_DIR / "mobilenetv2_best.pt",
        "norm": "imagenet",
    },
    "resnet50": {
        "display_name": "ResNet50",
        "family": "Transfer Learning",
        "checkpoint": MODELS_DIR / "resnet50_best.pt",
        "norm": "imagenet",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "family": "Transfer Learning",
        "checkpoint": MODELS_DIR / "efficientnet_b0_best.pt",
        "norm": "imagenet",
    },
}

YOLO_WEIGHTS = MODELS_DIR / "yolov8n_aerial_best.pt"
YOLO_DATA_YAML = DET_DATA_DIR / "data_local.yaml"


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR, NOTEBOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)
