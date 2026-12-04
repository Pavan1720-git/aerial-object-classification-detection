"""Sanity checks for project modules, model forward passes, and Streamlit syntax."""

import py_compile
from pathlib import Path
import torch

from src.config import MODEL_SPECS, NUM_CLASSES, IMG_SIZE
from src.models import build_model, count_parameters


def main():
    root = Path(__file__).resolve().parent
    for py_file in [
        root / "app.py",
        root / "src" / "config.py",
        root / "src" / "data_pipeline.py",
        root / "src" / "models.py",
        root / "src" / "train_classifiers.py",
        root / "src" / "evaluate.py",
        root / "src" / "train_yolo.py",
        root / "src" / "inference.py",
        root / "src" / "generate_report.py",
    ]:
        py_compile.compile(str(py_file), doraise=True)
    print("Syntax checks passed for all Python modules.")

    dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    for key in MODEL_SPECS:
        m = build_model(key, pretrained=False)
        m.eval()
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (2, NUM_CLASSES), f"Unexpected output shape for {key}: {out.shape}"
        tot, _ = count_parameters(m)
        print(f"Model {key:16s} OK | output={tuple(out.shape)} | params={tot:,}")


if __name__ == "__main__":
    main()
