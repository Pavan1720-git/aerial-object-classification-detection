"""Generate clean, structured Jupyter notebooks for all project workflow stages."""

from pathlib import Path
import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent / "notebooks"


def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def main():
    NB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. EDA & Preprocessing
    nb1 = make_nb([
        nbf.v4.new_markdown_cell(
            "# 01 — Dataset Exploration, Preprocessing & Augmentation\n"
            "**Project:** Aerial Object Classification & Detection (Bird vs Drone)\n\n"
            "This notebook inspects folder structure, class balance, image integrity, pixel intensity statistics, "
            "and demonstrates the `224x224` normalization and augmentation pipeline."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "from src.data_pipeline import run_eda, get_transforms\n"
            "summary = run_eda(save_plots=True)\n"
            "print('Total Classification Images:', summary['total_classification_images'])\n"
            "print('Split Counts:', summary['split_counts'])\n"
            "print('Train Imbalance Ratio:', summary['train_imbalance_ratio'])\n"
            "print('Corrupted Files:', summary['corrupted_files_count'])"
        ),
        nbf.v4.new_code_cell(
            "from PIL import Image\nfrom IPython.display import display\nfrom src.config import PLOTS_DIR\n\n"
            "for name in ['eda_class_distribution.png', 'eda_sample_grid.png', 'eda_augmentation_showcase.png']:\n"
            "    p = PLOTS_DIR / name\n"
            "    if p.exists():\n"
            "        print(name)\n"
            "        display(Image.open(p))"
        ),
    ])
    nbf.write(nb1, NB_DIR / "01_EDA_and_Preprocessing.ipynb")

    # 2. Classification Models (Custom CNN & Transfer Learning)
    nb2 = make_nb([
        nbf.v4.new_markdown_cell(
            "# 02 — Classification Model Building & Training (Custom CNN + Transfer Learning)\n"
            "Trains four architectures with EarlyStopping, ModelCheckpoint, class-weighted CrossEntropyLoss, "
            "and CosineAnnealingLR:\n"
            "- **Custom CNN** (`AerialCustomCNN`)\n"
            "- **MobileNetV2** (Transfer Learning)\n"
            "- **ResNet50** (Transfer Learning)\n"
            "- **EfficientNet-B0** (Transfer Learning)"
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "from src.models import build_model, count_parameters\n"
            "for key in ['custom_cnn', 'mobilenetv2', 'resnet50', 'efficientnet_b0']:\n"
            "    m = build_model(key, pretrained=False)\n"
            "    tot, trn = count_parameters(m)\n"
            "    print(f'{key:16s} | total params: {tot:,}')"
        ),
        nbf.v4.new_code_cell(
            "from src.train_classifiers import train_all_classifiers\n"
            "# Run full training & evaluation across all 4 models\n"
            "metrics = train_all_classifiers()"
        ),
    ])
    nbf.write(nb2, NB_DIR / "02_Classification_Models_Custom_and_TL.ipynb")

    # 3. Model Evaluation & Comparison
    nb3 = make_nb([
        nbf.v4.new_markdown_cell(
            "# 03 — Model Evaluation & Comparative Benchmark\n"
            "Evaluates all trained classifiers on the held-out Test set (215 images) using Accuracy, Precision, "
            "Recall, F1-Score, ROC-AUC, PR-AUC, Confusion Matrices, and Training Curves."
        ),
        nbf.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\nimport pandas as pd\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "from src.config import RESULTS_DIR, PLOTS_DIR\n"
            "from src.evaluate import generate_evaluation_plots\n\n"
            "generate_evaluation_plots()\n"
            "df = pd.read_csv(RESULTS_DIR / 'model_comparison.csv')\n"
            "display(df)"
        ),
        nbf.v4.new_code_cell(
            "from PIL import Image\nfrom IPython.display import display\n\n"
            "for plot_name in ['training_curves.png', 'confusion_matrices.png', 'roc_pr_curves.png', 'model_comparison_chart.png']:\n"
            "    p = PLOTS_DIR / plot_name\n"
            "    if p.exists():\n"
            "        print(plot_name)\n"
            "        display(Image.open(p))"
        ),
    ])
    nbf.write(nb3, NB_DIR / "03_Model_Evaluation_and_Comparison.ipynb")

    # 4. YOLOv8 Object Detection
    nb4 = make_nb([
        nbf.v4.new_markdown_cell(
            "# 04 — Real-Time Aerial Object Detection with YOLOv8\n"
            "Configures `data_local.yaml`, trains `yolov8n.pt` on the 3,319-image Roboflow/YOLOv8 dataset, "
            "validates mAP@50 & mAP@50-95 on Validation & Test splits, and visualizes bounding-box predictions."
        ),
        nbf.v4.new_code_cell(
            "import sys, json\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path('..').resolve()))\n\n"
            "from src.train_yolo import prepare_yolo_yaml, train_and_evaluate_yolo\n"
            "yaml_path = prepare_yolo_yaml()\n"
            "print('Configured YAML:', yaml_path)\n"
            "yolo_metrics = train_and_evaluate_yolo()\n"
            "print(json.dumps(yolo_metrics, indent=2))"
        ),
        nbf.v4.new_code_cell(
            "from PIL import Image\nfrom IPython.display import display\nfrom src.config import PLOTS_DIR\n\n"
            "for fname in ['yolo_results.png', 'yolo_PR_curve.png', 'yolo_confusion_matrix_normalized.png']:\n"
            "    p = PLOTS_DIR / fname\n"
            "    if p.exists():\n"
            "        display(Image.open(p))"
        ),
    ])
    nbf.write(nb4, NB_DIR / "04_YOLOv8_Object_Detection.ipynb")
    print("Generated 4 notebooks in", NB_DIR)


if __name__ == "__main__":
    main()
