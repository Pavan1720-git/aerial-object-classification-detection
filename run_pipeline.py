"""End-to-end training, evaluation, and reporting orchestrator for Aerial Object Classification & Detection."""

from src.data_pipeline import run_eda
from src.train_classifiers import train_all_classifiers
from src.evaluate import generate_evaluation_plots
from src.train_yolo import train_and_evaluate_yolo
from src.generate_report import generate_comparison_report


def main():
    print("Step 1/5: Running EDA & Dataset Integrity Verification...")
    run_eda(save_plots=True)

    print("\nStep 2/5: Training Custom CNN + Transfer Learning Classifiers...")
    train_all_classifiers(epochs_custom=22, epochs_tl=15)

    print("\nStep 3/5: Generating Evaluation Plots...")
    generate_evaluation_plots()

    print("\nStep 4/5: Training & Validating YOLOv8n Object Detector...")
    train_and_evaluate_yolo(epochs=20, imgsz=416, batch=16)

    print("\nStep 5/5: Generating MODEL_COMPARISON_REPORT.md...")
    generate_comparison_report()
    print("\nAll pipeline stages completed successfully!")


if __name__ == "__main__":
    main()
