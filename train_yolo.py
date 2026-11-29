
import os

# Fix MLflow legacy file-store compatibility
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import torch
import multiprocessing
from ultralytics import YOLO


def main():

    DATA = (
        r"F:\TITAN INTERVIEW\Steel defect detection"
        r"\NEU-DET\Project1_NEU\data.yaml"
    )

    print("=" * 50)
    print("GPU CHECK")
    print("=" * 50)

    print("CUDA Available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load pretrained model
    model = YOLO("yolo11n.pt")

    print("\nStarting YOLO training...")

    results = model.train(
        data=DATA,

        # Training
        epochs=100,
        imgsz=640,
        batch=16,

        # Windows multiprocessing
        workers=0,

        # GPU
        device=0 if torch.cuda.is_available() else "cpu",

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        cos_lr=True,

        # Early stopping
        patience=20,

        # Reproducibility
        seed=42,

        # Output
        project="runs/neu_defect",
        name="yolo11n_baseline",
        exist_ok=True,

        # Training options
        amp=True,
        plots=True,
        save=True,
        verbose=True
    )

    print("\nTraining completed successfully!")

    print(
        "Best model:",
        "runs/neu_defect/yolo11n_baseline/weights/best.pt"
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
