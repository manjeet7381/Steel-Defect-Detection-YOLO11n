
from ultralytics import YOLO
from pathlib import Path
import json


def main():

    # Model and dataset paths
    MODEL_PATH = Path(
        r"runs\detect\runs\steel_defect\yolo11n_neu\weights\best.pt"
    )

    DATA_PATH = Path(r"data\neu_yolo\data.yaml")

    # Verify files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_PATH}")

    # Load trained model
    model = YOLO(str(MODEL_PATH))

    print("\n" + "=" * 60)
    print("YOLO11n STEEL DEFECT DETECTION - TEST EVALUATION")
    print("=" * 60)

    # Evaluate on test dataset
    metrics = model.val(
        data=str(DATA_PATH),
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        plots=True,
        save_json=True,
        project="runs/steel_defect",
        name="test_evaluation",
        exist_ok=True,
        verbose=True
    )

    # Extract metrics
    results = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    # Display results
    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    for key, value in results.items():
        print(f"{key:<15}: {value:.4f} ({value * 100:.2f}%)")

    # Save metrics
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "test_metrics.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print("\nMetrics saved to:", output_file)
    print("Evaluation plots saved in:")
    print("runs/steel_defect/test_evaluation/")

    print("\nTEST EVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
