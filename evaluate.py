
from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO11n steel defect detector")
    parser.add_argument("--model", type=str, default="models/best.pt")
    parser.add_argument("--data", type=str, default="data.yaml")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="evaluation")
    parser.add_argument("--name", type=str, default="steel_defect_eval")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("=" * 60)
    print("YOLO11n STEEL DEFECT MODEL EVALUATION")
    print("=" * 60)

    model = YOLO(str(model_path))

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        plots=True,
        save_json=True,
        verbose=True
    )

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    box = metrics.box

    print(f"Precision       : {box.mp:.4f}")
    print(f"Recall          : {box.mr:.4f}")
    print(f"mAP@50         : {box.map50:.4f}")
    print(f"mAP@50-95      : {box.map:.4f}")

    print("\nEvaluation completed successfully.")
    print(f"Results saved under: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
