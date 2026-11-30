
from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Steel defect prediction using YOLO11n")

    parser.add_argument("--model", type=str, default="models/best.pt")
    parser.add_argument("--source", type=str, required=True,
                       help="Image, folder, or video path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--save_txt", action="store_true")
    parser.add_argument("--save_conf", action="store_true")
    parser.add_argument("--project", type=str, default="predictions")
    parser.add_argument("--name", type=str, default="steel_defect_results")

    args = parser.parse_args()

    model_path = Path(args.model)
    source_path = Path(args.source)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not source_path.exists():
        raise FileNotFoundError(f"Source not found: {source_path}")

    print("=" * 60)
    print("STEEL SURFACE DEFECT DETECTION")
    print("=" * 60)

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True
    )

    print("\nPrediction completed.")

    for result in results:
        if result.boxes is not None:
            print(f"\nImage: {result.path}")
            print(f"Detections: {len(result.boxes)}")

            for box in result.boxes:
                cls_id = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = model.names[cls_id]

                print(f"  {class_name}: {confidence:.3f}")

    print(f"\nSaved predictions to: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
