
from ultralytics import YOLO
import torch
from pathlib import Path

DATA = Path("data/neu_yolo/data.yaml")

if not DATA.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA}")

device = 0 if torch.cuda.is_available() else "cpu"

print("Starting YOLO11n steel defect training")
print("Device:", device)

model = YOLO(r"yolo11n.pt")

results = model.train(
    data=str(DATA),
    epochs=100,
    imgsz=640,
    batch=16,
    device=device,
    workers=0,
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,
    cos_lr=True,
    patience=20,
    seed=42,
    project="runs/steel_defect",
    name="yolo11n_neu",
    pretrained=True,
    amp=True,
    plots=True,
    save=True,
    verbose=True
)

print("Training completed.")
print("Best weights: runs/steel_defect/yolo11n_neu/weights/best.pt")
