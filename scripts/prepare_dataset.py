from pathlib import Path
import random, shutil, xml.etree.ElementTree as ET
from collections import Counter
import argparse

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

def find_image(stem, roots):
    for root in roots:
        for ext in IMAGE_EXTS:
            p = root / f"{stem}{ext}"
            if p.exists():
                return p
        # case-insensitive fallback
        for p in root.glob("*"):
            if p.is_file() and p.stem.lower() == stem.lower() and p.suffix.lower() in IMAGE_EXTS:
                return p
    return None

def parse_voc(xml_path, class_to_id):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width, height = int(size.findtext("width")), int(size.findtext("height"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {xml_path}")
    rows = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in class_to_id:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin, ymin = float(box.findtext("xmin")), float(box.findtext("ymin"))
        xmax, ymax = float(box.findtext("xmax")), float(box.findtext("ymax"))
        xmin, xmax = max(0, min(xmin, width)), max(0, min(xmax, width))
        ymin, ymax = max(0, min(ymin, height)), max(0, min(ymax, height))
        bw, bh = xmax - xmin, ymax - ymin
        if bw <= 0 or bh <= 0:
            continue
        xc, yc = (xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height
        rows.append(f"{class_to_id[name]} {xc:.6f} {yc:.6f} {bw/width:.6f} {bh/height:.6f}")
    return width, height, rows

def main():
    ap = argparse.ArgumentParser(description="Convert NEU-DET Pascal VOC XML annotations to YOLO format and split.")
    ap.add_argument("--source", default="data/NEU-DET", help="Folder containing XML annotations and images")
    ap.add_argument("--output", default="data/neu_yolo", help="Output YOLO dataset folder")
    ap.add_argument("--train", type=float, default=0.72)
    ap.add_argument("--val", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise SystemExit("Require train > 0, val > 0, and train+val < 1.")

    source, output = Path(args.source), Path(args.output)
    if not source.exists():
        raise SystemExit(f"Source folder not found: {source}")
    xml_files = list(source.rglob("*.xml"))
    if not xml_files:
        raise SystemExit(f"No XML files found under {source}. Download the NEU-DET detection annotations, not classification-only images.")

    image_roots = [source] + [p for p in source.rglob("*") if p.is_dir()]
    class_to_id = {name: i for i, name in enumerate(CLASSES)}
    records, missing, failed = [], [], []
    for xml in xml_files:
        try:
            image = find_image(xml.stem, image_roots)
            if image is None:
                missing.append(xml.name)
                continue
            _, _, labels = parse_voc(xml, class_to_id)
            records.append((image, labels))
        except Exception as e:
            failed.append((xml.name, str(e)))

    random.Random(args.seed).shuffle(records)
    n = len(records)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    splits = {
        "train": records[:n_train],
        "val": records[n_train:n_train+n_val],
        "test": records[n_train+n_val:]
    }

    for split, items in splits.items():
        img_dir, label_dir = output / "images" / split, output / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for idx, (image, labels) in enumerate(items):
            # Keep original basename; add deterministic index if duplicate names occur.
            name = image.name
            if (img_dir / name).exists():
                name = f"{idx}_{name}"
            shutil.copy2(image, img_dir / name)
            (label_dir / f"{Path(name).stem}.txt").write_text("\n".join(labels), encoding="utf-8")

    yaml_text = (
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print("\nDATASET PREPARATION COMPLETE")
    print(f"Source XML files: {len(xml_files)}")
    print(f"Matched images: {n}")
    print(f"Missing images: {len(missing)}")
    print(f"Failed XML: {len(failed)}")
    for split, items in splits.items():
        print(f"{split}: {len(items)} images")
    print(f"YOLO dataset: {output.resolve()}")
    if missing:
        print("Missing image examples:", ", ".join(missing[:10]))
    if failed:
        print("Failed XML examples:", failed[:5])

if __name__ == "__main__":
    main()
