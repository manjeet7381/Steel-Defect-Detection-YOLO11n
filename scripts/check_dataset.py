from pathlib import Path
import argparse
from collections import Counter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/neu_yolo")
    args = ap.parse_args()
    root = Path(args.root)
    total = 0
    for split in ("train", "val", "test"):
        images = list((root/"images"/split).glob("*"))
        images = [p for p in images if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}]
        labels_dir = root/"labels"/split
        missing = [p.name for p in images if not (labels_dir/f"{p.stem}.txt").exists()]
        empty = [p.name for p in images if (labels_dir/f"{p.stem}.txt").exists() and not (labels_dir/f"{p.stem}.txt").read_text().strip()]
        print(f"{split}: images={len(images)}, missing_labels={len(missing)}, empty_labels={len(empty)}")
        total += len(images)
    print("Total images:", total)
    print("YAML exists:", (root/"data.yaml").exists())
if __name__ == "__main__":
    main()
