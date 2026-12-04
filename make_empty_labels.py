"""
Create empty label files (negative examples) for all images in a folder
that don't already have a label.

Usage:
    python make_empty_labels.py                        # uses Images/ and blade_dataset/labels/
    python make_empty_labels.py --images Negatives/    # specific folder
    python make_empty_labels.py --limit 500            # cap at 500 new negatives
"""

import argparse
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGES_DIR = Path("Images")
LABELS_DIR = Path("blade_dataset") / "labels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=IMAGES_DIR)
    ap.add_argument("--labels", type=Path, default=LABELS_DIR)
    ap.add_argument("--limit",  type=int,  default=0,
                    help="Max number of empty labels to create (0 = no limit).")
    args = ap.parse_args()

    args.labels.mkdir(parents=True, exist_ok=True)

    existing = {p.stem.lower() for p in args.labels.glob("*.txt")}

    candidates = [
        p for p in sorted(args.images.glob("*"))
        if p.suffix.lower() in IMAGE_EXTS
        and p.stem.lower() not in existing
    ]

    if args.limit > 0:
        candidates = candidates[:args.limit]

    print(f"Creating {len(candidates)} empty label files in {args.labels}/")
    for p in candidates:
        (args.labels / f"{p.stem}.txt").write_text("", encoding="utf-8")

    print(f"Done.  {len(candidates)} negative examples added.")
    print("Re-run blade_model_trainer.py to include them in the next training run.")


if __name__ == "__main__":
    main()
