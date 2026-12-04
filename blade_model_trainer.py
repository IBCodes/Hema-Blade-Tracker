"""
Quick training harness for a YOLOv8-based blade detector.

This script looks at the YOLO-format labels emitted by blade_dataset_labeler,
mirrors the matching images into a train/val split, and launches a training run.

Usage example (from the project folder):
    python blade_model_trainer.py ^
        --images Images ^
        --labels blade_dataset/labels ^
        --workdir blade_detector_runs ^
        --epochs 150

    # Higher quality run with the larger dataset (recommended now):
    python blade_model_trainer.py --model yolov8s.pt --epochs 150 --imgsz 640

Key parameters for tighter bounding boxes:
    --box   Box regression loss weight (default 10.0, higher = tighter boxes)
    --dfl   Distribution focal loss weight (default 2.0, higher = sharper edges)

Requires: pip install ultralytics
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
DEFAULT_CLASS_NAMES = ["guard", "front_span", "mid_blade", "tip_top20", "pommel"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a quick YOLOv8 blade detector.")
    parser.add_argument("--images", type=Path, default=Path("Images"),
                        help="Folder containing original sparring frames.")
    parser.add_argument("--labels", type=Path, default=Path("blade_dataset/labels"),
                        help="Folder with YOLO txt files from the labeler.")
    parser.add_argument("--workdir", type=Path, default=Path("blade_detector_runs"),
                        help="Scratch directory for dataset splits and model artifacts.")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Fraction of samples to reserve for validation.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", type=str, default="yolov8s.pt",
                        help="Ultralytics checkpoint to start from. "
                             "yolov8s.pt (default) is more accurate than yolov8n.pt "
                             "and suits a dataset of 2000+ entries.")

    # box accuracy
    parser.add_argument("--box", type=float, default=10.0,
                        help="Box regression loss weight (YOLOv8 default=7.5). "
                             "Higher = model penalised more for imprecise boxes.")
    parser.add_argument("--dfl", type=float, default=2.0,
                        help="Distribution focal loss weight (YOLOv8 default=1.5). "
                             "Higher = sharper, tighter box edges.")
    parser.add_argument("--cls", type=float, default=0.5,
                        help="Classification loss weight (YOLOv8 default=0.5).")

    # augmentation
    parser.add_argument("--degrees", type=float, default=45.0,
                        help="Max rotation augmentation in degrees. "
                             "45° suits a dataset with blades from all directions.")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="Image scale augmentation range (±fraction). "
                             "Helps detect the blade at different distances.")
    parser.add_argument("--close-mosaic", type=int, default=15,
                        help="Disable mosaic augmentation for the last N epochs "
                             "so the model stabilises on clean images before saving.")

    # training schedule
    parser.add_argument("--patience", type=int, default=0,
                        help="Early-stopping patience in epochs (0 = disabled).")
    parser.add_argument("--optimizer", type=str, default="AdamW",
                        choices=["SGD", "Adam", "AdamW"],
                        help="Optimiser. AdamW converges more reliably on larger datasets.")
    parser.add_argument("--cos-lr", action="store_true", default=True,
                        help="Use cosine learning-rate schedule (smoother decay).")
    parser.add_argument("--max-det", type=int, default=20,
                        help="Max detections per image during NMS. 5 classes never "
                             "need more than ~20 - keeps NMS fast on CPU.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Dataloader worker processes. 0 = main thread only. "
                             "On Windows, multiprocessing stalls validation and "
                             "causes the NMS time-limit warning.")
    parser.add_argument("--cache", type=str, default="disk",
                        choices=["disk", "ram", "false"],
                        help="Cache preprocessed images. 'disk' saves decoded images "
                             "next to the dataset so each epoch skips re-reading and "
                             "re-decoding 2900+ files from scratch. Biggest single "
                             "speed-up on CPU with a large dataset.")
    parser.add_argument("--amp", action="store_true", default=False,
                        help="Automatic mixed precision. Leave OFF on CPU - it adds "
                             "overhead without benefit (AMP only helps on CUDA GPUs).")

    parser.add_argument("--class-names", nargs="*", default=None,
                        help="Override class names (order must match label IDs).")
    parser.add_argument("--preview", type=int, default=12,
                        help="Number of validation images to export predictions for.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--reuse-split", action="store_true",
                        help="Skip rebuilding the dataset split if it already exists.")
    return parser.parse_args()


def ensure_ultralytics():
    try:
        from ultralytics import YOLO  # type: ignore
        return YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run 'pip install ultralytics' inside your venv.")
        sys.exit(1)


def index_images(images_root: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for path in images_root.rglob("*"):
        if path.suffix.lower() in ALLOWED_EXTS:
            mapping[path.stem.lower()] = path
    return mapping


def collect_samples(labels_dir: Path, image_map: Dict[str, Path]) -> List[Tuple[Path, Path]]:
    samples: List[Tuple[Path, Path]] = []
    missing = 0
    for label_path in sorted(labels_dir.glob("*.txt")):
        key = label_path.stem.lower()
        img = image_map.get(key)
        if not img:
            missing += 1
            continue
        samples.append((img, label_path))
    if missing:
        print(f"Warning: {missing} label files had no matching image.")
    return samples


def split_samples(
    samples: Sequence[Tuple[Path, Path]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio))
    val = shuffled[:val_count]
    train = shuffled[val_count:] or shuffled[:1]
    return train, val


def mirror_split(
    split_pairs: Sequence[Tuple[Path, Path]],
    dest_root: Path,
) -> None:
    img_dir = dest_root / "images"
    lbl_dir = dest_root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for img_path, lbl_path in split_pairs:
        shutil.copy2(img_path, img_dir / img_path.name)
        target_lbl = lbl_dir / (img_path.stem + ".txt")
        shutil.copy2(lbl_path, target_lbl)


def write_data_yaml(
    path: Path,
    dataset_root: Path,
    class_names: Sequence[str],
) -> None:
    dataset_root = dataset_root.resolve()
    lines = [
        f"path: {dataset_root.as_posix()}",
        "train: train/images",
        "val: val/images",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(
    YOLO,
    weights: str,
    data_yaml: Path,
    workdir: Path,
    epochs: int,
    batch: int,
    imgsz: int,
    preview_images: Sequence[Path],
    box: float = 10.0,
    dfl: float = 2.0,
    cls: float = 0.5,
    degrees: float = 45.0,
    scale: float = 0.5,
    close_mosaic: int = 15,
    patience: int = 0,
    optimizer: str = "AdamW",
    cos_lr: bool = True,
    max_det: int = 20,
    workers: int = 0,
    cache: str = "disk",
    amp: bool = False,
) -> None:
    model = YOLO(weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=str(workdir / "training"),
        name="yolo_blade",
        exist_ok=True,
        # tighter boxes
        box=box,
        dfl=dfl,
        cls=cls,
        # augmentation
        degrees=degrees,
        scale=scale,
        close_mosaic=close_mosaic,
        # training schedule
        patience=patience,
        optimizer=optimizer,
        cos_lr=cos_lr,
        # CPU performance
        max_det=max_det,
        workers=workers,
        cache=cache,
        amp=amp,
    )
    print(f"Training complete. Best metrics dir: {results.save_dir}")
    model.val(data=str(data_yaml), imgsz=imgsz, split="val")
    if preview_images:
        preview_dir = workdir / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        model.predict(
            source=[str(p) for p in preview_images],
            imgsz=imgsz,
            save=True,
            project=str(preview_dir),
            name="val_samples",
            exist_ok=True,
        )
        print(f"Wrote preview detections to {preview_dir / 'val_samples'}")


def main() -> None:
    args = parse_args()
    YOLO = ensure_ultralytics()

    if not args.labels.exists():
        print(f"ERROR: labels folder '{args.labels}' not found.")
        sys.exit(1)
    if not args.images.exists():
        print(f"ERROR: images folder '{args.images}' not found.")
        sys.exit(1)

    class_names = args.class_names or DEFAULT_CLASS_NAMES
    args.workdir.mkdir(parents=True, exist_ok=True)
    split_root = args.workdir / "dataset_split"
    if split_root.exists() and not args.reuse_split:
        shutil.rmtree(split_root)

    image_map = index_images(args.images)
    samples = collect_samples(args.labels, image_map)
    if len(samples) < 5:
        print("Need at least 5 labeled frames to train. Add more labels and rerun.")
        sys.exit(1)

    train_pairs, val_pairs = split_samples(samples, args.val_ratio, args.seed)
    if not args.reuse_split or not split_root.exists():
        mirror_split(train_pairs, split_root / "train")
        mirror_split(val_pairs, split_root / "val")

    data_yaml = args.workdir / "blade_data.yaml"
    write_data_yaml(data_yaml, split_root, class_names)

    preview_imgs = [img for img, _ in val_pairs][: args.preview]

    print(f"\nDataset: {len(train_pairs)} train  /  {len(val_pairs)} val")
    print(f"Model:   {args.model}")
    print(f"Epochs:  {args.epochs}  (early-stop patience={args.patience})")
    print(f"Box loss weight={args.box}  DFL={args.dfl}  Cls={args.cls}")
    print(f"Augmentation: rotation±{args.degrees}°  scale±{args.scale*100:.0f}%  "
          f"close_mosaic={args.close_mosaic}")
    print(f"Optimizer: {args.optimizer}  cosine_lr={args.cos_lr}\n")

    run_training(
        YOLO=YOLO,
        weights=args.model,
        data_yaml=data_yaml,
        workdir=args.workdir,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        preview_images=preview_imgs,
        box=args.box,
        dfl=args.dfl,
        cls=args.cls,
        degrees=args.degrees,
        scale=args.scale,
        close_mosaic=args.close_mosaic,
        patience=args.patience,
        optimizer=args.optimizer,
        cos_lr=args.cos_lr,
        max_det=args.max_det,
        workers=args.workers,
        cache=args.cache,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
