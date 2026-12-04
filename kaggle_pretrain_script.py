# HEMA Blade Detector - Kaggle Pre-Training Script (Run 1 of 2)
#
# This teaches the model what blade shapes look like using the Roboflow datasets
# before fine-tuning on your specific 5-class labelled data.
#
# BEFORE RUNNING:
#   1. Run make_pretrain_zip.py locally -> creates hema_pretrain.zip
#   2. Upload hema_pretrain.zip to Kaggle as a new dataset called "hema-pretrain"
#   3. Add that dataset to this notebook via Notebook -> Add Data
#   4. Enable GPU T4 + Internet ON
#
# AFTER RUNNING:
#   Download pretrain_best.pt from the Output tab
#   Put it in models/ as  blade_pretrained.pt
#   Then run kaggle_training_script.py (Run 2)

!pip install ultralytics -q

import os, shutil, random
import torch
from pathlib import Path
from ultralytics import YOLO
from IPython.display import FileLink

os.environ['WANDB_DISABLED'] = 'true'

# GPU check
print("=== Device ===")
if torch.cuda.is_available():
    print(f"GPU  : {torch.cuda.get_device_name(0)}")
    print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("WARNING: No GPU - enable GPU T4 in Session options.")
print()

# Locate pre-training dataset
SRC = next(
    (p for p in Path('/kaggle/input').rglob('hema_pretrain.zip') if p.is_file()),
    None,
)
if SRC is None:
    # Try already-extracted folder
    SRC_DIR = next(
        (p for p in Path('/kaggle/input').rglob('data.yaml') if 'pretrain' in str(p).lower()),
        None,
    )
    if SRC_DIR is None:
        print("ERROR: hema_pretrain.zip not found. Contents of /kaggle/input:")
        for p in sorted(Path('/kaggle/input').rglob('*'))[:40]:
            print(" ", p)
        raise FileNotFoundError("Add hema-pretrain dataset via Notebook -> Add Data.")
else:
    import zipfile
    SRC_DIR_PATH = Path('/kaggle/working/pretrain_raw')
    SRC_DIR_PATH.mkdir(exist_ok=True)
    print(f"Extracting {SRC.name}...")
    with zipfile.ZipFile(SRC) as zf:
        zf.extractall(SRC_DIR_PATH)
    # Find data.yaml
    SRC_DIR = next(SRC_DIR_PATH.rglob('data.yaml'), None)

print(f"Dataset root: {SRC_DIR.parent}")

# Collect all blade-labelled pairs
root = SRC_DIR.parent
EXTS = {'.jpg', '.jpeg', '.png'}

image_map = {p.stem.lower(): p
             for p in root.rglob('*') if p.suffix.lower() in EXTS}

pairs = []
for lbl in sorted(root.rglob('*.txt')):
    if lbl.name == 'data.yaml':
        continue
    img = image_map.get(lbl.stem.lower())
    if img:
        pairs.append((img, lbl))

print(f"Blade pairs found: {len(pairs)}")
if len(pairs) < 5:
    raise RuntimeError("Too few pairs - check hema_pretrain.zip was built correctly.")

# 85/15 split
random.seed(1234)
random.shuffle(pairs)
val_count   = max(1, int(len(pairs) * 0.15))
val_pairs   = pairs[:val_count]
train_pairs = pairs[val_count:]
print(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}")

# Mirror into YOLO structure
DST = Path('/kaggle/working/pretrain_dataset')
if not (DST / 'train' / 'images').exists():
    for split, split_pairs in [('train', train_pairs), ('val', val_pairs)]:
        (DST / split / 'images').mkdir(parents=True, exist_ok=True)
        (DST / split / 'labels').mkdir(parents=True, exist_ok=True)
        for img, lbl in split_pairs:
            shutil.copy2(img, DST / split / 'images' / img.name)
            shutil.copy2(lbl, DST / split / 'labels' / (img.stem + '.txt'))
    print("Dataset mirrored.")
else:
    print("Dataset already mirrored.")

# data.yaml
YAML = Path('/kaggle/working/pretrain.yaml')
YAML.write_text(
    f"path: {DST.as_posix()}\n"
    "train: train/images\n"
    "val:   val/images\n"
    "nc: 1\n"
    "names:\n"
    "  0: blade\n",
    encoding='utf-8',
)
print(f"\ndata.yaml:\n{YAML.read_text()}")

# Pre-train
# Starting from Racket sport model if uploaded, otherwise plain yolov8s.
# The backbone learns blade/weapon shapes - detection head will be replaced in Run 2.
racket_model = next(Path('/kaggle/input').rglob('Racket sport model.pt'), None)
start_weights = str(racket_model) if racket_model else 'yolov8s.pt'
print(f"\nStarting weights: {start_weights}")

model = YOLO(start_weights)
results = model.train(
    data         = str(YAML),
    epochs       = 150,
    imgsz        = 640,
    batch        = 32,
    device       = 0,
    box          = 7.5,       # YOLO default - relaxed for general blade shapes
    dfl          = 1.5,
    cls          = 0.5,
    degrees      = 45,
    scale        = 0.5,
    close_mosaic = 10,
    patience     = 30,        # allow early stop - small dataset may converge fast
    optimizer    = 'AdamW',
    cos_lr       = True,
    max_det      = 10,
    workers      = 2,
    cache        = 'ram',     # small dataset fits easily in RAM
    amp          = True,
    save_period  = 10,
    project      = '/kaggle/working/pretrain_runs',
    name         = 'blade_pretrain',
    exist_ok     = True,
)

# Copy output
best_src = Path(results.save_dir) / 'weights' / 'best.pt'
best_dst = Path('/kaggle/working/pretrain_best.pt')
shutil.copy2(best_src, best_dst)
print(f"\npretrain_best.pt -> {best_dst}  ({best_dst.stat().st_size / 1024**2:.1f} MB)")
print("\nNext steps:")
print("  1. Download pretrain_best.pt from the Output tab")
print("  2. Put it in your models/ folder as  blade_pretrained.pt")
print("  3. Run kaggle_training_script.py (Run 2) - it picks it up automatically")
display(FileLink(str(best_dst)))
