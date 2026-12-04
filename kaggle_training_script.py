# HEMA Blade Detector - Kaggle Training Script
#
# BEFORE RUNNING:
#   1. Notebook -> Add Data -> search "saber data set" (iainbowman) -> Add
#   2. Session options -> Accelerator -> GPU T4  (requires phone verification)
#   3. Session options -> Internet -> On         (needed for pip install)
#
# TO GET best.pt WHEN DONE:
#   Output tab (right side) -> best.pt -> download
#   DO NOT click "Save Version" - it reruns the whole notebook from scratch
#   and overwrites the model you just trained.
#
# SESSION LIMIT: Kaggle GPU sessions cut off after 9 hours (~30 hrs/week quota).
#   If your session times out mid-training, re-run this script - it will
#   automatically resume from the last saved checkpoint (saved every 5 epochs).

!pip install ultralytics -q

import os, shutil, random
import torch
from pathlib import Path
from ultralytics import YOLO
from IPython.display import FileLink

os.environ['WANDB_DISABLED'] = 'true'   # suppress wandb login noise

# 1. GPU check
print("=== Device ===")
if torch.cuda.is_available():
    print(f"GPU  : {torch.cuda.get_device_name(0)}")
    print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("WARNING: No GPU found - 300 epochs will take days on CPU.")
    print("Go to Session options -> Accelerator -> GPU T4, then restart.")
print()

# 2. Locate dataset (Kaggle auto-extracts zips)
# Searches /kaggle/input/ for Images/ regardless of dataset slug.
SRC_IMGS = next(
    (p for p in Path('/kaggle/input').rglob('Images') if p.is_dir()),
    None,
)
if SRC_IMGS is None:
    print("ERROR: Images/ not found. Contents of /kaggle/input:")
    for p in sorted(Path('/kaggle/input').rglob('*'))[:40]:
        print(" ", p)
    raise FileNotFoundError("Add your dataset via Notebook -> Add Data.")

SRC_LABELS = SRC_IMGS.parent / 'blade_dataset' / 'labels'
if not SRC_LABELS.exists():
    raise FileNotFoundError(
        f"blade_dataset/labels/ not found at {SRC_IMGS.parent}\n"
        "Rebuild the zip with make_kaggle_zip.py and re-upload.")

print(f"Images : {SRC_IMGS}  ({sum(1 for _ in SRC_IMGS.glob('*'))} files)")
print(f"Labels : {SRC_LABELS}  ({sum(1 for _ in SRC_LABELS.glob('*.txt'))} files)")

# 3. Collect matched pairs (all image extensions, not just .jpg)
EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
image_map = {p.stem.lower(): p
             for p in SRC_IMGS.rglob('*') if p.suffix.lower() in EXTS}

pairs, missing = [], 0
for lbl in sorted(SRC_LABELS.glob('*.txt')):
    img = image_map.get(lbl.stem.lower())
    if img:
        pairs.append((img, lbl))
    else:
        missing += 1

print(f"\nMatched pairs : {len(pairs)}")
if missing:
    print(f"Labels with no image (skipped): {missing}")
if len(pairs) < 5:
    raise RuntimeError("Too few pairs - check the zip was built with make_kaggle_zip.py.")

# 4. 85 / 15 train / val split
random.seed(1234)
random.shuffle(pairs)
val_count   = max(1, int(len(pairs) * 0.15))
val_pairs   = pairs[:val_count]
train_pairs = pairs[val_count:]
print(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}")

# 5. Mirror into YOLO folder structure
# Only copy if not already done (safe to re-run after session timeout).
DST = Path('/kaggle/working/dataset')
if not (DST / 'train' / 'images').exists():
    for split, split_pairs in [('train', train_pairs), ('val', val_pairs)]:
        (DST / split / 'images').mkdir(parents=True, exist_ok=True)
        (DST / split / 'labels').mkdir(parents=True, exist_ok=True)
        for i, (img, lbl) in enumerate(split_pairs, 1):
            shutil.copy2(img, DST / split / 'images' / img.name)
            shutil.copy2(lbl, DST / split / 'labels' / (img.stem + '.txt'))
            if i % 500 == 0:
                print(f"  {split}: {i}/{len(split_pairs)} copied...")
    print("Dataset mirrored.")
else:
    print("Dataset already mirrored - skipping copy.")

# 6. data.yaml
YAML = Path('/kaggle/working/hema.yaml')
YAML.write_text(
    f"path: {DST.as_posix()}\n"
    "train: train/images\n"
    "val:   val/images\n"
    "names:\n"
    "  0: guard\n"
    "  1: front_span\n"
    "  2: mid_blade\n"
    "  3: tip_top20\n",
    encoding='utf-8',
)
print(f"\ndata.yaml:\n{YAML.read_text()}")

# 7. Pick starting weights
# Priority: resume last.pt (timeout recovery) > blade_pretrained.pt (Option B
# pre-trained backbone) > plain yolov8s.pt (fresh start).
RUNS_DIR  = Path('/kaggle/working/runs/yolo_blade')
last_ckpt = RUNS_DIR / 'weights' / 'last.pt'
resume    = last_ckpt.exists()

pretrained = next(Path('/kaggle/input').rglob('blade_pretrained.pt'), None)

if resume:
    start_weights = str(last_ckpt)
    print(f"Resuming from timeout checkpoint: {last_ckpt}")
elif pretrained:
    start_weights = str(pretrained)
    print(f"Starting from pre-trained backbone: {pretrained}")
    print("  (freeze=10 will keep backbone weights, only train detection head)")
else:
    start_weights = 'yolov8s.pt'
    print("Starting fresh from yolov8s.pt")

# freeze=0: don't freeze - freeze=10 + lr0=0.01 causes EMA NaN/Inf which
# silently skips all checkpoint saves, leaving best.pt stuck at epoch 6.
# The pretrained backbone still helps via pretrained=True weight transfer.
freeze = 0

# lr0 when using pretrained backbone: lower rate avoids EMA instability that
# caused the previous run's checkpoints to all be skipped (best.pt = epoch 6).
lr0 = 0.001 if (pretrained and not resume) else 0.01

# 8. Train
# cache='disk': safer than 'ram' on Kaggle - cache='ram' + workers > 0 causes
#   DataLoader hangs. disk cache writes preprocessed images to /kaggle/working/
#   which is writable (unlike /kaggle/input/ which is read-only).
# device=0: force single GPU - dual T4 multi-GPU can cause CalledProcessError.
# save_period=5: save a checkpoint every 5 epochs so session timeout is recoverable.
# rect=True intentionally absent - causes train/inference bounding box mismatch.
model = YOLO(start_weights)
results = model.train(
    data         = str(YAML),
    epochs       = 300,
    imgsz        = 640,
    batch        = 32,        # GPU handles 32; CPU limit was 16
    device       = 0,         # single GPU - avoids multi-GPU issues on T4 x2
    freeze       = freeze,    # 0 - freeze caused EMA NaN bug, pretrained weights still transfer
    lr0          = lr0,       # 0.001 with pretrained backbone, 0.01 fresh start

    # Loss weights (YOLO defaults)
    # CourtSide tennis model hit 92% mAP with default weights - aggressive values
    # (box=10, dfl=2) caused EMA instability and didn't improve results on similar
    # thin fast-moving object detection tasks.
    box          = 7.5,
    dfl          = 1.5,
    cls          = 0.5,

    # Augmentation (tuned for fast-moving elongated objects)
    # degrees=45: blade points in all directions - full rotation range needed.
    # scale=0.5: blade appears at many distances, wide scale range helps.
    # shear=5.0: fast motion causes slight shear distortion in frames.
    # perspective=0.001: camera angle varies shot to shot.
    # mixup=0.15: blends images - helps model separate visually similar blade
    #   zones (guard/front_span/mid_blade look alike; mixup forces discrimination).
    # copy_paste=0.1: pastes extra blade instances into scenes - increases
    #   annotation density cheaply, similar to hockey stick SLDA augmentation.
    # hsv_v=0.6: high-speed video has variable exposure; wider brightness range.
    degrees      = 45,
    scale        = 0.5,
    shear        = 5.0,
    perspective  = 0.001,
    mixup        = 0.15,
    copy_paste   = 0.1,
    hsv_v        = 0.6,

    close_mosaic = 15,
    patience     = 0,         # run all 300 epochs - no early stop
    optimizer    = 'AdamW',
    cos_lr       = True,
    max_det      = 20,
    workers      = 2,
    cache        = False,     # disk cache uses ~14 GB - exceeds Kaggle working space
    amp          = True,      # mixed precision - GPU only
    save_period  = 5,         # checkpoint every 5 epochs for timeout recovery
    resume       = resume,    # pick up where session left off
    project      = '/kaggle/working/runs',
    name         = 'yolo_blade',
    exist_ok     = True,
)

# 9. Final validation report
model.val(data=str(YAML), imgsz=640, split='val')

# 10. Copy best.pt to output root for easy download
best_src = Path(results.save_dir) / 'weights' / 'best.pt'
best_dst = Path('/kaggle/working/best.pt')
shutil.copy2(best_src, best_dst)
print(f"\nbest.pt -> {best_dst}  ({best_dst.stat().st_size / 1024**2:.1f} MB)")
print("Download it from the Output tab on the right ↓")
display(FileLink(str(best_dst)))
