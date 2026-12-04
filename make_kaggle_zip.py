"""
Creates hema_dataset.zip with forward-slash paths so Kaggle can unzip it.
Only includes labeled image+label pairs - skips the ~13K unlabeled images.

Run from the project folder:
    python make_kaggle_zip.py
"""
import zipfile
from pathlib import Path

ROOT       = Path(__file__).parent
IMAGES_DIR = ROOT / "Images"
LABELS_DIR = ROOT / "blade_dataset" / "labels"
OUT        = ROOT / "hema_dataset.zip"
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp"}

if OUT.exists():
    OUT.unlink()
    print(f"Deleted old {OUT.name}")

# Build image index: stem -> path
image_map = {}
for p in IMAGES_DIR.rglob("*"):
    if p.suffix.lower() in IMG_EXTS:
        image_map[p.stem] = p

# Only zip labeled pairs
pairs = []
for lbl in sorted(LABELS_DIR.glob("*.txt")):
    img = image_map.get(lbl.stem)
    if img:
        pairs.append((img, lbl))

print(f"Found {len(pairs)} labeled pairs (out of {len(image_map)} total images)")

if not pairs:
    print("ERROR: No labeled pairs found. Check Images/ and blade_dataset/labels/ exist.")
    raise SystemExit(1)

count = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for img, lbl in pairs:
        zf.write(img, img.relative_to(ROOT).as_posix())
        zf.write(lbl, lbl.relative_to(ROOT).as_posix())
        count += 2
        if count % 200 == 0:
            print(f"  {count // 2} pairs added...")

print(f"\nDone - {len(pairs)} pairs ({count} files) -> {OUT.name}  "
      f"({OUT.stat().st_size / 1024 / 1024:.1f} MB)")
