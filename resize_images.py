"""
Resizes all images in the Images/ folder to a max dimension of 1280px,
keeping aspect ratio. Overwrites in place (keeps originals in Images_original/
as a backup first).

YOLO trains at 640px - anything above 1280px is wasted disk space and
slows down every epoch on CPU.

Usage:
    python resize_images.py
    python resize_images.py --max-size 1280   # default
    python resize_images.py --max-size 960    # more aggressive
"""

import argparse
import shutil
from pathlib import Path

import cv2

IMAGES_DIR    = Path("Images")
BACKUP_DIR    = Path("Images_original")
ALLOWED_EXTS  = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-size", type=int, default=1280,
                    help="Max width or height in pixels (default 1280).")
    ap.add_argument("--no-backup", action="store_true",
                    help="Skip backing up originals (faster but irreversible).")
    ap.add_argument("--quality", type=int, default=92,
                    help="JPEG quality 1-100 (default 92).")
    return ap.parse_args()


def main():
    args = parse_args()

    if not IMAGES_DIR.exists():
        print(f"ERROR: {IMAGES_DIR} not found.")
        return

    images = [p for p in IMAGES_DIR.rglob("*") if p.suffix.lower() in ALLOWED_EXTS]
    print(f"Found {len(images)} images in {IMAGES_DIR}/")

    if not args.no_backup:
        if BACKUP_DIR.exists():
            print(f"Backup folder {BACKUP_DIR}/ already exists - skipping backup.")
        else:
            print(f"Backing up originals to {BACKUP_DIR}/ ...")
            shutil.copytree(IMAGES_DIR, BACKUP_DIR)
            print("  Backup done.")

    resized = skipped = 0
    total_before = total_after = 0

    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  WARNING: could not read {img_path.name}, skipping.")
            continue

        h, w = img.shape[:2]
        total_before += img_path.stat().st_size

        if max(h, w) <= args.max_size:
            skipped += 1
            total_after += img_path.stat().st_size
            continue

        # Scale down keeping aspect ratio
        if w >= h:
            new_w = args.max_size
            new_h = int(h * args.max_size / w)
        else:
            new_h = args.max_size
            new_w = int(w * args.max_size / h)

        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        ext = img_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            cv2.imwrite(str(img_path), img_resized,
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        else:
            cv2.imwrite(str(img_path), img_resized)

        total_after += img_path.stat().st_size
        resized += 1

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(images)} processed...")

    before_mb = total_before / 1024 / 1024
    after_mb  = total_after  / 1024 / 1024
    print(f"\nDone.")
    print(f"  Resized : {resized}")
    print(f"  Already small enough: {skipped}")
    print(f"  Size before : {before_mb:.0f} MB")
    print(f"  Size after  : {after_mb:.0f} MB")
    print(f"  Saving      : {before_mb - after_mb:.0f} MB  "
          f"({(1 - after_mb/before_mb)*100:.0f}% smaller)")
    if not args.no_backup:
        print(f"\n  Originals kept in {BACKUP_DIR}/")
        print(f"  Delete that folder once you're happy with the results.")


if __name__ == "__main__":
    main()
