"""
Extracts frames from 'Iain Videos/' and inserts them at your current
labeller position in Images/, shifting existing unlabelled images up to
make room.

Run once - it reads the labeller state automatically.

    python insert_personal_frames.py
    python insert_personal_frames.py --every 1   (default - every frame)
    python insert_personal_frames.py --dry-run   (preview without changing anything)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2

IMAGES_DIR   = Path("Images")
VIDEO_DIR    = Path("Iain Videos")
LABELS_DIR   = Path("blade_dataset/labels")
STATE_FILE   = IMAGES_DIR / ".blade_labeler_state.json"
VIDEO_EXTS   = ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.m4v", "*.webm")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every",   type=int, default=1,
                    help="Save every Nth frame (default 1 = every frame).")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what would happen without changing any files.")
    return ap.parse_args()


def read_current_position() -> int:
    """Return the number of the image the labeller is currently on."""
    if not STATE_FILE.exists():
        raise FileNotFoundError(
            f"Labeller state not found at {STATE_FILE}. "
            "Run blade_dataset_labeler.py at least once first.")
    state = json.loads(STATE_FILE.read_text())
    name  = state.get("current", "")
    try:
        return int(Path(name).stem)
    except ValueError:
        raise ValueError(f"Cannot parse position from state: {state}")


def extract_to_temp(video_dir: Path, every: int, quality: int) -> list[Path]:
    """Extract all frames from all videos to a temp dir. Returns sorted list."""
    tmp = Path(tempfile.mkdtemp(prefix="hema_insert_"))
    print(f"Extracting frames to temp dir: {tmp}")
    count = 0
    videos = []
    for ext in VIDEO_EXTS:
        videos.extend(sorted(video_dir.glob(ext)))

    if not videos:
        shutil.rmtree(tmp)
        raise FileNotFoundError(f"No videos found in {video_dir}/")

    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"  WARNING: Cannot open {vp.name}, skipping.")
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        print(f"  {vp.name}  ({total} frames)")
        fidx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fidx % every == 0:
                out = tmp / f"tmp_{count:06d}.jpg"
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                count += 1
            fidx += 1
        cap.release()

    frames = sorted(tmp.glob("tmp_*.jpg"))
    print(f"  Extracted {len(frames)} frames total")
    return frames


def shift_images_up(insert_at: int, shift_by: int, dry_run: bool) -> None:
    """
    Rename Images/INSERT_AT.jpg ... Images/LAST.jpg upward by shift_by.
    Works in reverse order so higher numbers don't overwrite lower ones.
    Also renames any label files (shouldn't exist for unlabelled images,
    but handles it safely just in case).
    """
    # Collect all images at or above insert_at
    to_shift = []
    for p in IMAGES_DIR.glob("*.jpg"):
        try:
            n = int(p.stem)
            if n >= insert_at:
                to_shift.append((n, p))
        except ValueError:
            pass

    to_shift.sort(key=lambda x: x[0], reverse=True)   # highest first
    print(f"\nShifting {len(to_shift)} existing images up by {shift_by} ...")

    for n, p in to_shift:
        new_name = IMAGES_DIR / f"{n + shift_by:05d}.jpg"
        if not dry_run:
            p.rename(new_name)
        # Shift label file if it exists
        lbl = LABELS_DIR / f"{p.stem}.txt"
        if lbl.exists():
            new_lbl = LABELS_DIR / f"{n + shift_by:05d}.txt"
            if not dry_run:
                lbl.rename(new_lbl)
            else:
                print(f"  [dry] would rename label {lbl.name} -> {new_lbl.name}")

    if dry_run:
        print(f"  [dry] would shift {len(to_shift)} images")


def insert_frames(frames: list[Path], insert_at: int, dry_run: bool) -> None:
    """Copy extracted temp frames into Images/ starting at insert_at."""
    print(f"\nInserting {len(frames)} personal frames starting at {insert_at:05d} ...")
    for i, src in enumerate(frames):
        dst = IMAGES_DIR / f"{insert_at + i:05d}.jpg"
        if not dry_run:
            shutil.copy2(src, dst)
    if dry_run:
        print(f"  [dry] would insert frames {insert_at:05d} -> {insert_at + len(frames) - 1:05d}")


def update_state(insert_at: int, dry_run: bool) -> None:
    """State file already points to insert_at - no change needed."""
    print(f"\nLabeller state unchanged - still points to {insert_at:05d}.jpg")
    print("Your next label session will start on your personal footage.")


def cleanup_temp(frames: list[Path]) -> None:
    if frames:
        tmp = frames[0].parent
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    args = parse_args()

    insert_at = read_current_position()
    print(f"Labeller current position : {insert_at:05d}.jpg")
    print(f"Video source              : {VIDEO_DIR}/")
    print(f"Frame interval            : every {args.every} frame(s)")
    if args.dry_run:
        print("DRY RUN - no files will be changed\n")

    # Step 1: extract to temp
    frames = extract_to_temp(VIDEO_DIR, args.every, args.quality)
    if not frames:
        print("No frames extracted - nothing to do.")
        return

    n = len(frames)
    print(f"\nWill insert {n} frames at position {insert_at:05d}")
    print(f"Existing images {insert_at:05d}+ will shift up to "
          f"{insert_at + n:05d}+")

    if not args.dry_run:
        confirm = input("\nProceed? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Cancelled.")
            cleanup_temp(frames)
            return

    # Step 2: shift existing unlabelled images up
    shift_images_up(insert_at, n, args.dry_run)

    # Step 3: copy extracted frames into the gap
    insert_frames(frames, insert_at, args.dry_run)

    # Step 4: state file already correct
    update_state(insert_at, args.dry_run)

    # Step 5: clean up temp
    cleanup_temp(frames)

    if not args.dry_run:
        print(f"\nDone. Open blade_dataset_labeler.py - "
              f"your personal footage starts immediately.")
    else:
        print(f"\n[dry run complete - run without --dry-run to apply]")


if __name__ == "__main__":
    main()
