"""
Extract high-quality frames from sparring videos into the Images/ dataset folder.

Defaults are set for HEMA blade training:
  - Input : Raw_videos/   (all .mp4/.mov/.avi etc.)
  - Output: Images/        (continues numbering from last existing image)
  - Blur  : frames below --blur-threshold are skipped automatically
  - Val   : --val-dir saves the sharpest frames to a separate folder so
            blade_model_trainer.py can guarantee they land in validation

Usage examples:
    python video_frame_extractor.py
    python video_frame_extractor.py --every 5
    python video_frame_extractor.py --video Raw_videos/session1.mp4
    python video_frame_extractor.py --blur-threshold 80   (stricter blur filter)
    python video_frame_extractor.py --val-dir Images_val --val-every 30
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXTS   = ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.m4v", "*.webm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from videos into the Images/ training folder.")

    # input
    parser.add_argument("--video",     type=Path,
                        help="Single video file to process.")
    parser.add_argument("--video-dir", type=Path, default=Path("Iain Videos"),
                        help="Folder of videos to process (default: Iain Videos/).")

    # output
    parser.add_argument("--output", type=Path, default=Path("Images"),
                        help="Folder to save frames (default: Images/). "
                             "Numbering continues from the last existing image.")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="Also save the sharpest frames to this folder "
                             "so blade_model_trainer guarantees they land in validation. "
                             "Recommended: Images_val/")

    # frame selection
    parser.add_argument("--every",    type=int,   default=1,
                        help="Save every Nth frame (default: 1 = every frame). "
                             "Increase to reduce output, e.g. --every 5.")
    parser.add_argument("--interval", type=float,
                        help="Save a frame every N seconds (overrides --every).")
    parser.add_argument("--val-every", type=int, default=30,
                        help="Of the kept frames, copy every Nth to --val-dir "
                             "as a priority validation sample (default: 30).")
    parser.add_argument("--start",    type=float, default=0.0,
                        help="Start time in seconds.")
    parser.add_argument("--duration", type=float,
                        help="Duration in seconds to process.")

    # quality
    parser.add_argument("--blur-threshold", type=float, default=0.0,
                        help="Laplacian variance below this = blurry, skip the frame. "
                             "Default 0 = keep all frames.")
    parser.add_argument("--format",  choices=("jpg", "png"), default="jpg")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG quality 1-100 (default 95).")

    args = parser.parse_args()
    if not args.video and not (args.video_dir and args.video_dir.exists()):
        parser.error(
            f"No video source found. Pass --video or check that '{args.video_dir}' exists.")
    return args


def sharpness(img) -> float:
    """Laplacian variance - higher = sharper."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def next_number(output_dir: Path) -> int:
    """Find highest existing 5-digit numbered image and return next number."""
    highest = 0
    for p in output_dir.glob("*"):
        if p.suffix.lower() in ALLOWED_EXTS:
            try:
                n = int(p.stem)
                if n > highest:
                    highest = n
            except ValueError:
                pass
    return highest + 1


def save_frame(img, path: Path, fmt: str, quality: int) -> None:
    if fmt == "jpg":
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 2])


def process_video(
    video_path: Path,
    output_dir: Path,
    val_dir:    Path | None,
    stride:     int,
    val_every:  int,
    start_frame: int,
    end_frame:  int | None,
    fps:        float,
    fmt:        str,
    quality:    int,
    blur_threshold: float,
    counter:    list,         # mutable counter shared across videos [current_n]
) -> tuple[int, int]:
    """Returns (saved, skipped_blur)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  Cannot open {video_path}")
        return 0, 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n  {video_path.name}  {w}x{h}  {total} frames")

    end = min(end_frame, total) if end_frame else total
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx    = start_frame
    saved        = 0
    skipped_blur = 0
    val_count_local = 0

    while frame_idx < end:
        ret, frame = cap.read()
        if not ret:
            break
        if (frame_idx - start_frame) % stride == 0:
            # Blur filter
            if blur_threshold > 0 and sharpness(frame) < blur_threshold:
                skipped_blur += 1
            else:
                n    = counter[0]
                name = f"{n:05d}.{fmt}"
                save_frame(frame, output_dir / name, fmt, quality)

                # Copy to val_dir if requested
                if val_dir is not None and (saved % val_every == 0):
                    save_frame(frame, val_dir / name, fmt, quality)
                    val_count_local += 1

                counter[0] += 1
                saved       += 1
                if saved % 50 == 0:
                    print(f"    {saved} saved (next number: {counter[0]:05d}) ...")

        frame_idx += 1

    cap.release()
    if val_dir and val_count_local:
        print(f"    -> {val_count_local} frames also saved to {val_dir.name}/ (priority val)")
    return saved, skipped_blur


def expand_videos(video: Path | None, video_dir: Path | None) -> List[Path]:
    candidates: List[Path] = []
    seen: set[Path] = set()
    if video:
        candidates.append(video.resolve())
        seen.add(video.resolve())
    if video_dir and video_dir.exists():
        for ext in VIDEO_EXTS:
            for p in sorted(video_dir.glob(ext)):
                if p.resolve() not in seen:
                    candidates.append(p)
                    seen.add(p.resolve())
    return candidates


if __name__ == "__main__":
    args = parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.val_dir:
        args.val_dir.mkdir(parents=True, exist_ok=True)

    # Start numbering after the last existing image
    start_n = next_number(args.output)
    print(f"Images/ last number: {start_n - 1:05d}  - new frames start at {start_n:05d}")
    if args.blur_threshold > 0:
        print(f"Blur filter: skipping frames with Laplacian variance < {args.blur_threshold}")
    if args.val_dir:
        print(f"Priority val: every {args.val_every}th kept frame -> {args.val_dir}/")
    print()

    videos = expand_videos(args.video, args.video_dir)
    if not videos:
        raise FileNotFoundError(
            f"No videos found. Put .mp4/.mov files in {args.video_dir}/ "
            f"or pass --video path/to/file.mp4")

    counter      = [start_n]   # mutable so process_video can update it
    total_saved  = 0
    total_blur   = 0

    for video_path in videos:
        probe = cv2.VideoCapture(str(video_path))
        if not probe.isOpened():
            print(f"Cannot open {video_path} - skipping.")
            continue
        fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
        probe.release()

        stride = max(1, int(round(args.interval * fps))) if args.interval else max(1, args.every)
        start_frame = max(0, int(args.start * fps))
        end_frame   = (start_frame + int(args.duration * fps)) if args.duration else None

        saved, blurry = process_video(
            video_path   = video_path,
            output_dir   = args.output,
            val_dir      = args.val_dir,
            stride       = stride,
            val_every    = args.val_every,
            start_frame  = start_frame,
            end_frame    = end_frame,
            fps          = fps,
            fmt          = args.format,
            quality      = args.quality,
            blur_threshold = args.blur_threshold,
            counter      = counter,
        )
        print(f"  Saved: {saved}  Skipped (blurry): {blurry}")
        total_saved += saved
        total_blur  += blurry

    print(f"\nDone.")
    print(f"  Total saved : {total_saved} frames  ({args.output}/)")
    print(f"  Skipped     : {total_blur} blurry frames")
    print(f"  Number range: {start_n:05d} -> {counter[0]-1:05d}")
    if args.val_dir:
        val_count = sum(1 for _ in args.val_dir.glob(f"*.{args.format}"))
        print(f"  Priority val: {val_count} frames in {args.val_dir}/")
    print(f"\nNext step: label the new frames with blade_dataset_labeler.py")
