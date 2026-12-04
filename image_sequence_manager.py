"""
Image sequence manager: rename incoming sparring frames to 1,2,3,...
and provide a simple viewer that cycles through them.

Usage:
    python image_sequence_manager.py --folder images

Controls while viewing:
    n / space  : next image
    p / b      : previous image
    d          : delete current image
    r          : re-run renaming + reload list
    q / Esc    : quit
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Sequence

import cv2

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def discover_images(folder: Path) -> List[Path]:
    files = []
    for entry in folder.iterdir():
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS:
            files.append(entry)
    return sorted(files, key=lambda p: p.stat().st_mtime)


def sequential_names(count: int, suffix: str) -> Sequence[str]:
    width = max(2, len(str(count)))
    for idx in range(1, count + 1):
        yield f"{idx:0{width}d}{suffix}"


def rename_images(folder: Path) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    images = discover_images(folder)
    if not images:
        print(f"No images found in {folder}")
        return []

    # Two-step rename to avoid collisions: temp name -> final name
    temp_paths = []
    for idx, path in enumerate(images):
        original_suffix = path.suffix.lower() or ".png"
        temp_path = path.with_name(f"__tmp_{idx}{original_suffix}")
        path.rename(temp_path)
        temp_paths.append((temp_path, original_suffix))

    renamed = []
    width = max(2, len(str(len(temp_paths))))
    for idx, (temp_path, suffix) in enumerate(temp_paths, 1):
        final_name = f"{idx:0{width}d}{suffix}"
        final_path = folder / final_name
        temp_path.rename(final_path)
        renamed.append(final_path)
        print(f"{temp_path.name} -> {final_name}")
    return renamed


def show_sequence(images: List[Path], folder: Path) -> None:
    if not images:
        print("No images to display.")
        return

    idx = 0
    cv2.namedWindow("Image Sequence", cv2.WINDOW_NORMAL)
    while True:
        img = cv2.imread(str(images[idx]))
        if img is None:
            print(f"Failed to load {images[idx]}")
        else:
            display = img.copy()
            header = f"{images[idx].name} [{idx+1}/{len(images)}]"
            cv2.putText(display, header, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            instructions = [
                "n/space: next   p/b: prev",
                "d: delete image   r: rename+reload",
                "q/Esc: quit",
            ]
            y = 60
            for line in instructions:
                cv2.putText(display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (230, 230, 230), 1, cv2.LINE_AA)
                y += 22
            cv2.imshow("Image Sequence", display)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord('n'), ord(' ')):
            idx = (idx + 1) % len(images)
        elif key in (ord('p'), ord('b')):
            idx = (idx - 1) % len(images)
        elif key == ord('r'):
            print("Re-running rename and reload...")
            images[:] = rename_images(folder)
            idx = 0
        elif key == ord('d'):
            victim = images[idx]
            try:
                victim.unlink()
                print(f"Deleted {victim.name}")
            except Exception as exc:
                print(f"Failed to delete {victim}: {exc}")
            images.pop(idx)
            if not images:
                print("No images remaining.")
                break
            idx = idx % len(images)
        elif key == ord('1'):
            idx = 0
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Rename and view sparring frames sequentially.")
    parser.add_argument("--folder", type=Path, default=Path("images"),
                        help="Folder containing source images (default: ./images)")
    parser.add_argument("--rename-only", action="store_true",
                        help="Just rename files, don't open viewer.")
    args = parser.parse_args()

    folder = args.folder
    renamed = rename_images(folder)
    if not args.rename_only:
        show_sequence(renamed or discover_images(folder), folder)


if __name__ == "__main__":
    main()
