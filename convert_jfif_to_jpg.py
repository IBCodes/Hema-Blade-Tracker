"""
Rename every .jfif image in a folder to .jpg without re-encoding.

Usage:
    python convert_jfif_to_jpg.py
    python convert_jfif_to_jpg.py --folder path/to/Images
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_FOLDER = Path(__file__).parent / "Images"


def convert_folder(folder: Path, overwrite: bool = False) -> None:
    folder = folder.expanduser()
    if not folder.exists():
        print(f"Folder '{folder}' does not exist.")
        return

    jfif_files = sorted(folder.glob("*.jfif"))
    jfif_files += sorted(folder.glob("*.JFIF"))

    if not jfif_files:
        print(f"No .jfif files found in {folder}")
        return

    for jfif_path in jfif_files:
        jpg_path = jfif_path.with_suffix(".jpg")
        if jpg_path.exists() and not overwrite:
            print(f"Skipping {jfif_path.name} (target {jpg_path.name} already exists)")
            continue
        try:
            jfif_path.rename(jpg_path)
            print(f"Renamed {jfif_path.name} -> {jpg_path.name}")
        except Exception as exc:
            print(f"Failed to rename {jfif_path}: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Rename .jfif images to .jpg in-place.")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER,
                        help=f"Folder to scan (default: {DEFAULT_FOLDER})")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing .jpg files if they already exist.")
    args = parser.parse_args()
    convert_folder(args.folder, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
