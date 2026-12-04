"""
Retroactively add estimated pommel bounding boxes (class 4) to existing
label files, using the saved polygon JSON files to reconstruct blade direction.

The pommel position is estimated by projecting backwards from the grip_box
centre along the blade axis by roughly 28% of the blade length - typical
handle length for a sabre/longsword.

Usage:
    python add_pommel_labels.py                     # dry run - prints what it would do
    python add_pommel_labels.py --write             # actually updates label files
    python add_pommel_labels.py --handle-ratio 0.3  # adjust handle length estimate
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

POLYGONS_DIR = Path("blade_dataset/polygons")
LABELS_DIR   = Path("blade_dataset/labels")
POMMEL_CLASS = 4          # new class ID
DEFAULT_HANDLE_RATIO = 0.28   # pommel ~ 28% of blade length behind guard
BOX_RADIUS_RATIO     = 0.06   # pommel box half-size ~ 6% of blade length


def estimate_pommel(grip_centre, tip_centre, handle_ratio, box_radius):
    """
    Project backwards from guard along blade axis to estimate pommel centre.
    Returns (pommel_cx, pommel_cy, half_size) in absolute pixels.
    """
    gx, gy = grip_centre
    tx, ty = tip_centre
    dx, dy = tx - gx, ty - gy
    blade_len = math.hypot(dx, dy)
    if blade_len < 1:
        return None
    # Unit vector pointing from tip toward guard (i.e. toward pommel)
    ux, uy = -dx / blade_len, -dy / blade_len
    handle_px = blade_len * handle_ratio
    px = gx + ux * handle_px
    py = gy + uy * handle_px
    half = max(12, blade_len * box_radius)
    return px, py, half


def bbox_to_yolo(cx, cy, half, img_w, img_h):
    x_c = cx / img_w
    y_c = cy / img_h
    w   = (half * 2) / img_w
    h   = (half * 2) / img_h
    return x_c, y_c, w, h


def process(polygons_dir, labels_dir, handle_ratio, box_radius, write, img_dir=None):
    poly_files = sorted(polygons_dir.glob("*.json"))
    print(f"Polygon files found: {len(poly_files)}")

    updated = 0
    skipped = 0
    already = 0

    for pf in poly_files:
        stem = pf.stem  # e.g. "00001"
        label_path = labels_dir / f"{stem}.txt"
        if not label_path.exists():
            skipped += 1
            continue

        # Check if pommel already in label
        existing = label_path.read_text(encoding="utf-8").strip().splitlines()
        if any(line.startswith(f"{POMMEL_CLASS} ") for line in existing):
            already += 1
            continue

        polys = json.loads(pf.read_text(encoding="utf-8"))

        grip_centre = None
        tip_centre  = None
        img_w = img_h = None

        for seg in polys:
            cx, cy = seg["center"]
            if seg["name"] in ("grip_box", "guard"):
                grip_centre = (cx, cy)
            elif seg["name"] in ("tip_top20", "tip"):
                tip_centre = (cx, cy)

        if grip_centre is None or tip_centre is None:
            skipped += 1
            continue

        # Infer image size from normalised label coordinates
        # Use the first label line: class x_c y_c w h (all normalised)
        # grip_box label is class 0 - find its line and back-calculate image size
        if not existing:
            skipped += 1
            continue

        # Find the grip_box label (class 0) to back-calculate image size
        img_w = img_h = None
        for line in existing:
            parts = line.split()
            if len(parts) == 5 and parts[0] == "0":
                # x_c_norm, y_c_norm, w_norm, h_norm
                xc_n = float(parts[1])
                yc_n = float(parts[2])
                w_n  = float(parts[3])
                h_n  = float(parts[4])
                # grip_centre_abs = (grip_centre[0], grip_centre[1]) from polygon
                # xc_n = grip_cx_abs / img_w  ->  img_w = grip_cx_abs / xc_n
                if xc_n > 0 and yc_n > 0:
                    img_w = grip_centre[0] / xc_n
                    img_h = grip_centre[1] / yc_n
                break

        if img_w is None or img_w < 10:
            skipped += 1
            continue

        result = estimate_pommel(grip_centre, tip_centre, handle_ratio, box_radius)
        if result is None:
            skipped += 1
            continue

        px, py, half = result
        xc_n, yc_n, wn, hn = bbox_to_yolo(px, py, half, img_w, img_h)

        # Clamp to image bounds
        if not (0.0 < xc_n < 1.0 and 0.0 < yc_n < 1.0):
            skipped += 1
            continue

        new_line = f"{POMMEL_CLASS} {xc_n:.6f} {yc_n:.6f} {wn:.6f} {hn:.6f}"

        if write:
            with label_path.open("a", encoding="utf-8") as f:
                f.write("\n" + new_line)
            updated += 1
        else:
            if updated < 5:
                print(f"  {stem}: pommel at ({px:.0f},{py:.0f}) -> {new_line}")
            updated += 1

    print(f"\nResults:")
    print(f"  Would update / updated : {updated}")
    print(f"  Already had pommel     : {already}")
    print(f"  Skipped (no data)      : {skipped}")
    if not write:
        print(f"\nDry run complete. Run with --write to apply changes.")
    else:
        print(f"\nDone. {updated} label files now have a class-{POMMEL_CLASS} pommel box.")
        print(f"Remember to add 'pommel' as class {POMMEL_CLASS} in blade_data.yaml and retrain.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--polygons",     type=Path, default=POLYGONS_DIR)
    ap.add_argument("--labels",       type=Path, default=LABELS_DIR)
    ap.add_argument("--write",        action="store_true",
                    help="Actually write the pommel lines. Without this, just previews.")
    ap.add_argument("--handle-ratio", type=float, default=DEFAULT_HANDLE_RATIO,
                    help="Handle length as fraction of blade length (default 0.28).")
    ap.add_argument("--box-radius",   type=float, default=BOX_RADIUS_RATIO,
                    help="Pommel box half-size as fraction of blade length (default 0.06).")
    args = ap.parse_args()

    process(args.polygons, args.labels, args.handle_ratio, args.box_radius, args.write)


if __name__ == "__main__":
    main()
