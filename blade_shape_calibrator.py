"""
Interactively capture a blade outline from a screenshot and store it as a
normalized shape in blade_calibration.json.

Workflow:
    python blade_shape_calibrator.py hema_screenshot_001.png
      1. Left click once on the grip (wrist end of the blade).
      2. Left click again on the tip.
      3. Continue left-clicking around the blade outline (clockwise or CCW).
         Use 'z' to undo the last outline point, 'r' to reset everything.
      4. Press 's' to save. The normalized outline lands in blade_calibration.json.
      5. Press 'q' to quit without saving.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

CALIBRATION_FILE = Path("blade_calibration.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture a blade outline to improve detection."
    )
    parser.add_argument("image", help="Screenshot or frame showing the full blade.")
    parser.add_argument(
        "--output",
        type=Path,
        default=CALIBRATION_FILE,
        help="Calibration JSON file to update (default: blade_calibration.json).",
    )
    return parser.parse_args()


def normalize_outline(
    grip: Tuple[int, int],
    tip: Tuple[int, int],
    points: List[Tuple[int, int]],
) -> List[List[float]]:
    axis = np.array(tip, dtype=np.float32) - np.array(grip, dtype=np.float32)
    length = float(np.linalg.norm(axis))
    if length < 1e-3:
        raise ValueError("Grip and tip too close together.")
    dir_vec = axis / length
    perp_vec = np.array([-dir_vec[1], dir_vec[0]], dtype=np.float32)
    outline = []
    for px, py in points:
        rel = np.array([px, py], dtype=np.float32) - np.array(grip, dtype=np.float32)
        nx = float(np.dot(rel, dir_vec) / length)
        ny = float(np.dot(rel, perp_vec) / length)
        nx = max(-0.2, min(1.2, nx))
        ny = max(-0.5, min(0.5, ny))
        outline.append([round(nx, 4), round(ny, 4)])
    return outline


def save_outline(
    outline: List[List[float]],
    output_path: Path,
) -> None:
    data = {}
    if output_path.exists():
        try:
            data = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"WARNING: {output_path} is not valid JSON, starting fresh.")
    data["shape_outline"] = outline
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    print(f"Saved {len(outline)} shape points to {output_path}")


def draw_state(
    frame,
    grip: Optional[Tuple[int, int]],
    tip: Optional[Tuple[int, int]],
    outline: List[Tuple[int, int]],
) -> None:
    display = frame.copy()
    if grip:
        cv2.circle(display, grip, 6, (0, 165, 255), -1)
        cv2.putText(display, "Grip", (grip[0] + 6, grip[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)
    if tip:
        cv2.circle(display, tip, 6, (0, 255, 0), -1)
        cv2.putText(display, "Tip", (tip[0] + 6, tip[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if grip and tip:
        cv2.line(display, grip, tip, (255, 255, 0), 1, cv2.LINE_AA)
    if len(outline) > 1:
        cv2.polylines(display, [np.array(outline, dtype=np.int32)], False,
                      (200, 150, 80), 2, cv2.LINE_AA)
    for idx, pt in enumerate(outline):
        cv2.circle(display, pt, 3, (200, 150, 80), -1)
        cv2.putText(display, f"{idx+1}", (pt[0] + 4, pt[1] - 4),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (200, 150, 80), 1, cv2.LINE_AA)
    info = [
        "Left click: grip -> tip -> outline points",
        "'z': undo point   'c': clear outline   'r': reset all",
        "'s': save outline   'q': quit",
    ]
    y = 24
    for line in info:
        cv2.putText(display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (230, 230, 230), 1, cv2.LINE_AA)
        y += 18
    cv2.imshow("Blade Shape Calibrator", display)


def main() -> int:
    args = parse_args()
    if not os.path.exists(args.image):
        print(f"ERROR: '{args.image}' not found.")
        return 1

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: Could not read '{args.image}'.")
        return 1

    grip: Optional[Tuple[int, int]] = None
    tip: Optional[Tuple[int, int]] = None
    outline: List[Tuple[int, int]] = []

    window = "Blade Shape Calibrator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, _flags, _param):
        nonlocal grip, tip, outline
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if grip is None:
            grip = (x, y)
            print(f"Grip set at {grip}")
        elif tip is None:
            tip = (x, y)
            print(f"Tip set at {tip}")
        else:
            outline.append((x, y))
            print(f"Added outline point #{len(outline)} at {(x, y)}")

    cv2.setMouseCallback(window, on_mouse)

    while True:
        draw_state(frame, grip, tip, outline)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        if key == ord("z") and outline:
            removed = outline.pop()
            print(f"Removed point {removed}")
        elif key == ord("c"):
            outline.clear()
            print("Cleared outline points")
        elif key == ord("r"):
            grip = None
            tip = None
            outline.clear()
            print("Reset grip, tip, and outline.")
        elif key == ord("s"):
            if grip is None or tip is None or len(outline) < 3:
                print("Need grip, tip, and at least 3 outline points before saving.")
                continue
            try:
                normalized = normalize_outline(grip, tip, outline)
            except ValueError as exc:
                print(f"Cannot save: {exc}")
                continue
            save_outline(normalized, args.output)
            print("Press 'q' to exit or keep refining and press 's' again.")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
