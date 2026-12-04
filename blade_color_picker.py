"""
Quick HSV picker for sabre screenshots.

Usage:
    python blade_color_picker.py path/to/screenshot.png

Click along the blade; the console prints HSV values you can copy into
blade_calibration.json. Press Q to quit the preview window.
"""

import argparse
import os
import sys
from typing import Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect blade colours in HSV space."
    )
    parser.add_argument(
        "image",
        help="Path to the screenshot or frame grab to sample.",
    )
    return parser.parse_args()


def to_hsv(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    arr = np.uint8([[bgr]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)[0, 0]
    return tuple(int(v) for v in hsv.tolist())


def main() -> int:
    args = parse_args()
    if not os.path.exists(args.image):
        print(f"ERROR: '{args.image}' does not exist.")
        return 1

    img = cv2.imread(args.image)
    if img is None:
        print(f"ERROR: Could not read '{args.image}'.")
        return 1

    disp = img.copy()
    window = "HSV Picker"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print("Click on the blade. Press Q to quit.\n")

    def on_click(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        bgr = img[y, x].tolist()
        hsv = to_hsv(tuple(bgr))
        print(f"Pixel ({x}, {y})  BGR={bgr}  HSV={hsv}")
        cv2.circle(disp, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow(window, disp)

    cv2.setMouseCallback(window, on_click)
    while True:
        cv2.imshow(window, disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
