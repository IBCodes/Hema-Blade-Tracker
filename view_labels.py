"""
Interactive label viewer.

Loads images from Images/ and draws their YOLO boxes from blade_dataset/labels/.
Keyboard:
    n / space  = next image
    p / b      = previous image
    r          = random image
    q          = quit
    s          = save current frame as PNG to label_previews/

Usage:
    python view_labels.py                    # browse all labeled images
    python view_labels.py --stem 02523       # jump straight to one image
    python view_labels.py --unlabeled        # show unlabeled images only
    python view_labels.py --new              # show images labeled in last 24h
"""

from __future__ import annotations
import argparse, random, time
from pathlib import Path
import cv2

IMAGES_DIR  = Path("Images")
LABELS_DIR  = Path("blade_dataset/labels")
PREVIEW_DIR = Path("label_previews")

CLASS_COLORS = {
    0: (  0, 200, 255),  # guard/grip_box - orange
    1: (255, 120,   0),  # mid_box        - blue
    2: (180, 255,   0),  # front_span     - lime
    3: (  0, 255, 120),  # tip_top20      - green
    4: (255,  80, 200),  # pommel         - pink
}
CLASS_NAMES = {0:"guard", 1:"mid_box", 2:"front_span", 3:"tip_top20", 4:"pommel"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}


def load_image_list(args):
    all_images = sorted(p for p in IMAGES_DIR.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    labeled_stems = {p.stem for p in LABELS_DIR.glob("*.txt") if p.stat().st_size > 0}

    if args.unlabeled:
        return [p for p in all_images if p.stem not in labeled_stems]
    if args.new:
        cutoff = time.time() - 86400
        return [p for p in all_images
                if p.stem in labeled_stems
                and (LABELS_DIR / f"{p.stem}.txt").stat().st_mtime > cutoff]
    return [p for p in all_images if p.stem in labeled_stems]


def draw_labels(img, label_path):
    H, W = img.shape[:2]
    if not label_path.exists() or label_path.stat().st_size == 0:
        return
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        cx_n, cy_n, w_n, h_n = map(float, parts[1:])
        cx = cx_n * W; cy = cy_n * H
        bw = w_n * W;  bh = h_n * H
        x1 = int(cx - bw / 2); y1 = int(cy - bh / 2)
        x2 = int(cx + bw / 2); y2 = int(cy + bh / 2)
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = CLASS_NAMES.get(cls, str(cls))
        cv2.putText(img, label, (x1, max(y1 - 4, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def overlay_info(img, img_path, idx, total, has_label):
    H, W = img.shape[:2]
    status = "LABELED" if has_label else "UNLABELED"
    text = f"[{idx+1}/{total}]  {img_path.name}  ({status})  n=next  p=prev  r=random  s=save  q=quit"
    cv2.putText(img, text, (10, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem",      type=str, default=None)
    ap.add_argument("--unlabeled", action="store_true")
    ap.add_argument("--new",       action="store_true")
    args = ap.parse_args()

    images = load_image_list(args)
    if not images:
        print("No images found matching criteria.")
        return

    idx = 0
    if args.stem:
        for i, p in enumerate(images):
            if p.stem == args.stem:
                idx = i
                break

    window = "Label Viewer"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    labeled_stems = {p.stem for p in LABELS_DIR.glob("*.txt") if p.stat().st_size > 0}

    while True:
        img_path = images[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Cannot read {img_path}")
            idx = (idx + 1) % len(images)
            continue

        label_path = LABELS_DIR / f"{img_path.stem}.txt"
        draw_labels(img, label_path)
        has_label = img_path.stem in labeled_stems
        overlay_info(img, img_path, idx, len(images), has_label)
        cv2.imshow(window, img)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("n"), ord(" ")):
            idx = (idx + 1) % len(images)
        elif key in (ord("p"), ord("b")):
            idx = (idx - 1) % len(images)
        elif key == ord("r"):
            idx = random.randint(0, len(images) - 1)
        elif key == ord("s"):
            PREVIEW_DIR.mkdir(exist_ok=True)
            out = PREVIEW_DIR / f"{img_path.stem}_preview.jpg"
            cv2.imwrite(str(out), img)
            print(f"Saved {out}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
