"""
Speed-labeler for HEMA blade dataset.

Runs the trained YOLO model on every unlabeled frame in Images/ and
presents predictions for rapid accept/reject/correct.  Frames are
sorted highest-confidence-first so the easy ones come first.

Output goes to  blade_dataset/labels/  so the trainer picks it up
automatically on the next run.

Usage:
    python blade_speed_labeler.py
    python blade_speed_labeler.py --conf 0.4          # lower threshold
    python blade_speed_labeler.py --auto-accept 0.75  # auto-save above 0.75

Controls:
    A / Enter  - Accept: save predictions as-is
    E          - Empty: save an empty label (negative example, no blade)
    N          - Skip: move to next without saving
    B          - Back: return to previous frame
    1-4        - Select class for drawing  (1=guard 2=front_span 3=mid_blade 4=tip_top20)
    Left-drag  - Draw a new box for the selected class
    Right-click- Delete the nearest box
    Z          - Undo last drawn/deleted box
    C          - Clear all boxes on this frame
    D          - Delete all & mark as empty (quick reject)
    Q          - Quit (progress is saved automatically)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed.  pip install ultralytics")
    sys.exit(1)

CLASSES = ["guard", "front_span", "mid_blade", "tip_top20"]
COLOURS = [
    (0,   160, 255),   # guard      - orange  (crossguard / horseshoe / knucklebow)
    (100, 200, 255),   # front_span - light blue (forte zone, same use as mid_blade)
    (0,   230, 160),   # mid_blade  - green   (middle of blade)
    (80,  220, 255),   # tip_top20  - cyan    (final 20% - thrust/cut tip)
]
# Note: front_span (1) and mid_blade (2) both represent the middle/forte zone.
# Label either one for any mid-blade region - the detector treats them identically.

MODELS_DIR   = Path(__file__).parent / "models"
DEFAULT_MODEL = MODELS_DIR / "blade_detector.pt"
FALLBACK_MODEL = (
    Path(__file__).parent
    / "runs" / "detect" / "blade_detector_runs"
    / "training" / "yolo_blade" / "weights" / "best.pt"
)
IMAGES_DIR   = Path("Images")
LABELS_DIR   = Path("blade_dataset") / "labels"
STATE_FILE   = Path(".blade_speed_labeler_state.json")
IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".bmp"}


class DrawState:
    def __init__(self):
        self.boxes: list[dict] = []
        self.undo_stack: list[list[dict]] = []
        self.selected_cls: int = 0
        self.drawing: bool = False
        self.drag_start = None
        self.drag_cur = None


_st = DrawState()


def _mouse(event, x, y, flags, param):
    s: DrawState = param

    if event == cv2.EVENT_LBUTTONDOWN:
        s.drawing = True
        s.drag_start = (x, y)
        s.drag_cur = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and s.drawing:
        s.drag_cur = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and s.drawing:
        s.drawing = False
        if s.drag_start and s.drag_cur:
            x1 = min(s.drag_start[0], s.drag_cur[0])
            y1 = min(s.drag_start[1], s.drag_cur[1])
            x2 = max(s.drag_start[0], s.drag_cur[0])
            y2 = max(s.drag_start[1], s.drag_cur[1])
            if (x2 - x1) > 4 and (y2 - y1) > 4:
                s.undo_stack.append([dict(b) for b in s.boxes])
                s.boxes.append({"cls": s.selected_cls, "bbox": [x1, y1, x2, y2]})
        s.drag_start = s.drag_cur = None

    elif event == cv2.EVENT_RBUTTONDOWN:
        best_i, best_d = None, 120.0
        for i, b in enumerate(s.boxes):
            bx1, by1, bx2, by2 = b["bbox"]
            d = math.hypot((bx1 + bx2) / 2 - x, (by1 + by2) / 2 - y)
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            s.undo_stack.append([dict(b) for b in s.boxes])
            s.boxes.pop(best_i)


def _render(frame, s: DrawState, status: str, conf_text: str) -> cv2.UMat:
    vis = frame.copy()
    h, w = vis.shape[:2]

    cv2.rectangle(vis, (0, 0), (w, 48), (14, 14, 18), -1)
    cv2.putText(vis,
                "A/Enter=Accept  E=Empty(neg)  N=Skip  B=Back  "
                "1-4=Class  Drag=Draw  RClick=Del  Z=Undo  C=Clear  D=Reject  Q=Quit",
                (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(vis, status,
                (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 200, 150), 1, cv2.LINE_AA)
    cv2.putText(vis, conf_text,
                (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 120), 1, cv2.LINE_AA)

    strip_h = 28
    cv2.rectangle(vis, (0, h - strip_h), (w, h), (14, 14, 18), -1)
    for i, name in enumerate(CLASSES):
        col = COLOURS[i]
        bx = 10 + i * 180
        if i == s.selected_cls:
            cv2.rectangle(vis, (bx - 4, h - strip_h + 2), (bx + 168, h - 4), col, -1)
            tc = (10, 10, 10)
        else:
            tc = col
        cv2.putText(vis, f"[{i+1}] {name}", (bx, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, tc, 1, cv2.LINE_AA)

    for b in s.boxes:
        col = COLOURS[b["cls"]] if b["cls"] < len(COLOURS) else (200, 200, 200)
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        label = CLASSES[b["cls"]] if b["cls"] < len(CLASSES) else f"cls{b['cls']}"
        if "conf" in b:
            label += f" {b['conf']:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    if s.drawing and s.drag_start and s.drag_cur:
        cv2.rectangle(vis, s.drag_start, s.drag_cur, COLOURS[s.selected_cls], 1, cv2.LINE_AA)

    return vis


def _save_label(lbl_path: Path, boxes: list[dict], img_w: int, img_h: int):
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        lines.append(f"{b['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _yolo_to_boxes(results) -> tuple[list[dict], float]:
    boxes = []
    confs = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append({"cls": cls_id, "bbox": [x1, y1, x2, y2], "conf": conf})
        confs.append(conf)
    min_conf = min(confs) if confs else 0.0
    return boxes, min_conf


def _find_unlabeled(images_dir: Path, labels_dir: Path) -> list[Path]:
    labeled_stems = set()
    if labels_dir.exists():
        for p in labels_dir.glob("*.txt"):
            labeled_stems.add(p.stem.lower())

    unlabeled = []
    for p in sorted(images_dir.glob("*")):
        if p.suffix.lower() in IMAGE_EXTS and p.stem.lower() not in labeled_stems:
            unlabeled.append(p)
    return unlabeled


def _find_all_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)


def _load_state() -> int:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return int(data.get("last_index", 0))
        except (json.JSONDecodeError, ValueError):
            pass
    return 0


def _save_state(index: int):
    STATE_FILE.write_text(json.dumps({"last_index": index}), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Speed-label unlabeled Images/ using YOLO predictions.")
    ap.add_argument("--images", type=Path, default=IMAGES_DIR)
    ap.add_argument("--labels", type=Path, default=LABELS_DIR)
    ap.add_argument("--model",  type=Path, default=None,
                    help="YOLO weights. Default: models/blade_detector.pt")
    ap.add_argument("--conf",   type=float, default=0.3,
                    help="YOLO confidence threshold (default 0.3).")
    ap.add_argument("--auto-accept", type=float, default=0.0, metavar="THRESH",
                    help="Auto-accept frames where ALL detections are above this "
                         "confidence AND all 4 classes are present. "
                         "Set to e.g. 0.75 for hands-free batch labeling.")
    ap.add_argument("--imgsz",  type=int, default=640)
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="Preview N random frames with detections without saving. "
                         "Flip through them to check model quality.")
    ap.add_argument("--all-images", action="store_true",
                    help="Include already-labeled images in the dry-run pool. "
                         "Useful when few unlabeled frames have detections.")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from where you left off last time.")
    args = ap.parse_args()

    model_path = args.model
    if model_path is None:
        if DEFAULT_MODEL.exists():
            model_path = DEFAULT_MODEL
        elif FALLBACK_MODEL.exists():
            model_path = FALLBACK_MODEL
        else:
            print(f"ERROR: No model found at {DEFAULT_MODEL} or {FALLBACK_MODEL}")
            sys.exit(1)

    model = YOLO(str(model_path))
    print(f"Model: {model_path}")

    print("Scanning for unlabeled images ...")
    unlabeled = _find_unlabeled(args.images, args.labels)
    if not unlabeled:
        print("All images are already labeled. Nothing to do.")
        return

    print(f"Found {len(unlabeled)} unlabeled images in {args.images}/")

    # Pre-run inference on all images (cached to disk, keyed by conf)
    score_cache = Path(".blade_speed_labeler_scores.json")
    cache_data = {}

    if score_cache.exists():
        try:
            cache_data = json.loads(score_cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            cache_data = {}

    cache_key = f"conf_{args.conf}"
    cached = cache_data.get(cache_key, {})
    unlabeled_strs = {str(p) for p in unlabeled}

    if cached and set(cached.keys()) >= unlabeled_strs:
        print(f"Using cached scores (conf={args.conf}) from previous scan.")
        scored = [(Path(k), v) for k, v in cached.items() if k in unlabeled_strs]
    else:
        print("Running model on all unlabeled images for sorting ...")
        scored = []
        for i, img_path in enumerate(unlabeled):
            key = str(img_path)
            if key in cached:
                scored.append((img_path, cached[key]))
                continue
            frame = cv2.imread(key)
            if frame is None:
                continue
            res = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
            boxes, min_conf = _yolo_to_boxes(res)
            n_classes = len({b["cls"] for b in boxes} & {0, 1, 2, 3})
            avg_conf = sum(b["conf"] for b in boxes) / max(len(boxes), 1)
            score = avg_conf * (n_classes / 4.0) if boxes else 0.0
            scored.append((img_path, score))
            cached[key] = score
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(unlabeled)} scanned ...")
        cache_data[cache_key] = cached
        score_cache.write_text(json.dumps(cache_data), encoding="utf-8")
        print("Scores cached.")

    scored.sort(key=lambda x: -x[1])
    work_list = [p for p, _ in scored]
    has_detections = [(p, s) for p, s in scored if s > 0]
    print(f"Frames with any detections: {len(has_detections)} / {len(scored)}")
    if scored:
        print(f"Top score: {scored[0][1]:.2f}  Lowest: {scored[-1][1]:.2f}")

    auto_threshold = args.auto_accept
    print()

    # Dry-run preview
    if args.dry_run > 0:
        import random

        if args.all_images:
            # Scan ALL images (labeled + unlabeled) live - no pre-scored list
            all_imgs = _find_all_images(args.images)
            print(f"--all-images: scanning {len(all_imgs)} images for detections ...")
            dry_pool = []
            for img_path in all_imgs:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                res = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
                boxes, _ = _yolo_to_boxes(res)
                if boxes:
                    n_cls = len({b["cls"] for b in boxes} & {0, 1, 2, 3})
                    avg_c = sum(b["conf"] for b in boxes) / len(boxes)
                    dry_pool.append((img_path, avg_c * (n_cls / 4.0)))
            print(f"  {len(dry_pool)} images with detections found.")
        else:
            dry_pool = has_detections

        random.shuffle(dry_pool)
        n_preview = min(args.dry_run, len(dry_pool))
        if n_preview == 0:
            print("No frames with detections found. Try --all-images or lower --conf.")
            return

        print(f"DRY RUN: showing {n_preview} random frames with detections.")
        print("Space/Enter = next  |  B = back  |  Q = quit preview\n")

        cv2.namedWindow("dry_run_preview", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("dry_run_preview", 1280, 720)

        pi = 0
        good = 0
        bad = 0
        while 0 <= pi < n_preview:
            img_path, score = dry_pool[pi]
            frame = cv2.imread(str(img_path))
            if frame is None:
                pi += 1
                continue

            res = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
            boxes, min_conf = _yolo_to_boxes(res)

            vis = frame.copy()
            fh, fw = vis.shape[:2]

            # Draw boxes with labels
            guard_cx, tip_cx, mid_cx = None, None, None
            for b in boxes:
                col = COLOURS[b["cls"]] if b["cls"] < len(COLOURS) else (200, 200, 200)
                x1, y1, x2, y2 = b["bbox"]
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                label = CLASSES[b["cls"]] if b["cls"] < len(CLASSES) else f"cls{b['cls']}"
                label += f" {b['conf']:.2f}"
                cv2.putText(vis, label, (x1, max(y1 - 5, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                if b["cls"] == 0:
                    guard_cx = (cx, cy)
                elif b["cls"] == 2:
                    mid_cx = (cx, cy)
                elif b["cls"] == 3:
                    tip_cx = (cx, cy)

            # Draw derived key points (guard=grip, mid, tip) as large dots + line
            for pt, name, col in [(guard_cx, "GRIP", (0, 160, 255)),
                                   (mid_cx, "MID", (0, 230, 160)),
                                   (tip_cx, "TIP", (80, 220, 255))]:
                if pt:
                    cv2.circle(vis, pt, 8, col, -1, cv2.LINE_AA)
                    cv2.circle(vis, pt, 10, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(vis, name, (pt[0] + 12, pt[1] + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

            if guard_cx and tip_cx:
                cv2.line(vis, guard_cx, tip_cx, (255, 220, 120), 2, cv2.LINE_AA)

            n_classes = len({b["cls"] for b in boxes} & {0, 1, 2, 3})
            classes_found = ", ".join(
                CLASSES[c] for c in sorted({b["cls"] for b in boxes}) if c < len(CLASSES))

            cv2.rectangle(vis, (0, 0), (fw, 52), (14, 14, 18), -1)
            cv2.putText(vis,
                        f"DRY RUN  {pi+1}/{n_preview}  |  {img_path.name}  |  "
                        f"{n_classes}/4 classes  |  {len(boxes)} boxes  |  score: {score:.2f}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (100, 255, 100), 1, cv2.LINE_AA)
            cv2.putText(vis,
                        f"Found: {classes_found}  |  "
                        "Space/Enter=Next  B=Back  Y=Good  X=Bad  Q=Quit",
                        (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (190, 190, 190), 1, cv2.LINE_AA)

            if good + bad > 0:
                cv2.putText(vis,
                            f"Score: {good} good / {bad} bad / {good+bad} reviewed  "
                            f"({good/(good+bad)*100:.0f}% accurate)",
                            (8, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (180, 220, 180), 1, cv2.LINE_AA)

            cv2.imshow("dry_run_preview", vis)
            key = cv2.waitKey(0) & 0xFF

            if key == ord('q'):
                break
            elif key in (ord(' '), 13):
                pi += 1
            elif key == ord('b'):
                pi = max(0, pi - 1)
            elif key == ord('y'):
                good += 1
                pi += 1
            elif key == ord('x'):
                bad += 1
                pi += 1

        cv2.destroyAllWindows()
        print(f"\nDry run complete.  Reviewed: {good + bad}  "
              f"Good: {good}  Bad: {bad}")
        if good + bad > 0:
            pct = good / (good + bad) * 100
            print(f"Accuracy: {pct:.0f}%")
            if pct >= 90:
                print("Model looks reliable - safe to run --auto-accept")
            elif pct >= 70:
                print("Model is decent but has some misses - "
                      "raise the threshold or review manually")
            else:
                print("Model is not reliable enough for auto-accept - "
                      "use manual review mode instead")
        return

    # Auto-accept pass
    auto_saved = 0
    if auto_threshold > 0:
        print(f"Auto-accept pass (threshold {auto_threshold}) ...")
        remaining = []
        for img_path, score in scored:
            if score >= auto_threshold:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                res = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
                boxes, _ = _yolo_to_boxes(res)
                has_all_4 = len({b["cls"] for b in boxes} & {0, 1, 2, 3}) == 4
                if has_all_4:
                    lbl_path = args.labels / (img_path.stem + ".txt")
                    _save_label(lbl_path, boxes, w, h)
                    auto_saved += 1
                else:
                    remaining.append(img_path)
            else:
                remaining.append(img_path)
        work_list = remaining
        print(f"  Auto-accepted {auto_saved} frames.")
        if not work_list:
            print("All done!")
            return
        print(f"  {len(work_list)} remaining for manual review.\n")

    # Interactive review
    cv2.namedWindow("blade_speed_labeler", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("blade_speed_labeler", 1280, 720)
    cv2.setMouseCallback("blade_speed_labeler", _mouse, _st)

    start_idx = _load_state() if args.resume else 0
    start_idx = min(start_idx, len(work_list) - 1)
    idx = max(0, start_idx)
    saved = auto_saved
    skipped = 0

    print(f"Starting interactive review at frame {idx+1}/{len(work_list)}")
    print("Controls: A/Enter=Accept  E=Empty  N=Skip  B=Back  Q=Quit\n")

    while 0 <= idx < len(work_list):
        img_path = work_list[idx]
        frame = cv2.imread(str(img_path))
        if frame is None:
            idx += 1
            continue

        fh, fw = frame.shape[:2]
        res = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
        boxes, min_conf = _yolo_to_boxes(res)

        _st.boxes = boxes
        _st.undo_stack.clear()
        _st.drawing = False
        _st.drag_start = _st.drag_cur = None

        detected_classes = {b["cls"] for b in boxes}
        has_all_4 = len(detected_classes & {0, 1, 2, 3}) == 4
        conf_parts = [f"{CLASSES[b['cls']]}:{b['conf']:.2f}" for b in boxes]
        conf_text = f"Detections: {', '.join(conf_parts) if conf_parts else 'NONE'}"
        if has_all_4:
            conf_text += f"  |  min conf: {min_conf:.2f}  ALL 4 FOUND"

        lbl_path = args.labels / (img_path.stem + ".txt")

        action = None
        while action is None:
            status = (f"Frame {idx+1}/{len(work_list)}  |  "
                      f"saved: {saved}  skipped: {skipped}  |  {img_path.name}  |  "
                      f"boxes: {len(_st.boxes)}")
            vis = _render(frame, _st, status, conf_text)
            cv2.imshow("blade_speed_labeler", vis)
            key = cv2.waitKey(16) & 0xFF

            if key == ord('q'):
                action = "quit"
            elif key in (ord('a'), 13):  # A or Enter = accept
                _save_label(lbl_path, _st.boxes, fw, fh)
                saved += 1
                print(f"  [{saved}] ACCEPT  {img_path.name}  ({len(_st.boxes)} boxes)")
                action = "next"
            elif key == ord('e'):  # E = empty / negative
                _save_label(lbl_path, [], fw, fh)
                saved += 1
                print(f"  [{saved}] EMPTY   {img_path.name}  (negative example)")
                action = "next"
            elif key == ord('d'):  # D = quick reject (clear + empty)
                _save_label(lbl_path, [], fw, fh)
                saved += 1
                print(f"  [{saved}] REJECT  {img_path.name}  (negative example)")
                action = "next"
            elif key == ord('n'):  # N = skip
                skipped += 1
                action = "next"
            elif key == ord('b'):  # B = back
                action = "back"
            elif key == ord('c'):  # C = clear
                _st.undo_stack.append([dict(b) for b in _st.boxes])
                _st.boxes.clear()
            elif key == ord('z'):  # Z = undo
                if _st.undo_stack:
                    _st.boxes = _st.undo_stack.pop()
            elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
                _st.selected_cls = key - ord('1')

        if action == "quit":
            _save_state(idx)
            break
        elif action == "next":
            _save_state(idx)
            idx += 1
        elif action == "back":
            idx = max(0, idx - 1)

    cv2.destroyAllWindows()
    print(f"\nDone.  Accepted: {saved}  Skipped: {skipped}  Auto: {auto_saved}")
    print(f"Labels saved to {args.labels}/")
    print(f"Run blade_model_trainer.py to retrain with the expanded dataset.")


if __name__ == "__main__":
    main()
