"""
blade_annotator.py  -  Interactive correction tool for HEMA blade detections.

Workflow
--------
1.  Loads every Nth frame from videos in  Pose_videos/
2.  Runs the current YOLO model and shows its predictions (pre-filled).
3.  You correct them:
      - press 1-5 to pick a class
      - left-click + drag to draw a replacement box
      - right-click a box to delete it
      - Z  -> undo last box
      - C  -> clear all boxes on this frame
4.  S / Enter -> save image + label, move to next frame.
5.  N  -> skip this frame (no save).
6.  B  -> go back one frame.
7.  Q  -> quit.

Output
------
  pose_images/images/<video>_f<frame>.jpg
  pose_images/labels/<video>_f<frame>.txt   (YOLO format)

Retraining with BOTH old + new data
-------------------------------------
  Copy new files into the existing dataset folders, then:
    python blade_model_trainer.py ^
        --images Images ^
        --labels blade_dataset/labels ^
        --epochs 100

  OR train on corrected data only (faster sanity check):
    python blade_model_trainer.py ^
        --images pose_images/images ^
        --labels pose_images/labels ^
        --epochs 50
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed.  Run:  pip install ultralytics")
    sys.exit(1)

# class / visual config
CLASSES = ["guard", "front_span", "mid_blade", "tip_top20", "back_20"]
COLOURS = [
    (0,   160, 255),   # 1  guard      - orange
    (100, 200, 255),   # 2  front_span - light blue
    (0,   230, 160),   # 3  mid_blade  - green
    (80,  220, 255),   # 4  tip_top20  - cyan
    (200, 120, 255),   # 5  back_20    - purple
]

DEFAULT_MODEL  = "runs/detect/blade_detector_runs/training/yolo_blade/weights/best.pt"
DEFAULT_VIDEOS = "Pose_videos"
DEFAULT_OUT    = "pose_images"
DEFAULT_STEP   = 30     # sample 1 frame every N frames
DEFAULT_CONF   = 0.25


# mouse / drawing state
class _State:
    def __init__(self):
        self.boxes: list[dict] = []   # [{"cls": int, "bbox": [x1,y1,x2,y2]}, ...]
        self.selected_cls: int = 0
        self.drawing: bool     = False
        self.drag_start        = None
        self.drag_cur          = None

_st = _State()


def _mouse(event, x, y, flags, param):
    s: _State = param

    if event == cv2.EVENT_LBUTTONDOWN:
        s.drawing    = True
        s.drag_start = (x, y)
        s.drag_cur   = (x, y)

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
                s.boxes.append({"cls": s.selected_cls, "bbox": [x1, y1, x2, y2]})
        s.drag_start = s.drag_cur = None

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Delete the box whose centre is closest to the click (within 120 px)
        best_i, best_d = None, 120.0
        for i, b in enumerate(s.boxes):
            bx1, by1, bx2, by2 = b["bbox"]
            d = math.hypot((bx1 + bx2) / 2 - x, (by1 + by2) / 2 - y)
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            s.boxes.pop(best_i)


# drawing
def _render(frame, s: _State, status: str) -> cv2.Mat:
    vis = frame.copy()
    h, w = vis.shape[:2]

    # top bar
    cv2.rectangle(vis, (0, 0), (w, 46), (14, 14, 18), -1)
    cv2.putText(vis,
                "blade_annotator  |  1-5 class  |  drag draw  |  right-click delete  "
                "|  Z undo  |  C clear  |  S/Enter save  |  N skip  |  B back  |  Q quit",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(vis, status,
                (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 200, 150), 1, cv2.LINE_AA)

    # bottom class strip
    strip_h = 30
    cv2.rectangle(vis, (0, h - strip_h), (w, h), (14, 14, 18), -1)
    for i, name in enumerate(CLASSES):
        col = COLOURS[i]
        bx  = 10 + i * 160
        if i == s.selected_cls:
            cv2.rectangle(vis, (bx - 4, h - strip_h + 2), (bx + 148, h - 4), col, -1)
            tc = (10, 10, 10)
        else:
            tc = col
        cv2.putText(vis, f"[{i+1}] {name}", (bx, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, tc, 1, cv2.LINE_AA)

    # confirmed boxes
    for b in s.boxes:
        col = COLOURS[b["cls"]]
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        cv2.putText(vis, CLASSES[b["cls"]], (x1, max(y1 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    # in-progress drag box
    if s.drawing and s.drag_start and s.drag_cur:
        cv2.rectangle(vis, s.drag_start, s.drag_cur, COLOURS[s.selected_cls], 1, cv2.LINE_AA)

    return vis


# I/O helpers
def _save(frame, boxes: list[dict], img_path: Path, lbl_path: Path):
    h, w = frame.shape[:2]
    cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        cx = ((x1 + x2) / 2) / w
        cy = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{b['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _yolo_to_boxes(results) -> list[dict]:
    boxes = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append({"cls": cls_id, "bbox": [x1, y1, x2, y2]})
    return boxes


def _collect_frames(video_dir: Path, step: int) -> list[tuple[Path, int]]:
    frames = []
    for vid in sorted(video_dir.glob("*.mp4")):
        cap   = cv2.VideoCapture(str(vid))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        for f in range(0, total, step):
            frames.append((vid, f))
    return frames


# main
def main():
    ap = argparse.ArgumentParser(description="Annotate / correct YOLO blade detections.")
    ap.add_argument("--model",      default=DEFAULT_MODEL,  help="YOLO weights (.pt)")
    ap.add_argument("--videos",     default=DEFAULT_VIDEOS, help="Folder of source videos")
    ap.add_argument("--out",        default=DEFAULT_OUT,    help="Output root folder")
    ap.add_argument("--step",       type=int,   default=DEFAULT_STEP, help="Frame sample interval")
    ap.add_argument("--conf",       type=float, default=DEFAULT_CONF)
    ap.add_argument("--no-predict", action="store_true",
                    help="Start each frame blank (don't pre-fill YOLO predictions)")
    args = ap.parse_args()

    video_dir = Path(args.videos)
    out_dir   = Path(args.out)
    img_dir   = out_dir / "images"
    lbl_dir   = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    if not video_dir.exists():
        print(f"ERROR: video folder '{video_dir}' not found.")
        sys.exit(1)

    model = None
    if not args.no_predict:
        if not Path(args.model).exists():
            print(f"WARNING: model not found at '{args.model}'.  Starting blank (--no-predict mode).")
        else:
            model = YOLO(args.model)
            print(f"Loaded model: {args.model}")

    frame_list = _collect_frames(video_dir, args.step)
    if not frame_list:
        print(f"No .mp4 files found in {video_dir}")
        sys.exit(1)

    n_videos = len({v for v, _ in frame_list})
    print(f"{len(frame_list)} candidate frames from {n_videos} video(s).")
    print("Controls: 1-5 select class | drag draw box | right-click delete | S/Enter save | N skip | B back | Q quit\n")

    cv2.namedWindow("blade_annotator", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("blade_annotator", 1280, 720)
    cv2.setMouseCallback("blade_annotator", _mouse, _st)

    # Cache open video captures
    caps: dict[Path, cv2.VideoCapture] = {}

    def get_frame(vid: Path, fno: int):
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(str(vid))
        cap = caps[vid]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, frm = cap.read()
        return frm if ok else None

    idx   = 0
    saved = 0

    while 0 <= idx < len(frame_list):
        vid_path, frame_no = frame_list[idx]
        frame = get_frame(vid_path, frame_no)
        if frame is None:
            idx += 1
            continue

        # Pre-fill predictions
        _st.boxes = []
        if model is not None:
            res = model(frame, verbose=False, conf=args.conf, imgsz=640)[0]
            _st.boxes = _yolo_to_boxes(res)

        _st.drawing = False
        _st.drag_start = _st.drag_cur = None

        stem    = vid_path.stem
        out_img = img_dir / f"{stem}_f{frame_no:06d}.jpg"
        out_lbl = lbl_dir / f"{stem}_f{frame_no:06d}.txt"

        # inner loop for this frame
        while True:
            status = (f"Frame {idx+1}/{len(frame_list)}  |  saved: {saved}  |  "
                      f"{vid_path.name} @{frame_no}  |  boxes: {len(_st.boxes)}")
            vis = _render(frame, _st, status)
            cv2.imshow("blade_annotator", vis)
            key = cv2.waitKey(16) & 0xFF

            if key == ord('q'):
                goto = "quit"
                break
            elif key in (ord('s'), 13):   # S or Enter -> save
                _save(frame, _st.boxes, out_img, out_lbl)
                saved += 1
                print(f"  saved  {out_img.name}  ({len(_st.boxes)} boxes)")
                idx += 1
                break
            elif key == ord('n'):          # N -> skip
                idx += 1
                break
            elif key == ord('b'):          # B -> back
                idx = max(0, idx - 1)
                break
            elif key == ord('c'):          # C -> clear
                _st.boxes.clear()
            elif key == ord('z') and _st.boxes:   # Z -> undo
                _st.boxes.pop()
            elif ord('1') <= key <= ord('5'):
                _st.selected_cls = key - ord('1')
        else:
            continue

        if key == ord('q'):
            break

    cv2.destroyAllWindows()
    for c in caps.values():
        c.release()

    print(f"\nDone.  Saved {saved} annotated frames -> {out_dir}/")
    print()
    print("── To retrain with original data + corrections ──────────────────────────────")
    print("  1. Copy pose_images/images/* -> Images/")
    print("     Copy pose_images/labels/* -> blade_dataset/labels/")
    print("  2. python blade_model_trainer.py --images Images --labels blade_dataset/labels --epochs 100")
    print()
    print("── Or train on corrections only (quick sanity check) ────────────────────────")
    print("  python blade_model_trainer.py --images pose_images/images --labels pose_images/labels --epochs 50")


if __name__ == "__main__":
    main()
