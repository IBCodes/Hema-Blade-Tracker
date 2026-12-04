"""
pose_detector_video.py  -  Two-phase HEMA training analyser.

Phase 1 - Record
    Plain webcam preview with zero detection overhead.
    R -> start / stop recording.  Q -> finish and move to analysis.
    Raw video saved to Raw_videos/

Phase 2 - Analyse  (quality-first, speed irrelevant)
    Three internal passes:

    Pass A  Detection
        - YOLO at imgsz=1280  (live uses 320 - 16x more pixels)
        - MediaPipe heavy pose model (most accurate available)
        - Every frame processed - no skips
        - Raw positions stored per frame (EMA disabled so we get true readings)
        - mid_blade persisted for up to 60 frames (vs 8 live)

    Pass B  Trajectory smoothing
        - Gaussian filter (σ=4 frames) applied to grip, tip, mid sequences
        - Linear interpolation fills detection gaps before smoothing
        - Both forward AND backward passes are averaged (zero phase lag)

    Pass C  Render
        - Video re-read from disk - skeleton drawn from stored pose data
        - Blade curve drawn from smoothed positions
        - Tip trail rebuilt from smoothed tip sequence

    Annotated video saved to Pose_videos/ with _analysed suffix.

Usage
-----
    python pose_detector_video.py                            # record + analyse
    python pose_detector_video.py --video Raw_videos/x.mp4  # analyse only
    python pose_detector_video.py --hand left
    python pose_detector_video.py --sigma 6                  # smoother trajectories
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

try:
    from pose_detector_V1 import (
        PoseAnalyser,
        YoloBladeDetector,
        BladeDetector,
        load_blade_profile,
        YOLO_MODEL_PATH,
        YOLO_CONF_THRESHOLD,
        MIN_DETECTION_CONF,
        MIN_TRACKING_CONF,
        BLADE_PROFILE_PATH,
        MIRROR_CAMERA,
        _YOLO_AVAILABLE,
        lm_to_px,
        POSE_CONNECTIONS,
        SKELETON_COLOUR,
        LANDMARK_COLOUR,
        WRIST_COLOUR,
        RIGHT_WRIST, RIGHT_ELBOW,
        LEFT_WRIST,  LEFT_ELBOW,
    )
except ImportError as exc:
    print(f"ERROR: Could not import from pose_detector_V1.py: {exc}")
    sys.exit(1)

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker, PoseLandmarkerOptions, RunningMode,
    )
except ImportError:
    print("ERROR: pip install mediapipe")
    sys.exit(1)

# config
RAW_DIR         = Path("Raw_videos")
OUT_DIR         = Path("Pose_videos")
MODEL_DIR       = _HERE / "models"
CAMERA_INDEX    = 1       # HD USB Camera (confirmed via camera_diag.py)
CAMERA_W        = 1280
CAMERA_H        = 720
CAMERA_FPS      = 100
CAMERA_EXPOSURE = -7      # log2 scale, ~8ms - best for SVPro indoors
CAMERA_GAIN     = 48
RECORD_FPS      = 30.0    # output video frame rate - camera paced to match

# Analysis quality settings
YOLO_IMGSZ       = 1280   # 16x pixels vs live (320); use source resolution
MID_PERSIST      = 60     # frames to keep last mid_blade detection (vs 8 live)
SMOOTH_SIGMA     = 4.0    # Gaussian σ in frames for trajectory smoothing
POSE_MODEL_NAME  = "pose_heavy"   # most accurate MediaPipe model

POSE_MODEL_URLS = {
    "pose_full":  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "pose_heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}


# model download
def _dl_progress(bn, bs, ts):
    if ts > 0:
        pct = min(100, bn * bs * 100 / ts)
        bar = "=" * int(pct // 2)
        print(f"\r  [{bar:<50}] {pct:.0f}%", end="", flush=True)


def download_pose_model(name: str) -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.task"
    if path.exists():
        return str(path)
    url = POSE_MODEL_URLS.get(name)
    if url is None:
        print(f"ERROR: Unknown model '{name}'.")
        sys.exit(1)
    print(f"Downloading {name} model ...")
    try:
        urllib.request.urlretrieve(url, str(path), _dl_progress)
        print(f"\n  Done ({path.stat().st_size / 1024 / 1024:.1f} MB)")
        return str(path)
    except Exception as exc:
        print(f"\nERROR: Download failed: {exc}")
        sys.exit(1)


# high-resolution YOLO detector
class _HiResDetector(YoloBladeDetector):
    """
    Same as YoloBladeDetector but:
      - imgsz=1280 for maximum detection quality
      - EMA smoothing disabled (alpha=1) - raw positions only
        so the caller can apply global Gaussian smoothing instead
      - mid_blade persisted for MID_PERSIST frames
    """

    def detect(self, frame, wrist_px=None):
        self.detected       = False
        self.all_detections = []

        results = self.model(frame, verbose=False, conf=self.conf, imgsz=YOLO_IMGSZ)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            name   = self.model.names[cls_id]
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox = [x1, y1, x2, y2]
            shrink = self._BOX_SHRINK.get(name, 1.0)
            if shrink < 1.0:
                bbox = self._shrink_box(bbox, shrink)
            self.all_detections.append({
                "name":   name,
                "bbox":   bbox,
                "conf":   conf,
                "centre": ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
            })

        all_guards = [d for d in self.all_detections if d["name"] == "guard"]
        all_tips   = [d for d in self.all_detections if d["name"] == "tip_top20"]
        all_mids   = [d for d in self.all_detections if d["name"] == "mid_blade"]
        all_fronts = [d for d in self.all_detections if d["name"] == "front_span"]

        # Resolve guard - persist up to 20 frames when occluded
        if all_guards:
            if wrist_px:
                near = [g for g in all_guards
                        if math.hypot(g["centre"][0] - wrist_px[0],
                                      g["centre"][1] - wrist_px[1]) < 280]
                guard_det = min(near or all_guards,
                                key=lambda g: math.hypot(g["centre"][0] - wrist_px[0],
                                                         g["centre"][1] - wrist_px[1]))
            else:
                guard_det = max(all_guards, key=lambda g: g["conf"])
            guard_centre = guard_det["centre"]
            guard_bbox   = guard_det["bbox"]
            self._prev_guard = guard_centre
        elif self._prev_guard and self._lost_frames < 20:
            guard_centre = self._prev_guard
            cx, cy = guard_centre
            r = 35
            guard_bbox = [cx - r, cy - r, cx + r, cy + r]
        else:
            self._lost_frames += 1
            return False

        # Resolve tip - direct, front_span estimate, or persist
        has_tip = all_tips or all_fronts or (self._prev_tip and self._lost_frames < 15)
        if not has_tip:
            self._lost_frames += 1
            return False

        if all_tips:
            tip_box = max(all_tips,
                          key=lambda t: math.hypot(t["centre"][0] - guard_centre[0],
                                                   t["centre"][1] - guard_centre[1]))
            tip_ref = guard_centre
            raw_tip = self._far_edge_point(tip_box["bbox"], tip_ref)
        elif all_fronts:
            best_front = max(all_fronts,
                             key=lambda f: math.hypot(f["centre"][0] - guard_centre[0],
                                                      f["centre"][1] - guard_centre[1]))
            raw_tip = self._far_edge_point(best_front["bbox"], guard_centre)
        else:
            raw_tip = self._prev_tip

        # Resolve mid
        mid_box    = max(all_mids, key=lambda m: m["conf"]) if all_mids else None
        mid_centre = mid_box["centre"] if mid_box else None
        if mid_centre:
            self._prev_mid = mid_centre
        elif self._prev_mid and self._lost_frames < MID_PERSIST:
            mid_centre = self._prev_mid

        grip_ref = mid_centre if mid_centre else raw_tip
        raw_grip = self._far_edge_point(guard_bbox, grip_ref)

        # No EMA - return raw positions for global smoothing
        self.grip_pos   = raw_grip
        self.tip_pos    = raw_tip
        self.mid_pos    = mid_centre
        self._prev_grip = raw_grip
        self._prev_tip  = raw_tip

        dx = self.tip_pos[0] - self.grip_pos[0]
        dy = self.tip_pos[1] - self.grip_pos[1]
        self.blade_angle     = math.degrees(math.atan2(-dy, dx))
        self.blade_length_px = math.hypot(dx, dy)
        self.detected        = True
        self._lost_frames    = 0
        return True


# trajectory smoothing
def _gaussian_smooth(raw: list, sigma: float,
                     gap_limit: int = 10) -> list:
    """
    Gaussian-smooth a list of (x, y) | None.
    1. Linear-interpolate gaps.
    2. Apply zero-phase (forward + backward) Gaussian filter.
    3. Return None for frames too far from any real detection.
    gap_limit: max frames from a real detection before output is masked to None.
    """
    n = len(raw)
    if n == 0:
        return raw

    xs = np.full(n, np.nan)
    ys = np.full(n, np.nan)
    for i, p in enumerate(raw):
        if p is not None:
            xs[i], ys[i] = p

    valid = ~np.isnan(xs)
    if valid.sum() < 2:
        return raw

    idx = np.arange(n, dtype=float)
    xs_f = np.interp(idx, idx[valid], xs[valid])
    ys_f = np.interp(idx, idx[valid], ys[valid])

    # Build Gaussian kernel
    r = max(1, int(sigma * 4))
    kx = np.arange(-r, r + 1, dtype=float)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()

    # Zero-phase: forward then backward convolution
    xs_s = np.convolve(np.convolve(xs_f, kernel, mode="same")[::-1], kernel, mode="same")[::-1]
    ys_s = np.convolve(np.convolve(ys_f, kernel, mode="same")[::-1], kernel, mode="same")[::-1]

    # Mask out positions that are too far from any real detection
    result = []
    for i in range(n):
        lo = max(0, i - gap_limit)
        hi = min(n, i + gap_limit + 1)
        if valid[lo:hi].any():
            result.append((int(round(xs_s[i])), int(round(ys_s[i]))))
        else:
            result.append(None)
    return result


# skeleton drawing from stored landmarks
def _draw_stored_skeleton(frame, landmarks, hand: str, mirror: bool):
    """Draw skeleton from a stored landmark list without re-running MediaPipe."""
    if not landmarks:
        return frame
    h, w = frame.shape[:2]
    lm = landmarks

    for s_idx, e_idx in POSE_CONNECTIONS:
        if s_idx < len(lm) and e_idx < len(lm):
            v1 = lm[s_idx][3]
            v2 = lm[e_idx][3]
            if v1 > 0.5 and v2 > 0.5:
                p1 = (int(lm[s_idx][0] * w), int(lm[s_idx][1] * h))
                p2 = (int(lm[e_idx][0] * w), int(lm[e_idx][1] * h))
                cv2.line(frame, p1, p2, SKELETON_COLOUR, 3, cv2.LINE_AA)

    for lmk in lm:
        if lmk[3] > 0.5:
            px = (int(lmk[0] * w), int(lmk[1] * h))
            cv2.circle(frame, px, 4, LANDMARK_COLOUR, -1, cv2.LINE_AA)

    # Highlight sword wrist
    if mirror:
        wi = LEFT_WRIST if hand == "right" else RIGHT_WRIST
    else:
        wi = RIGHT_WRIST if hand == "right" else LEFT_WRIST

    if wi < len(lm) and lm[wi][3] > 0.4:
        wrist = (int(lm[wi][0] * w), int(lm[wi][1] * h))
        cv2.circle(frame, wrist, 12, WRIST_COLOUR, 2, cv2.LINE_AA)
        ov = frame.copy()
        cv2.circle(ov, wrist, 12, WRIST_COLOUR, -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.3, frame, 0.7, 0, frame)

    return frame


def _wrist_px_from_stored(landmarks, w, h, hand: str, mirror: bool):
    if not landmarks:
        return None
    if mirror:
        wi = LEFT_WRIST if hand == "right" else RIGHT_WRIST
    else:
        wi = RIGHT_WRIST if hand == "right" else LEFT_WRIST
    if wi < len(landmarks) and landmarks[wi][3] > 0.4:
        return (int(landmarks[wi][0] * w), int(landmarks[wi][1] * h))
    return None


# progress bar
def _draw_progress(frame, label: str, frame_no: int, total: int,
                   eta: float, extra: str = ""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 44), (14, 14, 18), -1)
    pct   = frame_no / max(total, 1)
    bx1, bx2 = 8, w - 170
    cv2.rectangle(frame, (bx1, 8), (bx2, 36), (35, 35, 35), -1)
    fill = int((bx2 - bx1) * pct)
    if fill > 0:
        cv2.rectangle(frame, (bx1, 8), (bx1 + fill, 36), (55, 170, 75), -1)
    bar_txt = f"{label}  {pct*100:.0f}%  {frame_no}/{total}"
    cv2.putText(frame, bar_txt, (bx1 + 4, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 230, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"ETA {int(eta)}s  {extra}", (bx2 + 6, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)


# PHASE 1 - RECORD

def record_session(camera_index: int = CAMERA_INDEX) -> Path | None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    cap = None
    for backend, bname in [(cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")]:
        c = cv2.VideoCapture(camera_index, backend)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_W)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
            c.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
            ok, _ = c.read()
            if ok:
                cap = c
                print(f"Camera [{camera_index}] HD USB Camera ({bname})")
                break
            c.release()
    if cap is None:
        print(f"ERROR: Cannot open camera {camera_index}")
        return None

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)
    cap.set(cv2.CAP_PROP_GAIN, CAMERA_GAIN)

    # Auto-brightness: ramp gain then exposure until image is bright enough
    BRIGHTNESS_LOW = 80
    GAIN_MAX       = 200
    EXPOSURE_MAX   = -3

    def _mean_brightness(cap, n=5):
        for _ in range(n):
            cap.read()
        vals = []
        for _ in range(n):
            ok, f = cap.read()
            if ok:
                vals.append(float(np.mean(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))))
        return sum(vals) / len(vals) if vals else 0.0

    exp  = CAMERA_EXPOSURE
    gain = CAMERA_GAIN
    brightness = _mean_brightness(cap)
    print(f"  Initial brightness: {brightness:.0f}  (exp={exp}, gain={gain})")
    while brightness < BRIGHTNESS_LOW:
        if gain < GAIN_MAX:
            gain = min(gain + 16, GAIN_MAX)
            cap.set(cv2.CAP_PROP_GAIN, gain)
        elif exp < EXPOSURE_MAX:
            exp += 1
            cap.set(cv2.CAP_PROP_EXPOSURE, exp)
        else:
            print("  Warning: could not reach target brightness - running anyway.")
            break
        brightness = _mean_brightness(cap)
        print(f"  Brightness: {brightness:.0f}  (exp={exp}, gain={gain})")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {actual_w}x{actual_h}  exp={exp}  gain={gain}  brightness~{brightness:.0f}")
    print("  R - start / stop recording")
    print("  Q - stop recording and begin analysis\n")

    cv2.namedWindow("HEMA - Record", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HEMA - Record", 1280, 720)

    writer = None
    recording = False
    out_path  = None
    n_frames  = 0
    _frame_interval = 1.0 / RECORD_FPS
    _next_frame_t   = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)

            # Only write frames at RECORD_FPS pace - camera may run faster
            now = time.perf_counter()
            if recording and writer is not None and now >= _next_frame_t:
                writer.write(frame)
                n_frames   += 1
                _next_frame_t = now + _frame_interval

            vis = frame.copy()
            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 44), (14, 14, 18), -1)

            if recording:
                blink = int(time.time() * 2) % 2 == 0
                cv2.circle(vis, (22, 22), 9, (0, 0, 220) if blink else (0, 0, 140), -1)
                msg = f"REC  {n_frames} frames  ({n_frames/RECORD_FPS:.1f}s)  |  R=stop  Q=stop+analyse"
                col = (80, 80, 220)
            else:
                msg = "R = start recording  |  Q = quit"
                col = (160, 160, 160)

            cv2.putText(vis, msg, (40, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            cv2.imshow("HEMA - Record", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                if not recording:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    out_path = RAW_DIR / f"hema_raw_{ts}.mp4"
                    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
                    writer   = cv2.VideoWriter(str(out_path), fourcc,
                                               RECORD_FPS, (actual_w, actual_h))
                    recording = True
                    n_frames  = 0
                    print(f"Recording -> {out_path}")
                else:
                    recording = False
                    writer.release()
                    writer = None
                    print(f"Stopped.  {n_frames} frames  ({n_frames/RECORD_FPS:.1f}s)")
            elif key in (ord('q'), 27):
                break
    finally:
        if recording and writer is not None:
            writer.release()
            print(f"Auto-stopped.  {n_frames} frames saved.")
        cap.release()
        cv2.destroyAllWindows()

    return out_path if (out_path and out_path.exists()) else None


# PHASE 2 - ANALYSE

def analyse_video(video_path: Path,
                  sword_hand: str = "right",
                  sigma: float = SMOOTH_SIGMA) -> None:

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap   = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or RECORD_FPS
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ts_stem  = time.strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"{video_path.stem}_analysed_{ts_stem}.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")

    print(f"\nAnalysing  {video_path.name}")
    print(f"  {total} frames @ {fps:.1f} fps  ({src_w}x{src_h})")
    print(f"  YOLO imgsz={YOLO_IMGSZ}  |  Pose model={POSE_MODEL_NAME}  |  Gaussian σ={sigma}")
    print(f"  Output -> {out_path}\n")

    # load models
    pose_model_path = download_pose_model(POSE_MODEL_NAME)

    # Build PoseAnalyser using the heavy model
    _mp_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=pose_model_path),
        running_mode=RunningMode.VIDEO,
        min_pose_detection_confidence=MIN_DETECTION_CONF,
        min_pose_presence_confidence=MIN_TRACKING_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
        num_poses=2,
    )
    _landmarker = PoseLandmarker.create_from_options(_mp_options)

    blade_profile = load_blade_profile(BLADE_PROFILE_PATH)
    blade         = BladeDetector(profile=blade_profile)
    blade.sword_hand = sword_hand

    yolo_detector = None
    if _YOLO_AVAILABLE and os.path.exists(YOLO_MODEL_PATH):
        try:
            yolo_detector = _HiResDetector(YOLO_MODEL_PATH, conf=YOLO_CONF_THRESHOLD)
            print(f"YOLO ready  imgsz={YOLO_IMGSZ}")
        except Exception as exc:
            print(f"WARNING: YOLO failed - edge detection only: {exc}")
    else:
        print("INFO: YOLO weights not found - using edge detection only.")

    cv2.namedWindow("HEMA - Analysing", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HEMA - Analysing", 1280, 720)

    # PASS A - detection (every frame, imgsz=1280, no EMA)
    print("Pass A  detecting ...  (Q to cancel)")

    stored: list[dict] = []   # per-frame detection data
    frame_ts_ms = 0
    _vid_anchor = None
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # NOTE: do NOT re-flip here - the recorded video already has the mirror
        # applied during recording. Re-flipping would invert the pose wrist logic.

        fh, fw = frame.shape[:2]
        frame_ts_ms += int(1000 / fps)

        # Pose (heavy model, correct timestamp)
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = _landmarker.detect_for_video(mp_img, frame_ts_ms)
        pose_ok  = bool(result.pose_landmarks)
        raw_lm   = None
        wrist_px = None

        if pose_ok:
            all_poses = result.pose_landmarks
            if len(all_poses) >= 2 and _vid_anchor is not None:
                def _wd(lm_list):
                    best = float('inf')
                    for idx in (RIGHT_WRIST, LEFT_WRIST):
                        if idx < len(lm_list):
                            lm_pt = lm_list[idx]
                            if getattr(lm_pt, 'visibility', 1.0) > 0.4:
                                px = (int(lm_pt.x * fw), int(lm_pt.y * fh))
                                d = math.hypot(px[0] - _vid_anchor[0],
                                               px[1] - _vid_anchor[1])
                                best = min(best, d)
                    return best
                dists = [_wd(p) for p in all_poses]
                lm = all_poses[0] if dists[0] <= dists[1] else all_poses[1]
            else:
                lm = all_poses[0]
            raw_lm = [(l.x, l.y, l.z, getattr(l, 'visibility', 1.0)) for l in lm]
            wrist_px = _wrist_px_from_stored(raw_lm, fw, fh, sword_hand, MIRROR_CAMERA)

        # YOLO
        grip = tip = mid = None
        yolo_ok = False
        if yolo_detector is not None:
            yolo_ok = yolo_detector.detect(frame, wrist_px)
            if yolo_ok:
                grip = yolo_detector.grip_pos
                tip  = yolo_detector.tip_pos
                mid  = yolo_detector.mid_pos
                _vid_anchor = grip
            elif wrist_px is not None and _vid_anchor is None:
                _vid_anchor = wrist_px

        stored.append({
            "pose_ok":  pose_ok,
            "landmarks": raw_lm,
            "grip": grip,
            "tip":  tip,
            "mid":  mid,
            "yolo_ok": yolo_ok,
        })

        # Progress preview
        n = len(stored)
        elapsed = time.time() - t0
        eta = (elapsed / max(n / total, 0.001)) * (1 - n / total)
        vis = frame.copy()
        _draw_progress(vis, "Pass A  Detecting", n, total, eta,
                       f"YOLO:{'OK' if yolo_ok else '--'}  Pose:{'OK' if pose_ok else '--'}")
        cv2.imshow("HEMA - Analysing", vis)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            print("Cancelled.")
            cap.release()
            _landmarker.close()
            cv2.destroyAllWindows()
            return

    cap.release()
    _landmarker.close()
    print(f"  Pass A done - {len(stored)} frames in {time.time()-t0:.1f}s")

    # PASS B - Gaussian smoothing (zero-phase, forward + backward)
    print(f"Pass B  smoothing trajectories  (σ={sigma}) ...")
    raw_grips = [d["grip"] for d in stored]
    raw_tips  = [d["tip"]  for d in stored]
    raw_mids  = [d["mid"]  for d in stored]

    smooth_grips = _gaussian_smooth(raw_grips, sigma, gap_limit=8)
    smooth_tips  = _gaussian_smooth(raw_tips,  sigma, gap_limit=8)
    smooth_mids  = _gaussian_smooth(raw_mids,  sigma * 1.5, gap_limit=int(MID_PERSIST))
    print("  Pass B done.")

    # PASS C - render from smoothed data
    print("Pass C  rendering ...  (Q to cancel)")

    cap   = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (src_w, src_h))

    # Pre-build tip trail from smoothed tip sequence for the trail effect
    # (blade.tip_trail stores (x, y, timestamp) tuples)
    tip_times = [i / fps for i in range(len(smooth_tips))]

    t0 = time.time()
    frame_no = 0
    cancelled = False

    try:
        while frame_no < len(stored):
            ret, frame = cap.read()
            if not ret:
                break
            # NOTE: do NOT re-flip - video is already in its recorded orientation.

            fh, fw = frame.shape[:2]
            d = stored[frame_no]

            # Draw skeleton from stored landmarks
            frame = _draw_stored_skeleton(
                frame, d["landmarks"], sword_hand, MIRROR_CAMERA)

            # Set blade state from smoothed detections
            grip = smooth_grips[frame_no]
            tip  = smooth_tips[frame_no]
            mid  = smooth_mids[frame_no]

            if grip and tip:
                blade.detected        = True
                blade.grip_pos        = grip
                blade.tip_pos         = tip
                blade.mid_pos         = mid
                blade._lost_frames    = 0
                dx = tip[0] - grip[0]
                dy = tip[1] - grip[1]
                blade.blade_angle     = math.degrees(math.atan2(-dy, dx))
                blade.blade_length_px = math.hypot(dx, dy)

                # Rebuild trail from smoothed tips up to this frame
                from collections import deque
                blade.tip_trail = deque(maxlen=blade.tip_trail.maxlen)
                look_back = min(frame_no + 1, blade.tip_trail.maxlen)
                for j in range(frame_no - look_back + 1, frame_no + 1):
                    t_tip = smooth_tips[j]
                    if t_tip:
                        blade.tip_trail.append((*t_tip, tip_times[j]))
            else:
                blade.detected     = False
                blade._lost_frames += 1

            # Draw YOLO boxes from stored (raw) detection snapshot if available
            if d["yolo_ok"] and yolo_detector is not None:
                frame = yolo_detector.draw_boxes(frame)

            frame = blade.draw(frame, show_trail=True, show_debug=False)

            elapsed = time.time() - t0
            pct     = (frame_no + 1) / max(len(stored), 1)
            eta     = (elapsed / max(pct, 0.001)) * (1 - pct)
            _draw_progress(frame, "Pass C  Rendering", frame_no + 1,
                           len(stored), eta)
            cv2.imshow("HEMA - Analysing", frame)
            writer.write(frame)

            frame_no += 1
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                print("Cancelled.")
                cancelled = True
                break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    if not cancelled:
        print(f"  Pass C done - {frame_no} frames in {elapsed:.1f}s  "
              f"({frame_no/max(elapsed,0.001):.1f} fps render speed)")
        print(f"\nOutput: {out_path}")
    else:
        print(f"  Partial output: {out_path}")


# ENTRY POINT

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Record a training session then analyse it at maximum quality.")
    ap.add_argument("--video",  metavar="PATH",
                    help="Skip recording - analyse this existing video.")
    ap.add_argument("--hand",   default="right", choices=["right", "left"])
    ap.add_argument("--camera", type=int, default=CAMERA_INDEX)
    ap.add_argument("--sigma",  type=float, default=SMOOTH_SIGMA,
                    help=f"Gaussian smoothing σ in frames (default {SMOOTH_SIGMA}).")
    args = ap.parse_args()

    if args.video:
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"ERROR: {video_path} not found.")
            sys.exit(1)
    else:
        print("=" * 60)
        print(" HEMA Post-Process Analyser")
        print(" Phase 1 - Record  (zero detection overhead)")
        print(" Phase 2 - Analyse at maximum quality (3-pass pipeline)")
        print("=" * 60)
        video_path = record_session(args.camera)
        if video_path is None or not video_path.exists():
            print("No video recorded - exiting.")
            sys.exit(0)
        print(f"\nRecording saved: {video_path}")

    analyse_video(video_path, sword_hand=args.hand, sigma=args.sigma)


if __name__ == "__main__":
    main()
