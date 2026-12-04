"""
Capture training video from the SVPro 'HD USB Camera' at 100 fps.

Keyboard controls:
  R          - toggle recording on/off
  S          - save a single screenshot (not recording)
  [ / ]      - decrease / increase exposure by 1 step
  H          - cycle resolution hint (1080p -> 720p -> 480p)
  Q / Esc    - quit

Output:  Iain Videos/<timestamp>.mp4   (H.264, AVI fallback)
"""

import cv2
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Config
SAVE_DIR      = Path(__file__).parent / "Iain Videos"
TARGET_FPS    = 100
EXPOSURE_INIT = -7          # log2 scale: -7 ~ 8 ms  (confirmed best for SVPro indoors)
EXPOSURE_MIN  = -13         # -13 ~ 0.12 ms
EXPOSURE_MAX  = 0           #  0  ~ 1000 ms
GAIN_INIT     = 48          # confirmed best for SVPro indoors

RESOLUTIONS = [
    (1280, 720),
    (1920, 1080),
    (640,  480),
]

CAMERA_INDEX   = 1                 # confirmed via camera_diag.py - HD USB Camera

FOURCC_MP4 = cv2.VideoWriter_fourcc(*"mp4v")
FOURCC_AVI = cv2.VideoWriter_fourcc(*"XVID")

# Camera discovery

def _try_open(index: int, backend: int, width: int, height: int):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
    return cap


def _set_manual_exposure(cap, exposure: int, gain: int = GAIN_INIT):
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)   # 1 = manual on MSMF backend
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    cap.set(cv2.CAP_PROP_GAIN, gain)


def find_camera():
    """Open CAMERA_INDEX directly (confirmed via camera_diag.py)."""
    print(f"Opening camera index {CAMERA_INDEX} (HD USB Camera)...\n")
    for backend, bname in [(cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")]:
        cap = _try_open(CAMERA_INDEX, backend, *RESOLUTIONS[0])
        if cap is None:
            continue
        ok, _ = cap.read()
        if not ok:
            cap.release()
            continue
        _set_manual_exposure(cap, EXPOSURE_INIT)
        actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"  Opened : [{CAMERA_INDEX}] HD USB Camera  ({bname})")
        print(f"  Res    : {actual_w}x{actual_h} @ {actual_fps:.0f} fps")
        print(f"  Exp    : {EXPOSURE_INIT} (~{2**EXPOSURE_INIT*1000:.1f} ms)\n")
        return cap, CAMERA_INDEX, "HD USB Camera"
    return None, -1, ""


# Output helpers

def make_output_path(ext: str = "mp4") -> Path:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SAVE_DIR / f"hema_capture_{ts}.{ext}"


def open_writer(path: Path, fps: float, width: int, height: int):
    out = cv2.VideoWriter(str(path), FOURCC_MP4, fps, (width, height))
    if out.isOpened():
        return out, path
    # AVI fallback
    path_avi = path.with_suffix(".avi")
    out = cv2.VideoWriter(str(path_avi), FOURCC_AVI, fps, (width, height))
    return out, path_avi


# Overlay

def draw_overlay(frame, exposure: int, recording: bool,
                 rec_frames: int, fps_actual: float, res_idx: int, gain: int = 64):
    h, w = frame.shape[:2]
    exp_ms = 2 ** exposure * 1000
    lines = [
        f"{'[REC]' if recording else '[LIVE]'}  {w}x{h}  {fps_actual:.0f}fps",
        f"Exp: {exposure} (~{exp_ms:.1f}ms)  Gain: {gain}  {'R=stop' if recording else 'R=record'}",
        f"[/]=exposure  ,/.=gain  H=res  S=screenshot  Q=quit",
    ]
    if recording:
        lines.insert(1, f"Frames: {rec_frames}")

    y = 20
    for line in lines:
        color = (0, 0, 220) if recording else (200, 200, 200)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA)
        y += 22

    if recording:
        cv2.circle(frame, (w - 20, 20), 8, (0, 0, 255), -1)


# Main

def main():
    cap, cam_idx, backend = find_camera()
    if cap is None:
        print("ERROR: No camera found.")
        print("  - Check USB connection")
        print("  - Open Device Manager and confirm 'HD USB Camera' is present")
        sys.exit(1)

    exposure   = EXPOSURE_INIT
    gain       = GAIN_INIT
    res_idx    = 0
    recording  = False
    writer     = None
    rec_path   = None
    rec_frames = 0

    fps_timer  = time.perf_counter()
    fps_count  = 0
    fps_actual = 0.0

    print("Controls: R=record  S=screenshot  [/]=exposure  ,/.=gain  H=res  Q=quit")
    print(f"Saving to: {SAVE_DIR}\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed - camera disconnected?")
            break

        fps_count += 1
        now = time.perf_counter()
        if now - fps_timer >= 1.0:
            fps_actual = fps_count / (now - fps_timer)
            fps_count  = 0
            fps_timer  = now

        if recording:
            writer.write(frame)
            rec_frames += 1

        disp = frame.copy()
        draw_overlay(disp, exposure, recording, rec_frames, fps_actual, res_idx, gain)
        cv2.imshow("HEMA Capture - HD USB Camera", disp)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):   # Q or Esc
            break

        elif key in (ord('r'), ord('R')):
            if not recording:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps_out = fps_actual if fps_actual > 1 else TARGET_FPS
                rec_path = make_output_path("mp4")
                writer, rec_path = open_writer(rec_path, fps_out, w, h)
                if writer.isOpened():
                    recording  = True
                    rec_frames = 0
                    print(f"Recording -> {rec_path.name}")
                else:
                    print("ERROR: Could not open VideoWriter")
                    writer = None
            else:
                recording = False
                writer.release()
                writer = None
                print(f"Saved {rec_frames} frames -> {rec_path}")
                rec_frames = 0

        elif key == ord('s') or key == ord('S'):
            ss_path = make_output_path("jpg")
            ss_path = ss_path.with_suffix(".jpg")
            cv2.imwrite(str(ss_path), frame)
            print(f"Screenshot -> {ss_path.name}")

        elif key == ord('['):
            exposure = max(EXPOSURE_MIN, exposure - 1)
            _set_manual_exposure(cap, exposure, gain)
            print(f"Exposure: {exposure} (~{2**exposure*1000:.1f} ms)  gain={gain}")

        elif key == ord(']'):
            exposure = min(EXPOSURE_MAX, exposure + 1)
            _set_manual_exposure(cap, exposure, gain)
            print(f"Exposure: {exposure} (~{2**exposure*1000:.1f} ms)  gain={gain}")

        elif key == ord(','):
            gain = max(0, gain - 16)
            _set_manual_exposure(cap, exposure, gain)
            print(f"Gain: {gain}  exposure={exposure}")

        elif key == ord('.'):
            gain = min(255, gain + 16)
            _set_manual_exposure(cap, exposure, gain)
            print(f"Gain: {gain}  exposure={exposure}")

        elif key in (ord('h'), ord('H')):
            res_idx = (res_idx + 1) % len(RESOLUTIONS)
            w, h = RESOLUTIONS[res_idx]
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
            _set_manual_exposure(cap, exposure, gain)
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Resolution changed to {aw}x{ah}")

    if recording and writer:
        writer.release()
        print(f"Saved {rec_frames} frames -> {rec_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
