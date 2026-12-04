"""
HEMA Sabre Coach ? Automatic Blade Tracking (No Calibration)
===========================================================
Tracks body pose AND the physical sword blade automatically.
No calibration needed ? just pick up the sword and go, although
you can now describe your sabre's colour to make detection stick.

The blade is detected as the longest straight edge extending
from your wrist. Works with any colour blade, any lighting.

Requirements:
    pip install opencv-python mediapipe numpy

Usage:
    python pose_detector.py
    Pick up your sabre. The blade appears automatically.

Camera view:
    Feed is mirrored by default (selfie-style). Set MIRROR_CAMERA=False
    in the config section if you prefer the raw camera orientation.

Controls:
    Q or ESC  - Quit
    S         - Screenshot
    F         - Toggle FPS display
    D         - Toggle debug view (ROI, edges, candidate lines)
    T         - Toggle blade trail (cut path)
    C         - Clear the trail
    L         - Swap sword hand (right/left)
    1/2/3     - Sensitivity: 1=Low (clean image), 2=Med, 3=High (noisy)
    P         - Reload blade profile (after editing blade_calibration.json)

Blade appearance:
    Describe blade colour/brightness, baseline min length, outline, length_factor,
    and any segment boxes (grip/mid/tip zones) in blade_calibration.json.
    Use blade_color_picker.py + blade_shape_calibrator.py to capture HSV + shape,
    then tweak length_factor so expected pixels ~ real blade when you're mid-frame.
    Restart or hit P to reload the file after editing.
"""


import cv2
import numpy as np
import time
import math
import sys
import os
import json
import urllib.request
import threading
from pathlib import Path
from collections import deque

try:
    from ultralytics import YOLO as _UltralyticsYOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

# MEDIAPIPE

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        RunningMode,
    )
    print(f"MediaPipe {mp.__version__} loaded")
except ImportError as e:
    print(f"ERROR: Cannot import MediaPipe: {e}")
    print("Install with:  pip install mediapipe")
    sys.exit(1)


# MODEL DOWNLOAD

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_URLS = {
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}


def download_model(name):
    path = os.path.join(MODEL_DIR, f"{name}.task")
    if os.path.exists(path):
        return path
    os.makedirs(MODEL_DIR, exist_ok=True)
    url = MODEL_URLS[name]
    print(f"Downloading {name} model...")
    try:
        urllib.request.urlretrieve(url, path, _dl_progress)
        print(f"\n  Done! ({os.path.getsize(path)/1024/1024:.1f} MB)")
        return path
    except Exception as e:
        print(f"\nERROR: Download failed: {e}")
        sys.exit(1)


def _dl_progress(bn, bs, ts):
    if ts > 0:
        pct = min(100, bn * bs * 100 / ts)
        print(f"\r  [{'=' * int(pct//2)}>{' ' * (50 - int(pct//2))}] {pct:.0f}%",
              end="", flush=True)


# CONFIGURATION

WINDOW_NAME = "HEMA Sabre Coach - Blade Tracking"

# Model paths - drop files into the models/ folder with these exact names
#
#   models/blade_detector.pt   <- your trained blade model (rename best.pt from Kaggle)
#   models/pose_full.task      <- MediaPipe pose (auto-downloaded on first run)
#   models/bytetrack.yaml      <- ByteTrack config (already created)
#   models/threat_detector.pt  <- optional: HuggingFace weapon detector (fine-tune base)
#
_MODELS = os.path.dirname(os.path.abspath(__file__))
_MODELS = os.path.join(_MODELS, "models")

# Primary: models/blade_detector.pt  - just drop your best.pt here and rename it
# Fallback: old runs/ path so existing setups keep working
YOLO_MODEL_PATH = os.path.join(_MODELS, "blade_detector.pt")
_YOLO_FALLBACK  = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "runs", "detect", "blade_detector_runs", "training", "yolo_blade", "weights", "best.pt",
)
if not os.path.exists(YOLO_MODEL_PATH) and os.path.exists(_YOLO_FALLBACK):
    YOLO_MODEL_PATH = _YOLO_FALLBACK

BYTETRACK_CONFIG  = os.path.join(_MODELS, "bytetrack.yaml")
YOLO_CONF_THRESHOLD = 0.45   # Minimum confidence to accept a detection

CAMERA_INDEX    = 1       # HD USB Camera (confirmed via camera_diag.py)
CAMERA_WIDTH    = 1280
CAMERA_HEIGHT   = 720
CAMERA_FPS      = 100
CAMERA_EXPOSURE = -7      # log2 scale, ~8ms - best for SVPro indoors
CAMERA_GAIN     = 48
MIRROR_CAMERA   = True

POSE_MODEL = "pose_full"
MIN_DETECTION_CONF = 0.5
MIN_TRACKING_CONF = 0.5

# Drawing (BGR)
SKELETON_COLOUR = (78, 164, 200)
LANDMARK_COLOUR = (163, 213, 232)
WRIST_COLOUR = (50, 100, 255)

BLADE_COLOUR = (255, 220, 120)       # Bright cyan-gold blade line
BLADE_TIP_COLOUR = (100, 220, 255)   # Warm tip glow
TRAIL_MAX = 80

# Performance: run pose detection every N frames, reuse landmarks between
POSE_EVERY_N_FRAMES = 2
# Performance: run YOLO blade detection every N frames, reuse last result between
YOLO_EVERY_N_FRAMES = 2
# Performance: YOLO image size for live mode (320 = fast, 640 = accurate)
YOLO_LIVE_IMGSZ = 320

# Blade appearance profile
BLADE_PROFILE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "blade_calibration.json"
)
DEFAULT_SHAPE_OUTLINE = [
    [0.0, -0.10],   # Guard lower edge
    [0.0, 0.10],    # Guard upper edge
    [0.08, 0.06],   # Base width
    [0.92, 0.02],   # Mid taper
    [0.98, 0.01],   # Near tip
    [1.0, 0.0],     # Tip centre
    [0.98, -0.01],
    [0.92, -0.02],
    [0.08, -0.06],
]

DEFAULT_SEGMENTS = [
    {"name": "grip_box", "start": 0.0, "end": 0.15, "width_ratio": 0.18},
    {"name": "mid_box", "start": 0.45, "end": 0.55, "width_ratio": 0.12},
    {"name": "front_span", "start": 0.15, "end": 0.85, "width_ratio": 0.10},
    {"name": "tip_top20", "start": 0.80, "end": 1.00, "width_ratio": 0.12},
]

DEFAULT_BLADE_PROFILE = {
    "hsv_centre": [5, 20, 200],   # Generic polished steel in HSV space
    "tolerance": 30,
    "min_length_px": 120,
    "length_factor": 3.3,         # Blade ~ 3.3x forearm length by default
    "shape_outline": DEFAULT_SHAPE_OUTLINE,
    "segments": DEFAULT_SEGMENTS,
}


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _ensure_profile_file(path, profile):
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2)
    except OSError as exc:
        print(f"WARNING: Cannot create {path}: {exc}")


def _sanitize_shape_outline(value):
    if not isinstance(value, list):
        return None
    outline = []
    for pt in value:
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            try:
                nx = float(pt[0])
                ny = float(pt[1])
            except (TypeError, ValueError):
                continue
            outline.append([nx, ny])
    if len(outline) < 3:
        return None
    return outline


def _sanitize_segments(value):
    if not isinstance(value, list):
        return None
    cleaned = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        if "pos" in entry:
            pos = float(entry.get("pos", 0.5))
            span = float(entry.get("span", 0.05))
            start = pos - span / 2
            end = pos + span / 2
        else:
            start = float(entry.get("start", 0.0))
            end = float(entry.get("end", 0.0))
        start = max(0.0, min(1.0, start))
        end = max(0.0, min(1.0, end))
        if end <= start:
            continue
        width_ratio = float(entry.get("width_ratio", 0.1))
        cleaned.append({
            "name": name,
            "start": start,
            "end": end,
            "width_ratio": max(0.01, min(0.5, width_ratio)),
        })
    return cleaned or None


def load_blade_profile(path=BLADE_PROFILE_PATH):
    """
    Load blade appearance description from JSON so the detector
    knows what colour/length to expect.
    """
    profile = DEFAULT_BLADE_PROFILE.copy()
    profile["shape_outline"] = _sanitize_shape_outline(DEFAULT_SHAPE_OUTLINE)
    profile["segments"] = _sanitize_segments(DEFAULT_SEGMENTS)
    if not os.path.exists(path):
        _ensure_profile_file(path, profile)
        print(f"Blade profile missing - default template written to {path}")
        return profile

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: Could not read {path} ({exc}). Using defaults.")
        return profile

    if isinstance(data, dict):
        hsv = data.get("hsv_centre")
        if isinstance(hsv, (list, tuple)) and len(hsv) == 3:
            profile["hsv_centre"] = [
                _clamp(int(v), 0, 179 if i == 0 else 255)
                for i, v in enumerate(hsv)
            ]
        tol = data.get("tolerance")
        if isinstance(tol, (int, float)):
            profile["tolerance"] = _clamp(int(tol), 5, 90)
        min_len = data.get("min_length_px")
        if isinstance(min_len, (int, float)):
            profile["min_length_px"] = max(40, int(min_len))
        lf = data.get("length_factor")
        if isinstance(lf, (int, float)) and lf > 0:
            profile["length_factor"] = float(lf)
        if "shape_outline" in data:
            shape = _sanitize_shape_outline(data.get("shape_outline"))
            profile["shape_outline"] = shape
        if "segments" in data:
            profile["segments"] = _sanitize_segments(data.get("segments"))

    return profile


def format_profile(profile):
    hsv = profile.get("hsv_centre", DEFAULT_BLADE_PROFILE["hsv_centre"])
    tol = profile.get("tolerance", DEFAULT_BLADE_PROFILE["tolerance"])
    length = profile.get("min_length_px", DEFAULT_BLADE_PROFILE["min_length_px"])
    length_factor = profile.get("length_factor", DEFAULT_BLADE_PROFILE["length_factor"])
    shape = profile.get("shape_outline")
    shape_desc = f"shape:{len(shape)}pts" if shape else "shape:none"
    segs = profile.get("segments")
    seg_desc = f"segments:{len(segs)}" if segs else "segments:none"
    lf_desc = f"{length_factor:.1f}x forearm" if length_factor else "no ratio"
    return f"HSV {hsv} ±{tol} | min len {length}px | {lf_desc} | {shape_desc} | {seg_desc}"


# LANDMARK INDICES

NOSE = 0
LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12
LEFT_ELBOW = 13;    RIGHT_ELBOW = 14
LEFT_WRIST = 15;    RIGHT_WRIST = 16
LEFT_HIP = 23;      RIGHT_HIP = 24
LEFT_KNEE = 25;     RIGHT_KNEE = 26
LEFT_ANKLE = 27;    RIGHT_ANKLE = 28

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
    (11,12),(11,23),(12,24),(23,24),
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (23,25),(25,27),(27,29),(27,31),(29,31),
    (24,26),(26,28),(28,30),(28,32),(30,32),
]


# HELPERS

def calculate_angle(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    rad = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    ang = abs(rad * 180.0 / math.pi)
    return 360.0 - ang if ang > 180.0 else ang


def lm_to_px(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))


def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


def angle_between(p1, p2):
    """Angle of line p1->p2 in degrees."""
    return math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))


def angle_diff(a1, a2):
    """Smallest difference between two angles in degrees."""
    d = abs(a1 - a2) % 360
    return min(d, 360 - d)


def lerp_colour(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b-a)*t) for a, b in zip(c1, c2))


def clamp_rect(x, y, w, h, fw, fh):
    """Clamp a rectangle to frame bounds."""
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)
    return x1, y1, x2, y2


# BLADE DETECTOR - edge + line based, zero calibration

# Sensitivity presets: (canny_low, canny_high, hough_threshold, min_line_length)
SENSITIVITY = {
    "low":    (80, 200, 50, 80),   # Clean image, fewer false positives
    "medium": (50, 150, 40, 60),   # Balanced
    "high":   (30, 100, 30, 40),   # Noisy image, catches more but noisier
}


class BladeDetector:
    """
    Detects a sword blade as the longest straight line extending
    from the wrist area. No calibration needed.

    Pipeline:
      1. Get wrist + elbow from pose -> compute forearm direction
      2. Define a large search region (ROI) extending from wrist
         outward along the forearm direction
      3. Run Canny edge detection in the ROI
      4. Run Hough Line Transform to find straight line segments
      5. Score each line by: length, proximity to wrist, alignment
         with forearm direction (blade extends the arm)
      6. Best scoring line = the blade
      7. Determine tip (far end from wrist) and grip (near end)

    Also uses frame-to-frame smoothing to reduce jitter.
    """

    def __init__(self, profile=None):
        self.detected = False
        self.grip_pos = None          # (x, y) near wrist
        self.tip_pos = None           # (x, y) blade tip
        self.blade_angle = 0.0
        self.blade_length_px = 0
        self.confidence = 0.0         # 0-1 detection confidence
        self.expected_length_px = 0

        self.mid_pos = None               # midpoint for curved blade drawing
        self.sword_hand = "right"
        self.sensitivity = "medium"

        # Smoothing (reduces jitter)
        self._prev_tip = None
        self._prev_grip = None
        self._smooth = 0.4            # 0 = no smoothing, 1 = max smoothing
        self._lost_frames = 0         # Frames since last detection

        # Trail
        self.tip_trail = deque(maxlen=TRAIL_MAX)

        # Debug
        self.debug_roi = None         # (x1, y1, x2, y2)
        self.debug_edges = None       # Edge image for debug display
        self.debug_lines = []         # All candidate lines
        self.debug_arm_angle = 0
        self.debug_colour_mask = None
        self.debug_shape_poly = None
        self.segment_polys = []

        base_profile = profile if profile else DEFAULT_BLADE_PROFILE
        self.profile = dict(base_profile)
        self._shape_outline = self._parse_shape_outline(self.profile.get("shape_outline"))
        self._segments = self._parse_segments(self.profile.get("segments"))

    def update_profile(self, profile):
        """Replace appearance profile at runtime (reload JSON)."""
        base_profile = profile if profile else DEFAULT_BLADE_PROFILE
        self.profile = dict(base_profile)
        self._shape_outline = self._parse_shape_outline(self.profile.get("shape_outline"))
        self._segments = self._parse_segments(self.profile.get("segments"))
        self._prev_tip = None
        self._prev_grip = None
        self.tip_trail.clear()
        self.debug_shape_poly = None
        self.segment_polys = []
        print(f"Blade profile updated: {format_profile(self.profile)}")

    @staticmethod
    def _parse_shape_outline(outline):
        if not outline:
            return None
        pts = []
        for pt in outline:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                try:
                    pts.append((float(pt[0]), float(pt[1])))
                except (TypeError, ValueError):
                    continue
        if len(pts) < 3:
            return None
        return pts

    @staticmethod
    def _parse_segments(segments):
        if not segments:
            return None
        cleaned = []
        for seg in segments:
            try:
                name = str(seg.get("name"))
            except AttributeError:
                continue
            if not name:
                continue
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            if end <= start:
                continue
            width_ratio = float(seg.get("width_ratio", 0.1))
            cleaned.append({
                "name": name,
                "start": max(0.0, min(1.0, start)),
                "end": max(0.0, min(1.0, end)),
                "width_ratio": max(0.01, min(0.5, width_ratio)),
            })
        return cleaned or None

    @staticmethod
    def _curve_control(grip, mid, tip, max_offset_ratio=0.18):
        """Compute quadratic Bézier control point that passes through mid.
        Clamps the perpendicular offset to max_offset_ratio x chord length
        so false mid detections can't produce wild curves."""
        d_start = math.hypot(mid[0] - grip[0], mid[1] - grip[1])
        d_end   = math.hypot(tip[0] - mid[0],  tip[1] - mid[1])
        total   = d_start + d_end
        if total < 1e-3:
            return None
        t = max(0.05, min(0.95, d_start / total))
        denom = 2.0 * (1.0 - t) * t
        if abs(denom) < 1e-6:
            return None
        cx = (mid[0] - (1 - t) ** 2 * grip[0] - t ** 2 * tip[0]) / denom
        cy = (mid[1] - (1 - t) ** 2 * grip[1] - t ** 2 * tip[1]) / denom

        # Clamp: perpendicular distance from chord must not exceed max_offset
        chord_len = math.hypot(tip[0] - grip[0], tip[1] - grip[1])
        if chord_len > 1e-3:
            cdx = (tip[0] - grip[0]) / chord_len
            cdy = (tip[1] - grip[1]) / chord_len
            pdx, pdy = -cdy, cdx          # perpendicular unit vector
            g2c_x = cx - grip[0]
            g2c_y = cy - grip[1]
            along = g2c_x * cdx + g2c_y * cdy
            perp  = g2c_x * pdx + g2c_y * pdy
            max_off = max_offset_ratio * chord_len
            if abs(perp) > max_off:
                perp = math.copysign(max_off, perp)
                cx = grip[0] + along * cdx + perp * pdx
                cy = grip[1] + along * cdy + perp * pdy

        return (cx, cy)

    @staticmethod
    def _quad_pt(grip, control, tip, t):
        """Point on quadratic Bézier at parameter t."""
        u = 1.0 - t
        x = u * u * grip[0] + 2 * u * t * control[0] + t * t * tip[0]
        y = u * u * grip[1] + 2 * u * t * control[1] + t * t * tip[1]
        return (int(round(x)), int(round(y)))

    def detect(self, frame, wrist_px, elbow_px):
        """
        Find the blade in the frame.

        Args:
            frame:    BGR image
            wrist_px: (x, y) of the sword-hand wrist
            elbow_px: (x, y) of the sword-hand elbow

        Returns True if blade detected.
        """
        self.detected = False
        self.debug_lines = []
        self.debug_colour_mask = None
        self.debug_shape_poly = None
        self.segment_polys = []
        self.expected_length_px = 0

        if wrist_px is None or elbow_px is None:
            self._lost_frames += 1
            return False

        fh, fw = frame.shape[:2]

        #  Forearm direction
        arm_dx = wrist_px[0] - elbow_px[0]
        arm_dy = wrist_px[1] - elbow_px[1]
        arm_len = math.sqrt(arm_dx**2 + arm_dy**2)
        if arm_len < 10:
            self._lost_frames += 1
            return False

        arm_nx = arm_dx / arm_len  # Unit vector along forearm
        arm_ny = arm_dy / arm_len
        arm_angle = math.degrees(math.atan2(arm_ny, arm_nx))
        self.debug_arm_angle = arm_angle
        expected_len = self._expected_blade_length_px(arm_len)
        self.expected_length_px = expected_len

        #  Define search ROI
        # Large region extending outward from wrist along forearm direction
        # Also includes area to the sides (blade may not be perfectly aligned)
        roi_forward = 400   # How far past the wrist to search
        roi_behind = 50     # Small region behind wrist (cross-guard area)
        roi_width = 200     # Width perpendicular to forearm

        # Centre of ROI is ahead of the wrist
        cx = int(wrist_px[0] + arm_nx * (roi_forward / 2 - roi_behind))
        cy = int(wrist_px[1] + arm_ny * (roi_forward / 2 - roi_behind))

        # Simple axis-aligned bounding box (good enough for ROI)
        half_size = max(roi_forward, roi_width) // 2 + 50
        x1, y1, x2, y2 = clamp_rect(
            cx - half_size, cy - half_size,
            half_size * 2, half_size * 2, fw, fh
        )

        if x2 - x1 < 30 or y2 - y1 < 30:
            self._lost_frames += 1
            return False

        self.debug_roi = (x1, y1, x2, y2)

        #  Extract ROI and detect edges
        roi = frame[y1:y2, x1:x2]

        color_mask = self._build_colour_mask(roi)
        self.debug_colour_mask = color_mask.copy() if color_mask is not None else None

        roi_for_edges = roi
        if color_mask is not None:
            roi_for_edges = cv2.bitwise_and(roi, roi, mask=color_mask)

        gray = cv2.cvtColor(roi_for_edges, cv2.COLOR_BGR2GRAY)

        # Apply slight blur to reduce noise
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # Enhance contrast (helps with metallic blades)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Edge detection
        s = SENSITIVITY[self.sensitivity]
        canny_lo, canny_hi, hough_thresh, min_line_len = s

        edges = cv2.Canny(gray, canny_lo, canny_hi)

        # Dilate edges slightly to connect nearby fragments
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

        self.debug_edges = edges.copy()

        #  Hough Line Transform
        minLineLength = max(min_line_len, int(expected_len * 0.35))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=hough_thresh,
            minLineLength=minLineLength,
            maxLineGap=15,
        )

        if lines is None or len(lines) == 0:
            self._lost_frames += 1
            return False

        #  Score each line segment
        best_line = None
        best_score = 0

        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]

            # Convert from ROI coords to frame coords
            p1 = (lx1 + x1, ly1 + y1)
            p2 = (lx2 + x1, ly2 + y1)

            self.debug_lines.append((p1, p2))
            colour_ratio = None
            if color_mask is not None:
                colour_ratio = self._line_colour_ratio(color_mask, p1, p2, (x1, y1))

            # Line properties
            line_len = dist(p1, p2)
            min_pref = max(40, expected_len)
            if line_len < min_pref * 0.45:
                continue

            line_angle = angle_between(p1, p2)
            line_mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)

            # Distance from wrist to nearest endpoint
            d1 = dist(p1, wrist_px)
            d2 = dist(p2, wrist_px)
            min_wrist_dist = min(d1, d2)

            # Distance from wrist to line midpoint
            mid_wrist_dist = dist(line_mid, wrist_px)

            if d1 < d2:
                cand_grip, cand_tip = p1, p2
            else:
                cand_grip, cand_tip = p2, p1

            shape_ratio = self._shape_match_ratio(
                cand_grip, cand_tip, edges, (x1, y1)
            )

            #  Scoring
            score = 0

            # Length is the most important factor
            # Blades are typically the longest lines in the ROI
            score += line_len * 2.0
            if line_len > min_pref:
                score *= 1.1
            elif line_len < min_pref * 0.7:
                score *= 0.7

            # Alignment with forearm direction
            # The blade should roughly extend the forearm line
            # Allow wide tolerance (±60°) since blade angle varies a lot
            align = angle_diff(line_angle, arm_angle)
            # Also check opposite direction (line endpoints may be swapped)
            align = min(align, angle_diff(line_angle + 180, arm_angle))

            if align < 20:
                score *= 1.5    # Well aligned - strong bonus
            elif align < 40:
                score *= 1.2    # Decent alignment
            elif align < 60:
                score *= 1.0    # Acceptable
            else:
                score *= 0.3    # Poor alignment - heavy penalty

            # Proximity to wrist
            # One end should be near the wrist (it's being held)
            if min_wrist_dist < 80:
                score *= 1.5    # Close to wrist - good
            elif min_wrist_dist < 150:
                score *= 1.0    # Medium distance
            elif min_wrist_dist < 250:
                score *= 0.6    # Getting far
            else:
                score *= 0.2    # Too far from wrist

            # Colour adherence
            if colour_ratio is not None:
                if colour_ratio > 0.65:
                    score *= 1.6
                elif colour_ratio > 0.35:
                    score *= 1.2
                else:
                    score *= 0.4

            if shape_ratio is not None:
                if shape_ratio > 0.55:
                    score *= 1.7
                elif shape_ratio > 0.35:
                    score *= 1.25
                else:
                    score *= 0.45

            # Bonus for lines that are far from body centre
            # (blades extend outward, not across the body)
            if mid_wrist_dist > 100:
                score *= 1.1

            if score > best_score:
                best_score = score
                best_line = (p1, p2)

        if best_line is None:
            self._lost_frames += 1
            return False

        #  Determine grip (near wrist) and tip (far from wrist)
        p1, p2 = best_line
        d1 = dist(p1, wrist_px)
        d2 = dist(p2, wrist_px)

        if d1 < d2:
            raw_grip, raw_tip = p1, p2
        else:
            raw_grip, raw_tip = p2, p1

        #  Smooth positions (reduce jitter)
        if self._prev_tip and self._lost_frames < 5:
            s = self._smooth
            grip = (
                int(raw_grip[0] * (1-s) + self._prev_grip[0] * s),
                int(raw_grip[1] * (1-s) + self._prev_grip[1] * s),
            )
            tip = (
                int(raw_tip[0] * (1-s) + self._prev_tip[0] * s),
                int(raw_tip[1] * (1-s) + self._prev_tip[1] * s),
            )
        else:
            grip, tip = raw_grip, raw_tip

        self._prev_grip = grip
        self._prev_tip = tip
        self._lost_frames = 0

        self.grip_pos = grip
        self.tip_pos = tip
        self.blade_angle = angle_between(grip, tip)
        self.blade_length_px = dist(grip, tip)
        self.confidence = min(1.0, best_score / 1000)
        self.detected = True

        # Trail
        self.tip_trail.append((tip[0], tip[1], time.time()))
        self.debug_shape_poly = self._project_shape_polygon(grip, tip)
        self.segment_polys = self._build_segment_polys(grip, tip)

        return True

    def _build_colour_mask(self, roi_bgr):
        """Return HSV mask describing expected blade colour."""
        profile = getattr(self, "profile", None) or DEFAULT_BLADE_PROFILE
        centre = profile.get("hsv_centre")
        if not centre:
            return None

        tol = _clamp(int(profile.get("tolerance", 30)), 5, 90)
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        h, s, v = centre
        lower_s = _clamp(int(s) - tol, 0, 255)
        upper_s = _clamp(int(s) + tol, 0, 255)
        lower_v = _clamp(int(v) - tol, 0, 255)
        upper_v = _clamp(int(v) + tol, 0, 255)
        lower_h = int(h) - tol
        upper_h = int(h) + tol

        def _make_range(h_lo, h_hi):
            return (
                np.array([_clamp(h_lo, 0, 179), lower_s, lower_v], dtype=np.uint8),
                np.array([_clamp(h_hi, 0, 179), upper_s, upper_v], dtype=np.uint8),
            )

        if lower_h < 0:
            rng1 = _make_range(0, upper_h % 180)
            rng2 = _make_range(180 + lower_h, 179)
            mask = cv2.bitwise_or(cv2.inRange(hsv, *rng1), cv2.inRange(hsv, *rng2))
        elif upper_h > 179:
            rng1 = _make_range(0, (upper_h - 180))
            rng2 = _make_range(lower_h, 179)
            mask = cv2.bitwise_or(cv2.inRange(hsv, *rng1), cv2.inRange(hsv, *rng2))
        else:
            mask = cv2.inRange(hsv, *_make_range(lower_h, upper_h))

        if np.count_nonzero(mask) == 0:
            return None

        mask = cv2.medianBlur(mask, 5)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        return mask

    @staticmethod
    def _line_colour_ratio(mask, p1, p2, offset):
        if mask is None:
            return None
        ox, oy = offset
        max_x = mask.shape[1] - 1
        max_y = mask.shape[0] - 1
        samples = 0
        hits = 0
        steps = max(10, int(dist(p1, p2) // 5))
        for i in range(steps + 1):
            t = i / max(steps, 1)
            x = int(round(p1[0] + (p2[0] - p1[0]) * t)) - ox
            y = int(round(p1[1] + (p2[1] - p1[1]) * t)) - oy
            if 0 <= x <= max_x and 0 <= y <= max_y:
                samples += 1
                if mask[y, x] > 0:
                    hits += 1
        if samples == 0:
            return 0.0
        return hits / samples

    def _expected_blade_length_px(self, forearm_len):
        base = max(40, self.profile.get("min_length_px", 80))
        factor = float(self.profile.get("length_factor", 0) or 0)
        dynamic = forearm_len * factor if factor > 0 else 0
        return max(base, dynamic)

    def _project_shape_polygon(self, grip, tip):
        if self._shape_outline is None or grip is None or tip is None:
            return None
        dx = tip[0] - grip[0]
        dy = tip[1] - grip[1]
        length = math.hypot(dx, dy)
        if length < 10:
            return None
        dir_x = dx / length
        dir_y = dy / length
        perp_x = -dir_y
        perp_y = dir_x
        pts = []
        for nx, ny in self._shape_outline:
            world_x = grip[0] + dir_x * (nx * length) + perp_x * (ny * length)
            world_y = grip[1] + dir_y * (nx * length) + perp_y * (ny * length)
            pts.append((world_x, world_y))
        return pts if len(pts) >= 3 else None

    def _shape_match_ratio(self, grip, tip, edges_roi, roi_origin):
        if self._shape_outline is None or edges_roi is None:
            return None
        poly = self._project_shape_polygon(grip, tip)
        if not poly:
            return None
        x0, y0 = roi_origin
        h, w = edges_roi.shape[:2]
        roi_pts = []
        for x, y in poly:
            rx = int(round(x - x0))
            ry = int(round(y - y0))
            roi_pts.append([
                _clamp(rx, -w, w * 2),
                _clamp(ry, -h, h * 2),
            ])
        roi_arr = np.array(roi_pts, dtype=np.int32)
        mask = np.zeros_like(edges_roi, dtype=np.uint8)
        cv2.fillPoly(mask, [roi_arr], 255)
        filled = cv2.countNonZero(mask)
        if filled < 20:
            return None
        overlap = cv2.countNonZero(cv2.bitwise_and(mask, edges_roi))
        return overlap / filled if filled else None

    def _build_segment_polys(self, grip, tip):
        if not self._segments or not grip or not tip:
            return []
        dx = tip[0] - grip[0]
        dy = tip[1] - grip[1]
        length = math.hypot(dx, dy)
        if length < 10:
            return []
        dir_x = dx / length
        dir_y = dy / length
        perp_x = -dir_y
        perp_y = dir_x
        polys = []
        for seg in self._segments:
            start = seg["start"]
            end = seg["end"]
            if end <= start:
                continue
            half_w = seg["width_ratio"] * length / 2.0
            start_vec = (
                grip[0] + dir_x * (start * length),
                grip[1] + dir_y * (start * length),
            )
            end_vec = (
                grip[0] + dir_x * (end * length),
                grip[1] + dir_y * (end * length),
            )
            offset = (perp_x * half_w, perp_y * half_w)
            poly = [
                (start_vec[0] + offset[0], start_vec[1] + offset[1]),
                (end_vec[0] + offset[0], end_vec[1] + offset[1]),
                (end_vec[0] - offset[0], end_vec[1] - offset[1]),
                (start_vec[0] - offset[0], start_vec[1] - offset[1]),
            ]
            center = (
                (start_vec[0] + end_vec[0]) / 2,
                (start_vec[1] + end_vec[1]) / 2,
            )
            polys.append({"name": seg["name"], "points": poly, "center": center})
        return polys

    def draw(self, frame, show_trail=True, show_debug=False):
        """Draw the detected blade and optional debug info."""
        fh, fw = frame.shape[:2]

        #  Debug: ROI box + candidate lines
        if show_debug:
            # ROI rectangle
            if self.debug_roi:
                x1, y1, x2, y2 = self.debug_roi
                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (40, 80, 40), 1, cv2.LINE_AA)

            # All candidate lines (dim)
            for p1, p2 in self.debug_lines:
                cv2.line(frame, p1, p2, (40, 40, 80), 1, cv2.LINE_AA)

            # Shape polygon overlay
            if self.debug_shape_poly:
                pts = np.array([
                    (int(_clamp(px, 0, fw-1)), int(_clamp(py, 0, fh-1)))
                    for px, py in self.debug_shape_poly
                ], dtype=np.int32)
                if len(pts) >= 3:
                    cv2.polylines(frame, [pts], True,
                                  (180, 140, 80), 1, cv2.LINE_AA)

            # Segment boxes
            if self.segment_polys:
                for seg in self.segment_polys:
                    pts = np.array([
                        (int(_clamp(px, 0, fw-1)), int(_clamp(py, 0, fh-1)))
                        for px, py in seg["points"]
                    ], dtype=np.int32)
                    cv2.polylines(frame, [pts], True, (90, 180, 200), 1, cv2.LINE_AA)
                    cx, cy = int(seg["center"][0]), int(seg["center"][1])
                    cv2.putText(frame, seg["name"], (cx - 20, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (90, 180, 200), 1, cv2.LINE_AA)

            # Edge detection view in corner
            if self.debug_edges is not None:
                eh, ew = self.debug_edges.shape
                scale = min(fw // 5, ew) / max(ew, 1)
                mini_w = int(ew * scale)
                mini_h = int(eh * scale)
                if mini_w > 10 and mini_h > 10:
                    mini = cv2.resize(self.debug_edges, (mini_w, mini_h))
                    mini_bgr = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
                    mini_bgr[:, :, 1] = cv2.add(
                        mini_bgr[:, :, 1], mini_bgr[:, :, 0] // 2)
                    if self.debug_colour_mask is not None:
                        mask_small = cv2.resize(
                            self.debug_colour_mask, (mini_w, mini_h),
                            interpolation=cv2.INTER_LINEAR
                        )
                        mask_col = cv2.applyColorMap(mask_small, cv2.COLORMAP_SUMMER)
                        mini_bgr = cv2.addWeighted(mini_bgr, 0.6, mask_col, 0.4, 0)
                    frame[0:mini_h, fw-mini_w:fw] = mini_bgr

        if not self.detected:
            return frame

        #  Blade trail
        if show_trail and len(self.tip_trail) > 1:
            now = time.time()
            pts = list(self.tip_trail)
            for i in range(1, len(pts)):
                age = now - pts[i][2]
                if age > 2.5:
                    continue
                alpha = max(0, 1.0 - age / 2.5)
                thick = max(1, int(4 * alpha))
                col = lerp_colour((30, 50, 80), (100, 220, 255), alpha)
                t1 = (pts[i-1][0], pts[i-1][1])
                t2 = (pts[i][0], pts[i][1])
                if (0 <= t1[0] < fw and 0 <= t1[1] < fh and
                        0 <= t2[0] < fw and 0 <= t2[1] < fh):
                    cv2.line(frame, t1, t2, col, thick, cv2.LINE_AA)

        #  Blade line (curved if mid_pos available, straight otherwise)
        if self.grip_pos and self.tip_pos:
            control = self._curve_control(self.grip_pos, self.mid_pos, self.tip_pos) \
                      if self.mid_pos else None
            if control:
                steps = 40
                prev = self.grip_pos
                for i in range(1, steps + 1):
                    cur = self._quad_pt(self.grip_pos, control, self.tip_pos, i / steps)
                    cv2.line(frame, prev, cur, (60, 80, 100), 6, cv2.LINE_AA)
                    prev = cur
                prev = self.grip_pos
                for i in range(1, steps + 1):
                    cur = self._quad_pt(self.grip_pos, control, self.tip_pos, i / steps)
                    cv2.line(frame, prev, cur, BLADE_COLOUR, 2, cv2.LINE_AA)
                    prev = cur
            else:
                cv2.line(frame, self.grip_pos, self.tip_pos,
                         (60, 80, 100), 6, cv2.LINE_AA)
                cv2.line(frame, self.grip_pos, self.tip_pos,
                         BLADE_COLOUR, 2, cv2.LINE_AA)

            # Grip
            cv2.circle(frame, self.grip_pos, 6, (0, 180, 255),
                       -1, cv2.LINE_AA)

            # Tip with glow
            if 0 <= self.tip_pos[0] < fw and 0 <= self.tip_pos[1] < fh:
                overlay = frame.copy()
                cv2.circle(overlay, self.tip_pos, 14,
                           BLADE_TIP_COLOUR, -1)
                cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                cv2.circle(frame, self.tip_pos, 5,
                           BLADE_TIP_COLOUR, -1, cv2.LINE_AA)

            # Label
            mx = (self.grip_pos[0] + self.tip_pos[0]) // 2
            my = (self.grip_pos[1] + self.tip_pos[1]) // 2
            label = f"{self.blade_angle:.0f}° | {self.blade_length_px:.0f}px"
            cv2.putText(frame, label, (mx + 10, my - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        BLADE_TIP_COLOUR, 1, cv2.LINE_AA)

        return frame

    def clear_trail(self):
        self.tip_trail.clear()

    def toggle_hand(self):
        self.sword_hand = "left" if self.sword_hand == "right" else "right"
        self.clear_trail()
        self._prev_tip = None
        self._prev_grip = None
        return self.sword_hand

    def set_sensitivity(self, level):
        self.sensitivity = level
        return level


# YOLO BLADE DETECTOR

class YoloBladeDetector:
    """
    Runs the trained YOLOv8 blade-segment model on each frame.
    Derives grip (guard box centre) and tip (tip_top20 box centre).
    Falls back gracefully when either segment is missing.
    """

    SEGMENT_COLOURS = {
        "guard":      (0,   160, 255),
        "front_span": (100, 200, 255),
        "mid_blade":  (0,   230, 160),
        "tip_top20":  (80,  220, 255),
        "back_20":    (200, 120, 255),
    }

    # Shrink raw YOLO boxes toward their centre before storing.
    # Tighter boxes -> better far-edge-point accuracy for grip and tip.
    _BOX_SHRINK = {
        "tip_top20": 0.55,
        "guard":     0.60,
    }

    def __init__(self, model_path, conf=YOLO_CONF_THRESHOLD):
        self.model = _UltralyticsYOLO(model_path)
        self.conf = conf
        self.all_detections = []   # [{"name", "bbox":[x1,y1,x2,y2], "conf", "centre"}]
        self.grip_pos = None
        self.tip_pos  = None
        self.mid_pos  = None       # mid_blade centre for curve drawing
        self.blade_angle    = 0.0
        self.blade_length_px = 0.0
        self.detected = False
        self._smooth  = 0.35
        self._prev_grip  = None
        self._prev_tip   = None
        self._prev_mid   = None
        self._prev_guard = None
        self._lost_frames = 0
        print(f"YOLO blade model loaded: {model_path}")

    @staticmethod
    def _shrink_box(bbox, ratio):
        """Scale a bbox toward its centre by ratio (e.g. 0.6 = 60% of original size)."""
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        hw = (x2 - x1) / 2.0 * ratio
        hh = (y2 - y1) / 2.0 * ratio
        return [int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)]

    @staticmethod
    def _far_edge_point(bbox, reference):
        """
        Return the midpoint of the edge of bbox that is FARTHEST from reference.
        Used to push tip to the outer edge of tip_top20 and grip to the
        outer edge of the guard (away from the blade).
        """
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = cx - reference[0], cy - reference[1]
        if abs(dx) >= abs(dy):
            return (x2, int((y1 + y2) / 2)) if dx > 0 else (x1, int((y1 + y2) / 2))
        else:
            return (int((x1 + x2) / 2), y2) if dy > 0 else (int((x1 + x2) / 2), y1)

    def detect(self, frame, wrist_px=None):
        self.detected = False
        self.all_detections = []

        # ByteTrack: persist=True keeps track IDs consistent across frames.
        # Falls back to plain detect() if the config file is missing.
        if os.path.exists(BYTETRACK_CONFIG):
            results = self.model.track(
                frame, verbose=False, conf=self.conf, iou=0.4, imgsz=YOLO_LIVE_IMGSZ,
                tracker=BYTETRACK_CONFIG, persist=True,
            )[0]
        else:
            results = self.model(frame, verbose=False, conf=self.conf, iou=0.4, imgsz=YOLO_LIVE_IMGSZ)[0]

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

        # Need a tip source: direct detection, front_span estimate, or persisted tip.
        # front_span (15-85% of blade) is reliably detected even when tip is dark/blurred.
        has_tip_source = all_tips or all_fronts or (self._prev_tip and self._lost_frames < 8)
        if not has_tip_source:
            self._lost_frames += 1
            return False

        # Pick the guard closest to the wrist (avoids opponent's sword / wall hits)
        if all_guards:
            if wrist_px:
                near = [g for g in all_guards
                        if math.hypot(g["centre"][0] - wrist_px[0],
                                      g["centre"][1] - wrist_px[1]) < 350]
                guard = min(near or all_guards,
                            key=lambda g: math.hypot(g["centre"][0] - wrist_px[0],
                                                     g["centre"][1] - wrist_px[1]))
            else:
                guard = max(all_guards, key=lambda g: g["conf"])
            self._prev_guard = guard["centre"]
            guard_centre = guard["centre"]
            guard_bbox   = guard["bbox"]
        elif self._prev_guard and self._lost_frames < 12:
            # Guard briefly occluded - use last known position
            guard_centre = self._prev_guard
            cx, cy = guard_centre
            r = 30
            guard_bbox = [cx - r, cy - r, cx + r, cy + r]
        else:
            self._lost_frames += 1
            return False

        mid_box    = max(all_mids, key=lambda m: m["conf"]) if all_mids else None
        mid_centre = mid_box["centre"] if mid_box else None

        # Persist mid_pos for up to 12 frames so curve doesn't snap to straight
        if mid_centre:
            self._prev_mid = mid_centre
        elif self._prev_mid and self._lost_frames < 12:
            mid_centre = self._prev_mid

        # Resolve tip: direct detection -> front_span far edge -> persisted tip
        if all_tips:
            tip_box = max(all_tips,
                          key=lambda t: math.hypot(t["centre"][0] - guard_centre[0],
                                                   t["centre"][1] - guard_centre[1]))
            tip_ref  = mid_centre if mid_centre else guard_centre
            raw_tip  = self._far_edge_point(tip_box["bbox"], tip_ref)
        elif all_fronts:
            # Tip not visible - use the far edge of front_span as an estimate
            best_front = max(all_fronts,
                             key=lambda f: math.hypot(f["centre"][0] - guard_centre[0],
                                                      f["centre"][1] - guard_centre[1]))
            raw_tip = self._far_edge_point(best_front["bbox"], guard_centre)
        else:
            # Coast on last known tip (persisted for up to 8 frames above)
            raw_tip = self._prev_tip

        grip_ref = mid_centre if mid_centre else raw_tip
        raw_grip = self._far_edge_point(guard_bbox, grip_ref)
        self.mid_pos = mid_centre

        if self._prev_tip and self._lost_frames < 5:
            s = self._smooth
            grip = (
                int(raw_grip[0] * (1 - s) + self._prev_grip[0] * s),
                int(raw_grip[1] * (1 - s) + self._prev_grip[1] * s),
            )
            tip = (
                int(raw_tip[0] * (1 - s) + self._prev_tip[0] * s),
                int(raw_tip[1] * (1 - s) + self._prev_tip[1] * s),
            )
        else:
            grip, tip = raw_grip, raw_tip

        self._prev_grip   = grip
        self._prev_tip    = tip
        self._lost_frames = 0

        self.grip_pos        = grip
        self.tip_pos         = tip
        self.blade_angle     = angle_between(grip, tip)
        self.blade_length_px = dist(grip, tip)
        self.detected        = True
        return True

    def draw_boxes(self, frame):
        """Draw coloured bounding boxes for every detected segment."""
        for det in self.all_detections:
            x1, y1, x2, y2 = det["bbox"]
            name   = det["name"]
            conf   = det["conf"]
            colour = self.SEGMENT_COLOURS.get(name, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)
            label = f"{name} {conf:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
        return frame


# POSE ANALYSER

class PoseAnalyser:
    def __init__(self, model_path, min_detect=0.5, min_track=0.5):
        self.landmarks     = None   # fencer landmarks
        self.all_landmarks = []     # all detected poses this frame
        self._frame_ts     = 0
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=min_detect,
            min_pose_presence_confidence=min_track,
            min_tracking_confidence=min_track,
            num_poses=2,            # detect fencer + opponent
        )
        self.landmarker = PoseLandmarker.create_from_options(options)

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.time() * 1000)
        if ts <= self._frame_ts:
            ts = self._frame_ts + 1
        self._frame_ts = ts
        result = self.landmarker.detect_for_video(mp_image, self._frame_ts)
        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            self.all_landmarks = result.pose_landmarks
            self.landmarks     = result.pose_landmarks[0]
            return True
        self.all_landmarks = []
        self.landmarks     = None
        return False

    def identify_poses(self, frame_w, frame_h, wrist_px):
        """
        Returns (fencer_lm, opponent_lm) by finding which detected pose
        has a wrist closest to the detected sword guard wrist position.
        Returns (first_pose, None) if only one person detected.
        """
        if len(self.all_landmarks) < 2:
            return self.landmarks, None

        if wrist_px is None:
            return self.all_landmarks[0], self.all_landmarks[1]

        def wrist_dist(lm_list):
            best = float('inf')
            for idx in (RIGHT_WRIST, LEFT_WRIST):
                if idx < len(lm_list):
                    lm = lm_list[idx]
                    if getattr(lm, 'visibility', 1.0) > 0.4:
                        px = lm_to_px(lm, frame_w, frame_h)
                        d  = math.hypot(px[0] - wrist_px[0], px[1] - wrist_px[1])
                        best = min(best, d)
            return best

        dists = [wrist_dist(lm) for lm in self.all_landmarks]
        if dists[0] <= dists[1]:
            return self.all_landmarks[0], self.all_landmarks[1]
        else:
            return self.all_landmarks[1], self.all_landmarks[0]

    def get_point(self, frame_w, frame_h, idx):
        """Get pixel position of a landmark, or None if not visible."""
        if not self.landmarks or idx >= len(self.landmarks):
            return None
        lm = self.landmarks[idx]
        if getattr(lm, 'visibility', 1.0) < 0.4:
            return None
        return lm_to_px(lm, frame_w, frame_h)

    def get_wrist_elbow(self, frame_w, frame_h, hand="right", mirror=False):
        """Get wrist and elbow positions for the specified hand."""
        if mirror:
            hand = "left" if hand == "right" else "right"
        if hand == "right":
            w_idx, e_idx = RIGHT_WRIST, RIGHT_ELBOW
        else:
            w_idx, e_idx = LEFT_WRIST, LEFT_ELBOW
        return self.get_point(frame_w, frame_h, w_idx), \
               self.get_point(frame_w, frame_h, e_idx)

    def draw_skeleton(self, frame, show_debug=False,
                      hand="right", mirror=False):
        if not self.landmarks:
            return frame
        h, w, _ = frame.shape
        lm = self.landmarks

        for s_idx, e_idx in POSE_CONNECTIONS:
            if s_idx < len(lm) and e_idx < len(lm):
                v1 = getattr(lm[s_idx], 'visibility', 1.0)
                v2 = getattr(lm[e_idx], 'visibility', 1.0)
                if v1 > 0.5 and v2 > 0.5:
                    p1 = lm_to_px(lm[s_idx], w, h)
                    p2 = lm_to_px(lm[e_idx], w, h)
                    cv2.line(frame, p1, p2, SKELETON_COLOUR, 3, cv2.LINE_AA)

        for i, landmark in enumerate(lm):
            if getattr(landmark, 'visibility', 1.0) > 0.5:
                px = lm_to_px(landmark, w, h)
                cv2.circle(frame, px, 4, LANDMARK_COLOUR, -1, cv2.LINE_AA)

        # Highlight sword wrist
        wrist, _ = self.get_wrist_elbow(w, h, hand=hand, mirror=mirror)
        if wrist:
            cv2.circle(frame, wrist, 12, WRIST_COLOUR, 2, cv2.LINE_AA)
            ov = frame.copy()
            cv2.circle(ov, wrist, 12, WRIST_COLOUR, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.3, frame, 0.7, 0, frame)

        if show_debug:
            frame = self._draw_debug(frame)

        return frame

    def _draw_debug(self, frame):
        if not self.landmarks or len(self.landmarks) < 33:
            return frame
        h, w, _ = frame.shape
        lm = self.landmarks

        def pt(i):
            return (lm[i].x, lm[i].y)

        angles = {
            'R.Elbow': calculate_angle(pt(RIGHT_SHOULDER), pt(RIGHT_ELBOW), pt(RIGHT_WRIST)),
            'L.Elbow': calculate_angle(pt(LEFT_SHOULDER), pt(LEFT_ELBOW), pt(LEFT_WRIST)),
            'R.Knee': calculate_angle(pt(RIGHT_HIP), pt(RIGHT_KNEE), pt(RIGHT_ANKLE)),
            'L.Knee': calculate_angle(pt(LEFT_HIP), pt(LEFT_KNEE), pt(LEFT_ANKLE)),
            'R.Shoulder': calculate_angle(pt(RIGHT_ELBOW), pt(RIGHT_SHOULDER), pt(RIGHT_HIP)),
        }

        sw = abs(lm[RIGHT_SHOULDER].x - lm[LEFT_SHOULDER].x)
        fw_ = abs(lm[RIGHT_ANKLE].x - lm[LEFT_ANKLE].x)
        angles['Stance'] = fw_ / max(sw, 0.001)

        y = 60
        for k, v in angles.items():
            cv2.putText(frame, f"{k}: {v:.1f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (200, 200, 200), 1, cv2.LINE_AA)
            y += 16

        return frame

    def close(self):
        self.landmarker.close()


# HUD

def draw_hud(frame, fps, show_fps, show_debug, show_trail,
             pose_ok, blade_ok, blade, yolo_ok=False, yolo_active=False,
             recording=False):
    h, w, _ = frame.shape

    # Top bar
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 44), (10, 10, 12), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "HEMA Sabre Coach | Auto Blade Tracking",
                (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 164, 78), 1, cv2.LINE_AA)

    # Recording indicator
    if recording:
        cv2.circle(frame, (w - 18, 58), 7, (0, 0, 220), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w - 50, 63),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 220), 1, cv2.LINE_AA)

    # Info line
    profile = getattr(blade, "profile", DEFAULT_BLADE_PROFILE)
    pref_len = int(blade.expected_length_px or
                   profile.get("min_length_px", DEFAULT_BLADE_PROFILE["min_length_px"]))
    pref_hue = int((profile.get("hsv_centre") or DEFAULT_BLADE_PROFILE["hsv_centre"])[0])
    length_factor = profile.get("length_factor", DEFAULT_BLADE_PROFILE["length_factor"])
    info = f"Hand: {blade.sword_hand.upper()} | Sensitivity: {blade.sensitivity.capitalize()}"
    info += f" | Hue~{pref_hue} | Len>={pref_len}px (~{length_factor:.1f}x forearm)"
    if blade.detected:
        info += f" | Angle: {blade.blade_angle:.0f}° | Len: {blade.blade_length_px:.0f}px"
    cv2.putText(frame, info, (10, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 170, 150), 1, cv2.LINE_AA)

    # Right status
    sx = w - 10
    items = []
    if pose_ok:
        items.append(("BODY", (0, 200, 100)))
    else:
        items.append(("NO BODY", (0, 0, 180)))

    if blade_ok:
        items.append(("BLADE", (255, 220, 120)))
    else:
        items.append(("NO BLADE", (80, 80, 80)))

    if yolo_active:
        if yolo_ok:
            items.append(("YOLO", (0, 230, 160)))
        else:
            items.append(("YOLO-", (80, 80, 80)))
    else:
        items.append(("YOLO OFF", (60, 60, 60)))

    xc = sx
    for text, col in reversed(items):
        ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        xc -= ts[0] + 12
        cv2.putText(frame, text, (xc, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    if show_fps:
        cv2.putText(frame, f"FPS: {fps:.0f}", (xc - 80, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

    # Bottom bar
    ov2 = frame.copy()
    cv2.rectangle(ov2, (0, h-28), (w, h), (10, 10, 12), -1)
    cv2.addWeighted(ov2, 0.75, frame, 0.25, 0, frame)

    helps = [
        "Q=Quit", "S=Screenshot", "F=FPS",
        f"D=Debug({'ON' if show_debug else 'OFF'})",
        f"T=Trail({'ON' if show_trail else 'OFF'})",
        "C=Clear",
        f"L=Hand({blade.sword_hand})",
        f"1/2/3=Sens({blade.sensitivity})",
        "P=Reload profile",
        f"Y=YOLO({'ON' if yolo_active else 'OFF'})",
        f"V=Rec({'ON' if recording else 'OFF'})",
    ]
    cv2.putText(frame, " | ".join(helps), (10, h-9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (110, 110, 110), 1, cv2.LINE_AA)

    return frame


# HIT DETECTOR

# Landmark indices used to build the opponent body hull
_BODY_HULL_INDICES = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
HIT_FRAMES_DIR = Path("Hit_frames")
HIT_LOG_PATH   = Path("hits_log.csv")


def _build_body_hull(lm_list, frame_w, frame_h, padding=20):
    """
    Returns a convex hull polygon (numpy array) from the opponent's visible
    pose landmarks, expanded outward by `padding` pixels.
    Returns None if too few landmarks are visible.
    """
    pts = []
    for idx in _BODY_HULL_INDICES:
        if idx < len(lm_list):
            lm = lm_list[idx]
            if getattr(lm, 'visibility', 1.0) > 0.35:
                pts.append(lm_to_px(lm, frame_w, frame_h))
    if len(pts) < 4:
        return None
    arr  = np.array(pts, dtype=np.float32)
    hull = cv2.convexHull(arr.reshape(-1, 1, 2))
    # Expand hull outward by padding pixels
    cx   = float(arr[:, 0].mean())
    cy   = float(arr[:, 1].mean())
    expanded = []
    for pt in hull:
        x, y = float(pt[0][0]), float(pt[0][1])
        dx   = x - cx
        dy   = y - cy
        dist = math.hypot(dx, dy)
        if dist > 0:
            x += dx / dist * padding
            y += dy / dist * padding
        expanded.append([[x, y]])
    return np.array(expanded, dtype=np.int32)


def _draw_opponent_hull(frame, hull, flash_frames):
    """Draw the opponent body outline. Turns red during a hit flash."""
    if hull is None:
        return frame
    if flash_frames > 0:
        colour = (0, 0, 220)
        thick  = 3
    else:
        colour = (0, 200, 80)
        thick  = 2
    cv2.polylines(frame, [hull], isClosed=True, color=colour,
                  thickness=thick, lineType=cv2.LINE_AA)
    ov = frame.copy()
    if flash_frames > 0:
        cv2.fillPoly(ov, [hull], (0, 0, 180))
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
    return frame


class HitDetector:
    """
    Detects when the blade tip enters the opponent's body hull.
    Debounces so each contact registers once until the tip leaves.
    Logs hits to CSV and saves a screenshot per hit.
    """

    def __init__(self):
        self.in_contact  = False
        self.hit_count   = 0
        self.flash_frames = 0
        self.hit_point   = None
        HIT_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        if not HIT_LOG_PATH.exists():
            HIT_LOG_PATH.write_text("hit_no,timestamp,frame_saved\n")

    def draw_hit_marker(self, frame):
        """Draw an X at the hit point while flash is active."""
        if self.flash_frames <= 0 or self.hit_point is None:
            return frame
        x, y  = self.hit_point
        size  = 22
        thick = 4
        col   = (0, 0, 255)
        cv2.line(frame, (x - size, y - size), (x + size, y + size), col, thick, cv2.LINE_AA)
        cv2.line(frame, (x + size, y - size), (x - size, y + size), col, thick, cv2.LINE_AA)
        cv2.circle(frame, (x, y), size + 4, col, 2, cv2.LINE_AA)
        return frame

    def check(self, tip_pos, hull, frame, frame_no):
        """
        Call every frame. Returns True if a NEW hit was just registered.
        Updates self.flash_frames for visual feedback.
        """
        if self.flash_frames > 0:
            self.flash_frames -= 1

        if hull is None or tip_pos is None:
            self.in_contact = False
            return False

        inside = cv2.pointPolygonTest(hull, (float(tip_pos[0]), float(tip_pos[1])), False)

        if inside >= 0:
            if not self.in_contact:
                self.in_contact   = True
                self.hit_count   += 1
                self.hit_point    = tip_pos
                self.flash_frames = 45    # ~1.5 seconds at 30fps

                ts        = time.strftime("%Y%m%d_%H%M%S")
                img_name  = f"hit_{self.hit_count:04d}_{ts}.jpg"
                img_path  = HIT_FRAMES_DIR / img_name
                cv2.imwrite(str(img_path), frame)

                with open(HIT_LOG_PATH, "a") as f:
                    f.write(f"{self.hit_count},{ts},{img_name}\n")

                print(f"  HIT #{self.hit_count} recorded -> {img_name}")
                return True
        else:
            self.in_contact = False

        return False


# CAMERA CAPTURE THREAD

class CaptureThread:
    """
    Reads frames from the camera on a background thread so the main
    processing loop always gets the LATEST frame rather than working
    through a queue of stale ones.  Eliminates the lag that builds up
    when processing is slower than the camera frame rate.
    """
    def __init__(self, cap):
        self._cap   = cap
        self._frame = None
        self._lock  = threading.Lock()
        self._stop  = False
        self._t     = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)  # brief yield on failed read to avoid CPU spin

    def read(self):
        with self._lock:
            return self._frame is not None, (
                self._frame.copy() if self._frame is not None else None)

    def stop(self):
        self._stop = True
        self._t.join(timeout=1.0)


# MAIN

def main():
    print("=" * 60)
    print(" HEMA Sabre Coach - Automatic Blade Tracking")
    print(" No calibration needed - just pick up the sword")
    print("=" * 60)
    print(f" Camera: {CAMERA_INDEX}  ({CAMERA_WIDTH}x{CAMERA_HEIGHT})")
    print("-" * 60)
    print(" Models folder:  models/")
    print("   blade_detector.pt  <- rename best.pt from Kaggle and drop here")
    print("   pose_full.task     <- auto-downloaded on first run")
    print("   bytetrack.yaml     <- already present (ByteTrack tracker)")
    print("   threat_detector.pt <- optional fine-tune base (HuggingFace)")
    print(f" Blade model: {os.path.basename(YOLO_MODEL_PATH)}"
          f"  ({'FOUND' if os.path.exists(YOLO_MODEL_PATH) else 'NOT FOUND - edge detection only'})")
    print(f" ByteTrack  : {'ENABLED' if os.path.exists(BYTETRACK_CONFIG) else 'config missing'}")
    print("-" * 60)
    print(" Just hold the sabre and the blade appears automatically.")
    print()
    print(" Controls:")
    print("   Q=Quit   S=Screenshot   F=FPS   D=Debug view")
    print("   T=Trail  C=Clear trail  L=Swap hand")
    print("   1=Low sensitivity   2=Medium   3=High")
    print("   P=Reload blade profile (after editing blade_calibration.json)")
    print("=" * 60)
    print()

    pose_path = download_model(POSE_MODEL)

    cap = None
    for backend, bname in [(cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")]:
        c = cv2.VideoCapture(CAMERA_INDEX, backend)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            c.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
            ok, _ = c.read()
            if ok:
                cap = c
                print(f"Camera [{CAMERA_INDEX}] HD USB Camera ({bname})")
                break
            c.release()
    if cap is None:
        print(f"ERROR: Cannot open camera {CAMERA_INDEX}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)   # 1 = manual on MSMF
    cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)
    cap.set(cv2.CAP_PROP_GAIN, CAMERA_GAIN)

    # Auto-brightness calibration
    # Target mean pixel brightness 80-160. Ramp gain first (no FPS cost),
    # then relax exposure one stop at a time only if gain maxes out.
    BRIGHTNESS_LOW  = 80
    BRIGHTNESS_HIGH = 160
    GAIN_MAX        = 200
    EXPOSURE_MAX    = -3   # -3 = ~125ms; going higher kills FPS badly

    def _mean_brightness(cap, n=5):
        for _ in range(n):          # burn frames for camera to settle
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
            cap.set(cv2.CAP_PROP_GAIN, gain)
        else:
            print("  Warning: could not reach target brightness - running anyway.")
            break
        brightness = _mean_brightness(cap)
        print(f"  Brightness: {brightness:.0f}  (exp={exp}, gain={gain})")

    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}  "
          f"exp={exp}  gain={gain}  brightness~{brightness:.0f}")

    pose        = PoseAnalyser(pose_path, MIN_DETECTION_CONF, MIN_TRACKING_CONF)
    hit_detector = HitDetector()
    blade_profile = load_blade_profile(BLADE_PROFILE_PATH)
    blade = BladeDetector(profile=blade_profile)

    # Load YOLO detector if available and weights exist
    yolo_detector = None
    yolo_active = False
    if _YOLO_AVAILABLE and os.path.exists(YOLO_MODEL_PATH):
        try:
            yolo_detector = YoloBladeDetector(YOLO_MODEL_PATH, conf=YOLO_CONF_THRESHOLD)
            yolo_active = True
        except Exception as exc:
            print(f"WARNING: Could not load YOLO model: {exc}")
    else:
        if not _YOLO_AVAILABLE:
            print("INFO: ultralytics not installed - using edge detection only.")
        else:
            print(f"INFO: YOLO weights not found at {YOLO_MODEL_PATH} - using edge detection only.")

    print("PoseLandmarker ready")
    print(f"Sword hand: {blade.sword_hand}  |  Sensitivity: {blade.sensitivity}")
    print(f"Blade profile: {format_profile(blade.profile)}")
    print(f"Edit {BLADE_PROFILE_PATH} to change colour/length/shape, "
          "then press P to reload while running.")
    print("Use blade_color_picker.py and blade_shape_calibrator.py "
          "to capture HSV + outline from screenshots.")
    print("\nPick up your sabre - blade tracking is automatic.\n")

    show_fps = True
    show_debug = False
    show_trail = True
    sc_count = 0
    prev_time = time.time()
    fps = 0.0
    recording = False
    video_writer = None
    fencer_anchor = None
    frame_count = 0
    capture = CaptureThread(cap)

    try:
        while True:
            ret, frame = capture.read()
            if not ret or frame is None:
                time.sleep(0.001)
                continue

            frame_count += 1
            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            #  Detect body (every N frames to reduce CPU load)
            if frame_count % POSE_EVERY_N_FRAMES == 0:
                pose_ok = pose.process_frame(frame)
            else:
                pose_ok = pose.landmarks is not None

            #  Identify fencer using previous frame's anchor
            opponent_lm = None
            if pose_ok and len(pose.all_landmarks) >= 2 and fencer_anchor is not None:
                fencer_lm, opponent_lm = pose.identify_poses(
                    fw, fh, fencer_anchor)
                pose.landmarks = fencer_lm

            #  Get wrist + elbow (from identified fencer)
            wrist_px, elbow_px = None, None
            if pose_ok:
                wrist_px, elbow_px = pose.get_wrist_elbow(
                    fw, fh, blade.sword_hand, mirror=MIRROR_CAMERA)

            #  Detect blade  (YOLO first, fall back to edge detection)
            yolo_ok = False
            if yolo_active and yolo_detector is not None:
                if frame_count % YOLO_EVERY_N_FRAMES != 0:
                    # Offset from pose (which runs on frame%N==0) so heavy
                    # ops interleave: pose on even frames, YOLO on odd frames.
                    yolo_ok = yolo_detector.detect(frame, wrist_px)
                else:
                    yolo_ok = yolo_detector.detected  # reuse last result
                if yolo_ok:
                    blade.detected        = True
                    blade.grip_pos        = yolo_detector.grip_pos
                    blade.tip_pos         = yolo_detector.tip_pos
                    blade.mid_pos         = yolo_detector.mid_pos
                    blade.blade_angle     = yolo_detector.blade_angle
                    blade.blade_length_px = yolo_detector.blade_length_px
                    blade._lost_frames    = 0
                    blade.tip_trail.append((*yolo_detector.tip_pos, time.time()))
                    blade_ok = True
                    fencer_anchor = yolo_detector.grip_pos
                else:
                    blade.mid_pos = None
                    blade_ok = blade.detect(frame, wrist_px, elbow_px)
                    if blade_ok and blade.grip_pos:
                        fencer_anchor = blade.grip_pos
            else:
                blade.mid_pos = None
                blade_ok = blade.detect(frame, wrist_px, elbow_px)
                if blade_ok and blade.grip_pos:
                    fencer_anchor = blade.grip_pos

            if fencer_anchor is None and wrist_px is not None:
                fencer_anchor = wrist_px

            # Build opponent hull
            opponent_hull = None
            if pose_ok and opponent_lm is None and len(pose.all_landmarks) >= 2:
                fencer_lm, opponent_lm = pose.identify_poses(
                    fw, fh, fencer_anchor)
                pose.landmarks = fencer_lm
            if opponent_lm is not None:
                opponent_hull = _build_body_hull(opponent_lm, fw, fh, padding=20)

            # Hit detection
            tip = blade.tip_pos if blade.detected else None
            hit_detector.check(tip, opponent_hull, frame, sc_count)

            #  Draw
            if pose_ok:
                frame = pose.draw_skeleton(
                    frame, show_debug=show_debug,
                    hand=blade.sword_hand, mirror=MIRROR_CAMERA)

            # Opponent body outline
            if opponent_hull is not None:
                frame = _draw_opponent_hull(frame, opponent_hull,
                                            hit_detector.flash_frames)

            # Hit X marker at contact point
            frame = hit_detector.draw_hit_marker(frame)

            # Hit counter overlay
            if hit_detector.hit_count > 0:
                h_ov, w_ov = frame.shape[:2]
                txt = f"HITS: {hit_detector.hit_count}"
                col = (0, 0, 220) if hit_detector.flash_frames > 0 else (80, 80, 220)
                cv2.putText(frame, txt, (w_ov - 160, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
                if hit_detector.flash_frames > 0:
                    cv2.putText(frame, "HIT!", (w_ov // 2 - 60, h_ov // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255),
                                5, cv2.LINE_AA)

            # YOLO segment boxes (drawn before blade line so line sits on top)
            if yolo_active and yolo_detector is not None:
                frame = yolo_detector.draw_boxes(frame)

            frame = blade.draw(frame, show_trail=show_trail,
                               show_debug=show_debug)

            # FPS
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = fps * 0.9 + (1.0/dt) * 0.1

            # HUD
            frame = draw_hud(frame, fps, show_fps, show_debug,
                             show_trail, pose_ok, blade_ok, blade,
                             yolo_ok=yolo_ok, yolo_active=yolo_active,
                             recording=recording)

            #  Record frame
            if recording and video_writer is not None:
                video_writer.write(frame)

            cv2.imshow(WINDOW_NAME, frame)

            #  Keys
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                sc_count += 1
                fn = f"hema_screenshot_{sc_count:03d}.png"
                cv2.imwrite(fn, frame)
                print(f"Screenshot: {fn}")
            elif key == ord('f'):
                show_fps = not show_fps
            elif key == ord('d'):
                show_debug = not show_debug
                print(f"Debug: {'ON' if show_debug else 'OFF'}")
            elif key == ord('t'):
                show_trail = not show_trail
            elif key == ord('c'):
                blade.clear_trail()
            elif key == ord('l'):
                h = blade.toggle_hand()
                print(f"Sword hand: {h}")
            elif key == ord('1'):
                blade.set_sensitivity("low")
                print("Sensitivity: Low")
            elif key == ord('2'):
                blade.set_sensitivity("medium")
                print("Sensitivity: Medium")
            elif key == ord('3'):
                blade.set_sensitivity("high")
                print("Sensitivity: High")
            elif key == ord('p'):
                blade_profile = load_blade_profile(BLADE_PROFILE_PATH)
                blade.update_profile(blade_profile)
            elif key == ord('y'):
                if yolo_detector is not None:
                    yolo_active = not yolo_active
                    print(f"YOLO: {'ON' if yolo_active else 'OFF'}")
                else:
                    print("YOLO not available (model not loaded)")
            elif key == ord('v'):
                if not recording:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Pose_videos")
                    os.makedirs(video_dir, exist_ok=True)
                    fn = os.path.join(video_dir, f"hema_recording_{ts}.mp4")
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(fn, fourcc, 20.0, (actual_w, actual_h))
                    recording = True
                    print(f"Recording started: {fn}")
                else:
                    recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("Recording stopped.")

    finally:
        print("\nReleasing resources...")
        if recording and video_writer is not None:
            video_writer.release()
        capture.stop()
        pose.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
