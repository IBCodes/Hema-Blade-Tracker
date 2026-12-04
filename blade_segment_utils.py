"""
Blade segment helper utilities.

This module lets you:
  * Load normalized blade segment definitions from JSON.
  * Compute per-frame polygons/bounding boxes for any grip->tip pair.
  * Export the segments into dictionaries suitable for logging or datasets.

The definitions follow the same schema used by blade_calibration.json:
[
  {"name": "grip_box", "start": 0.0, "end": 0.15, "width_ratio": 0.2},
  {"name": "tip_top20", "start": 0.8, "end": 1.0, "width_ratio": 0.12}
]
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class SegmentDef:
    name: str
    start: float
    end: float
    width_ratio: float

    @property
    def span(self) -> float:
        return self.end - self.start


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _sanitize_shape_outline(raw_outline) -> Optional[List[Tuple[float, float]]]:
    if not isinstance(raw_outline, list):
        return None
    cleaned: List[Tuple[float, float]] = []
    for entry in raw_outline:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        try:
            nx = float(entry[0])
            ny = float(entry[1])
        except (TypeError, ValueError):
            continue
        cleaned.append((nx, ny))
    return cleaned if len(cleaned) >= 3 else None


def _control_point_for_through_point(start: Point, through: Point, end: Point) -> Point:
    d_start = math.hypot(through[0] - start[0], through[1] - start[1])
    d_end = math.hypot(end[0] - through[0], end[1] - through[1])
    total = d_start + d_end
    if total < 1e-6:
        return through
    t_val = _clamp(d_start / total, 0.05, 0.95)
    denom = 2.0 * (1.0 - t_val) * t_val
    if abs(denom) < 1e-6:
        return through
    start_term = (1.0 - t_val) ** 2
    end_term = t_val ** 2
    cx = (through[0] - start_term * start[0] - end_term * end[0]) / denom
    cy = (through[1] - start_term * start[1] - end_term * end[1]) / denom
    return (cx, cy)

def sanitize_segments(raw: Iterable[dict]) -> List[SegmentDef]:
    """Validate raw segment dictionaries and return SegmentDef objects."""
    cleaned: List[SegmentDef] = []
    for entry in raw or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        if "pos" in entry:
            pos = float(entry.get("pos", 0.5))
            span = float(entry.get("span", 0.1))
            start = pos - span / 2
            end = pos + span / 2
        else:
            start = float(entry.get("start", 0.0))
            end = float(entry.get("end", 0.0))
        start = _clamp(start, 0.0, 1.0)
        end = _clamp(end, 0.0, 1.0)
        if end <= start:
            continue
        width_ratio = float(entry.get("width_ratio", 0.1))
        width_ratio = _clamp(width_ratio, 0.01, 0.5)
        cleaned.append(SegmentDef(name=name, start=start, end=end, width_ratio=width_ratio))
    return cleaned


def load_segments_from_json(path: Path) -> List[SegmentDef]:
    """Read blade_calibration-style segments from a JSON file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"No calibration file at {path}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    raw_segments = data.get("segments")
    if raw_segments is None:
        return []
    return sanitize_segments(raw_segments)


def load_shape_outline(path: Path) -> Optional[List[Tuple[float, float]]]:
    """Read a normalized blade outline from a JSON calibration file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"No calibration file at {path}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    outline = data.get("shape_outline")
    return _sanitize_shape_outline(outline)


def _basis(grip: Point, tip: Point) -> Tuple[Point, Point, float]:
    """Return (direction_vector, perpendicular_vector, length)."""
    dx = tip[0] - grip[0]
    dy = tip[1] - grip[1]
    length = math.hypot(dx, dy)
    if length < 1e-5:
        raise ValueError("Grip and tip must be distinct points.")
    dir_vec = (dx / length, dy / length)
    perp_vec = (-dir_vec[1], dir_vec[0])
    return dir_vec, perp_vec, length


def _offset_point(origin: Point, axis: Point, dist: float) -> Point:
    return origin[0] + axis[0] * dist, origin[1] + axis[1] * dist


def polygon_for_segment(segment: SegmentDef, grip: Point, tip: Point) -> List[Point]:
    """
    Compute the 4-point polygon for a segment definition.

    Returns points in clockwise order starting from the "upper" start edge.
    """
    dir_vec, perp_vec, length = _basis(grip, tip)
    start_pos = _offset_point(grip, dir_vec, segment.start * length)
    end_pos = _offset_point(grip, dir_vec, segment.end * length)
    half_width = segment.width_ratio * length / 2.0
    offset = (perp_vec[0] * half_width, perp_vec[1] * half_width)

    return [
        (start_pos[0] + offset[0], start_pos[1] + offset[1]),
        (end_pos[0] + offset[0], end_pos[1] + offset[1]),
        (end_pos[0] - offset[0], end_pos[1] - offset[1]),
        (start_pos[0] - offset[0], start_pos[1] - offset[1]),
    ]


def center_of_polygon(poly: Sequence[Point]) -> Point:
    if not poly:
        return (0.0, 0.0)
    x = sum(pt[0] for pt in poly) / len(poly)
    y = sum(pt[1] for pt in poly) / len(poly)
    return (x, y)


def build_segment_polys(
    segments: Sequence[SegmentDef],
    grip: Point,
    tip: Point,
    shape_outline: Optional[Sequence[Tuple[float, float]]] = None,
    curve_points: Optional[Sequence[Point]] = None,
) -> List[dict]:
    """
    Create polygons + metadata for each segment.

    Returns:
        [
            {
              "name": "grip_box",
              "polygon": [(x1,y1), ...],
              "center": (cx, cy),
              "start": 0.0,
              "end": 0.15,
            },
            ...
        ]
    """
    try:
        dir_vec, perp_vec, length = _basis(grip, tip)
    except ValueError:
        return []
    curve_sampler = _build_curve_sampler(curve_points)
    projected_outline: Optional[List[Tuple[float, Point]]] = None
    if shape_outline and curve_sampler is None:
        projected_outline = _project_shape_outline(shape_outline, grip, dir_vec, perp_vec, length)

    polys = []
    for seg in segments:
        poly = None
        if curve_sampler:
            poly = _polygon_from_curve_segment(seg, curve_sampler)
        elif projected_outline:
            poly = _segment_polygon_from_shape(projected_outline, seg.start, seg.end)
        if not poly:
            poly = _rectangle_polygon_for_segment(seg, grip, dir_vec, perp_vec, length)
        if not poly:
            continue
        center = center_of_polygon(poly)
        polys.append(
            {
                "name": seg.name,
                "polygon": poly,
                "center": center,
                "start": seg.start,
                "end": seg.end,
                "width_ratio": seg.width_ratio,
            }
        )
    return polys


def _project_shape_outline(
    outline: Sequence[Tuple[float, float]],
    grip: Point,
    dir_vec: Point,
    perp_vec: Point,
    length: float,
) -> List[Tuple[float, Point]]:
    projected: List[Tuple[float, Point]] = []
    for nx, ny in outline:
        world_x = grip[0] + dir_vec[0] * (nx * length) + perp_vec[0] * (ny * length)
        world_y = grip[1] + dir_vec[1] * (nx * length) + perp_vec[1] * (ny * length)
        projected.append((nx, (world_x, world_y)))
    return projected


def _segment_polygon_from_shape(
    projected_outline: Sequence[Tuple[float, Point]],
    start: float,
    end: float,
    pad: float = 0.02,
) -> Optional[List[Point]]:
    lo = min(start, end) - pad
    hi = max(start, end) + pad
    pts: List[Point] = [pt for nx, pt in projected_outline if lo <= nx <= hi]
    if len(pts) < 3:
        return None
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return pts


def _rectangle_polygon_for_segment(
    segment: SegmentDef,
    grip: Point,
    dir_vec: Point,
    perp_vec: Point,
    length: float,
) -> Optional[List[Point]]:
    start_pos = _offset_point(grip, dir_vec, segment.start * length)
    end_pos = _offset_point(grip, dir_vec, segment.end * length)
    half_width = segment.width_ratio * length / 2.0
    offset = (perp_vec[0] * half_width, perp_vec[1] * half_width)
    return [
        (start_pos[0] + offset[0], start_pos[1] + offset[1]),
        (end_pos[0] + offset[0], end_pos[1] + offset[1]),
        (end_pos[0] - offset[0], end_pos[1] - offset[1]),
        (start_pos[0] - offset[0], start_pos[1] - offset[1]),
    ]


def _build_curve_sampler(curve_points: Optional[Sequence[Point]]):
    if not curve_points:
        return None
    pts = [(float(p[0]), float(p[1])) for p in curve_points]
    if len(pts) < 2:
        return None
    if len(pts) == 3:
        control = _control_point_for_through_point(pts[0], pts[1], pts[2])
        try:
            return _QuadraticCurveSampler(pts[0], control, pts[2])
        except ValueError:
            return None
    try:
        return _PolylineSampler(pts)
    except ValueError:
        return None


class _PolylineSampler:
    def __init__(self, points: Sequence[Point]):
        cleaned: List[Point] = []
        for pt in points:
            if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-3:
                cleaned.append((float(pt[0]), float(pt[1])))
        if len(cleaned) < 2:
            raise ValueError("Need at least two distinct points for a polyline")
        self.points = cleaned
        self.cumulative = [0.0]
        total = 0.0
        for idx in range(1, len(cleaned)):
            seg_len = math.hypot(
                cleaned[idx][0] - cleaned[idx - 1][0],
                cleaned[idx][1] - cleaned[idx - 1][1],
            )
            total += seg_len
            self.cumulative.append(total)
        if total < 1e-3:
            raise ValueError("Polyline too short")
        self.length = total

    def sample(self, ratio: float) -> Optional[Tuple[Point, Point]]:
        target = _clamp(ratio, 0.0, 1.0) * self.length
        for idx in range(1, len(self.points)):
            prev_len = self.cumulative[idx - 1]
            cur_len = self.cumulative[idx]
            seg_len = cur_len - prev_len
            if target <= cur_len:
                alpha = 0.0 if seg_len <= 1e-6 else (target - prev_len) / seg_len
                start = self.points[idx - 1]
                end = self.points[idx]
                pos = (
                    start[0] + (end[0] - start[0]) * alpha,
                    start[1] + (end[1] - start[1]) * alpha,
                )
                if seg_len <= 1e-6:
                    continue
                dir_vec = (
                    (end[0] - start[0]) / seg_len,
                    (end[1] - start[1]) / seg_len,
                )
                return pos, dir_vec
        start, end = self.points[-2], self.points[-1]
        seg_len = math.hypot(end[0] - start[0], end[1] - start[1])
        if seg_len < 1e-6:
            return None
        dir_vec = ((end[0] - start[0]) / seg_len, (end[1] - start[1]) / seg_len)
        return end, dir_vec

def _polygon_from_curve_segment(
    segment: SegmentDef,
    curve,
) -> Optional[List[Point]]:
    start_sample = curve.sample(segment.start)
    end_sample = curve.sample(segment.end)
    if start_sample is None or end_sample is None:
        return None
    start_pos, start_dir = start_sample
    end_pos, end_dir = end_sample
    half_width = segment.width_ratio * curve.length / 2.0
    start_off = (-start_dir[1] * half_width, start_dir[0] * half_width)
    end_off = (-end_dir[1] * half_width, end_dir[0] * half_width)
    return [
        (start_pos[0] + start_off[0], start_pos[1] + start_off[1]),
        (end_pos[0] + end_off[0], end_pos[1] + end_off[1]),
        (end_pos[0] - end_off[0], end_pos[1] - end_off[1]),
        (start_pos[0] - start_off[0], start_pos[1] - start_off[1]),
    ]


class _QuadraticCurveSampler:
    def __init__(self, start: Point, control: Point, end: Point, samples: int = 80):
        self.start = (float(start[0]), float(start[1]))
        self.control = (float(control[0]), float(control[1]))
        self.end = (float(end[0]), float(end[1]))
        self.samples: List[dict] = []
        prev = self.start
        total = 0.0
        for idx in range(samples + 1):
            t_val = idx / samples
            pos = _quadratic_point(self.start, self.control, self.end, t_val)
            if idx > 0:
                total += math.hypot(pos[0] - prev[0], pos[1] - prev[1])
            tangent = _quadratic_tangent(self.start, self.control, self.end, t_val)
            mag = math.hypot(tangent[0], tangent[1])
            if mag < 1e-6:
                tangent = (self.end[0] - self.start[0], self.end[1] - self.start[1])
                mag = math.hypot(tangent[0], tangent[1])
            dir_vec = (tangent[0] / mag, tangent[1] / mag) if mag > 1e-6 else (1.0, 0.0)
            self.samples.append({
                't': t_val,
                'pos': pos,
                'dist': total,
                'dir': dir_vec,
            })
            prev = pos
        if total < 1e-3:
            raise ValueError('Curve too short')
        self.length = total

    def sample(self, ratio: float) -> Optional[Tuple[Point, Point]]:
        if not self.samples:
            return None
        target = _clamp(ratio, 0.0, 1.0) * self.length
        prev = self.samples[0]
        for cur in self.samples[1:]:
            if cur['dist'] >= target:
                span = cur['dist'] - prev['dist']
                if span <= 1e-6:
                    pos = cur['pos']
                    t_val = cur['t']
                else:
                    alpha = (target - prev['dist']) / span
                    pos = (
                        prev['pos'][0] + (cur['pos'][0] - prev['pos'][0]) * alpha,
                        prev['pos'][1] + (cur['pos'][1] - prev['pos'][1]) * alpha,
                    )
                    t_val = prev['t'] + (cur['t'] - prev['t']) * alpha
                tangent = _quadratic_tangent(self.start, self.control, self.end, t_val)
                mag = math.hypot(tangent[0], tangent[1])
                if mag < 1e-6:
                    dir_vec = cur['dir']
                else:
                    dir_vec = (tangent[0] / mag, tangent[1] / mag)
                return pos, dir_vec
            prev = cur
        last = self.samples[-1]
        return last['pos'], last['dir']


def _quadratic_point(start: Point, control: Point, end: Point, t_val: float) -> Point:
    one_minus = 1.0 - t_val
    x = (
        one_minus * one_minus * start[0]
        + 2.0 * one_minus * t_val * control[0]
        + t_val * t_val * end[0]
    )
    y = (
        one_minus * one_minus * start[1]
        + 2.0 * one_minus * t_val * control[1]
        + t_val * t_val * end[1]
    )
    return (x, y)


def _quadratic_tangent(start: Point, control: Point, end: Point, t_val: float) -> Point:
    term1 = (control[0] - start[0], control[1] - start[1])
    term2 = (end[0] - control[0], end[1] - control[1])
    dx = 2.0 * ((1.0 - t_val) * term1[0] + t_val * term2[0])
    dy = 2.0 * ((1.0 - t_val) * term1[1] + t_val * term2[1])
    return (dx, dy)


def export_segment_boxes(polys: Sequence[dict]) -> List[dict]:
    """
    Convert polygon metadata into axis-aligned bounding boxes.
    Useful when logging detections for training datasets.
    """
    boxes = []
    for seg in polys:
        poly = seg["polygon"]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        boxes.append(
            {
                "name": seg["name"],
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "center": seg["center"],
                "start": seg["start"],
                "end": seg["end"],
            }
        )
    return boxes


__all__ = [
    "SegmentDef",
    "sanitize_segments",
    "load_segments_from_json",
    "load_shape_outline",
    "polygon_for_segment",
    "build_segment_polys",
    "export_segment_boxes",
]
