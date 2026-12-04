"""
Interactive blade dataset labeler.

Workflow:
    python blade_dataset_labeler.py --images path/to/frames \
        --calibration blade_calibration.json --output dataset
    (defaults: --images ./Images, --calibration blade_calibration.json)

For each image:
    1. Left-click the TIP point for a blade.
    2. Left-click the MIDPOINT (roughly half-way down the edge).
    3. Left-click the GUARD point (where blade meets guard).
    4. Left-click the POMMEL (end of the grip).
    5. Press 'a' (Add) to capture that blade's segments.
       Repeat steps 1-5 for every blade in the frame.
    6. Press 's' to save YOLO-format boxes for all captured blades.
       Use 'z' to undo the last blade, 'r' to clear pending clicks,
       'n' to skip, and 'q' to quit.
       Press 'p' anytime to bookmark your place and resume later.

If blade_calibration.json contains a shape_outline (from blade_shape_calibrator.py),
the labeler will project that curved profile between your guard and tip clicks so
boxes hug sabres that flare or bend.

The script writes label files to <output>/labels/<image>.txt.
Optional --save-polygons dumps per-segment polygons to JSON for debugging.
"""

from __future__ import annotations

import argparse
import json
import os
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

from blade_segment_utils import (
    SegmentDef,
    build_segment_polys,
    export_segment_boxes,
    load_segments_from_json,
    load_shape_outline,
    sanitize_segments,
)

Point = Tuple[int, int]
ShapePoint = Tuple[float, float]

DEFAULT_SEGMENTS: Sequence[dict] = [
    # Blade sections only - guard box is generated separately from the guard+pommel clicks
    {"name": "front_span", "start": 0.1, "end": 0.85, "width_ratio": 0.12},
    {"name": "mid_blade",  "start": 0.35, "end": 0.65, "width_ratio": 0.1},
    {"name": "tip_top20",  "start": 0.8,  "end": 1.0,  "width_ratio": 0.12},
]

STATE_FILE = ".blade_labeler_state.json"


def iter_images(folder: Path) -> Sequence[Path]:
    supported = {".png", ".jpg", ".jpeg", ".bmp", ".jfif"}
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in supported)


def parse_class_map(names: Sequence[str], segments: Sequence[SegmentDef]) -> Dict[str, int]:
    if not names:
        return {seg.name: idx for idx, seg in enumerate(segments)}
    mapping: Dict[str, int] = {}
    for entry in names:
        if "=" not in entry:
            raise ValueError(f"Invalid class mapping '{entry}', use name=index.")
        name, idx = entry.split("=", 1)
        mapping[name.strip()] = int(idx)
    for seg in segments:
        if seg.name not in mapping:
            mapping[seg.name] = max(mapping.values(), default=-1) + 1
    return mapping


def bbox_to_yolo(bbox: Sequence[float], width: int, height: int) -> Tuple[float, float, float, float]:
    x_min, y_min, x_max, y_max = bbox
    x_c = ((x_min + x_max) / 2.0) / width
    y_c = ((y_min + y_max) / 2.0) / height
    w = (x_max - x_min) / width
    h = (y_max - y_min) / height
    return x_c, y_c, w, h


def save_labels(
    output_dir: Path,
    image_path: Path,
    boxes: Sequence[dict],
    class_map: Dict[str, int],
    frame_size: Tuple[int, int],
) -> None:
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    label_path = labels_dir / (image_path.stem + ".txt")
    width, height = frame_size
    lines = []
    for box in boxes:
        class_id = class_map.get(box["name"])
        if class_id is None:
            continue
        x_c, y_c, w, h = bbox_to_yolo(box["bbox"], width, height)
        lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def save_polygons(
    output_dir: Path,
    image_path: Path,
    polys: Sequence[dict],
) -> None:
    poly_dir = output_dir / "polygons"
    poly_dir.mkdir(parents=True, exist_ok=True)
    data = []
    for seg in polys:
        data.append(
            {
                "name": seg["name"],
                "polygon": seg["polygon"],
                "center": seg["center"],
                "start": seg["start"],
                "end": seg["end"],
            }
        )
    (poly_dir / f"{image_path.stem}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_keypoints(
    output_dir: Path,
    image_path: Path,
    blades: Sequence[dict],
) -> None:
    kp_dir = output_dir / "keypoints"
    kp_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, blade in enumerate(blades, 1):
        records.append(
            {
                "blade": idx,
                "tip": {"x": blade["tip"][0], "y": blade["tip"][1]},
                "mid": {"x": blade["mid"][0], "y": blade["mid"][1]} if blade.get("mid") else None,
                "guard": {"x": blade["guard"][0], "y": blade["guard"][1]},
                "pommel": {"x": blade["pommel"][0], "y": blade["pommel"][1]},
            }
        )
    (kp_dir / f"{image_path.stem}_keypoints.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )


def load_segment_defs(calibration: Optional[Path]) -> List[SegmentDef]:
    if calibration and calibration.exists():
        segments = load_segments_from_json(calibration)
        if segments:
            return segments
    # fallback to defaults
    return [SegmentDef(**seg) for seg in sanitize_segments(DEFAULT_SEGMENTS)]


def load_shape_outline_safe(calibration: Optional[Path]) -> Optional[Sequence[ShapePoint]]:
    if not calibration or not calibration.exists():
        return None
    try:
        outline = load_shape_outline(calibration)
        if outline:
            return outline
    except (OSError, ValueError) as exc:
        print(f"Warning: could not load shape outline: {exc}")
    return None


def _state_path(images_folder: Path) -> Path:
    return Path(images_folder) / STATE_FILE


def load_resume_name(images_folder: Path) -> Optional[str]:
    path = _state_path(images_folder)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data.get("current")
        return name if isinstance(name, str) else None
    except Exception:
        return None


def save_resume_name(images_folder: Path, filename: Optional[str]) -> None:
    path = _state_path(images_folder)
    if not filename:
        if path.exists():
            try:
                path.unlink()
                print("Cleared bookmark.")
            except Exception as exc:
                print(f"Failed to clear bookmark: {exc}")
        return
    try:
        path.write_text(json.dumps({"current": filename}, indent=2), encoding="utf-8")
        print(f"Bookmark saved at {filename}")
    except Exception as exc:
        print(f"Failed to save bookmark: {exc}")


class LabelSession:
    def __init__(
        self,
        image: Path,
        segments: Sequence[SegmentDef],
        shape_outline: Optional[Sequence[ShapePoint]],
    ):
        self.image_path = image
        self.image = cv2.imread(str(image))
        if self.image is None:
            raise ValueError(f"Cannot read {image}")
        self.display = self.image.copy()
        self.pending_tip: Optional[Point] = None
        self.pending_mid: Optional[Point] = None
        self.pending_guard: Optional[Point] = None
        self.pending_pommel: Optional[Point] = None
        self.blades: List[dict] = []
        self.window = "Blade Dataset Labeler"
        self.segments = list(segments)
        self.shape_outline = shape_outline

    def reset(self) -> None:
        self.display = self.image.copy()
        self.pending_tip = None
        self.pending_mid = None
        self.pending_guard = None
        self.pending_pommel = None

    def add_point(self, point: Point) -> None:
        if self.pending_tip is None:
            self.pending_tip = point
        elif self.pending_mid is None:
            self.pending_mid = point
        elif self.pending_guard is None:
            self.pending_guard = point
        elif self.pending_pommel is None:
            self.pending_pommel = point
        else:
            # Restart the sequence with a new tip
            self.pending_tip = point
            self.pending_mid = None
            self.pending_guard = None
            self.pending_pommel = None

    @staticmethod
    def _quad_point(start: Point, control: Point, end: Point, t_val: float) -> Tuple[float, float]:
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

    @staticmethod
    def _curve_control_point(guard: Point, mid: Point, tip: Point) -> Optional[Tuple[float, float]]:
        d_start = math.hypot(mid[0] - guard[0], mid[1] - guard[1])
        d_end = math.hypot(tip[0] - mid[0], tip[1] - mid[1])
        total = d_start + d_end
        if total < 1e-3:
            return None
        t_val = max(0.05, min(0.95, d_start / total))
        denom = 2.0 * (1.0 - t_val) * t_val
        if abs(denom) < 1e-6:
            return None
        start_term = (1.0 - t_val) ** 2
        end_term = t_val ** 2
        cx = (mid[0] - start_term * guard[0] - end_term * tip[0]) / denom
        cy = (mid[1] - start_term * guard[1] - end_term * tip[1]) / denom
        return (cx, cy)

    def _draw_curve(self, guard: Point, mid: Point, tip: Point, color: Tuple[int, int, int]) -> bool:
        if not (guard and mid and tip):
            return False
        control = self._curve_control_point(guard, mid, tip)
        if control is None:
            return False
        prev = (float(guard[0]), float(guard[1]))
        steps = 40
        for idx in range(1, steps + 1):
            t_val = idx / steps
            cur = self._quad_point(guard, control, tip, t_val)
            p1 = (int(round(prev[0])), int(round(prev[1])))
            p2 = (int(round(cur[0])), int(round(cur[1])))
            cv2.line(self.display, p1, p2, color, 1, cv2.LINE_AA)
            prev = cur
        return True


    def commit_blade(self) -> bool:
        if not (self.pending_tip and self.pending_mid and self.pending_guard and self.pending_pommel):
            print("Need tip + mid + guard + pommel before adding a blade.")
            return False

        # Blade section boxes (front_span, mid_blade, tip_top20)
        polys = build_segment_polys(
            self.segments,
            self.pending_guard,
            self.pending_tip,
            self.shape_outline,
            (self.pending_guard, self.pending_mid, self.pending_tip),
        )
        boxes = export_segment_boxes(polys)

        # Guard box - centred on the guard click, sized by the handle length so it
        # covers the physical handguard (crossguard / horseshoe / D-guard) rather
        # than just a thin blade-segment sliver.
        gx, gy = self.pending_guard
        px, py = self.pending_pommel
        handle_len = math.hypot(px - gx, py - gy)
        half = max(22, int(handle_len * 0.55))
        boxes.insert(0, {
            "name": "guard",
            "bbox": [gx - half, gy - half, gx + half, gy + half],
        })

        # Pommel box - centred on the user's pommel click, sized by handle length
        pommel_half = max(15, int(handle_len * 0.3))
        boxes.append({
            "name": "pommel",
            "bbox": [px - pommel_half, py - pommel_half, px + pommel_half, py + pommel_half],
        })

        self.blades.append(
            {
                "tip": self.pending_tip,
                "mid": self.pending_mid,
                "guard": self.pending_guard,
                "pommel": self.pending_pommel,
                "polys": polys,
                "boxes": boxes,
            }
        )
        print(f"Added blade #{len(self.blades)} - guard box ±{half}px, {len(polys)} blade segments.")
        self.pending_tip = None
        self.pending_mid = None
        self.pending_guard = None
        self.pending_pommel = None
        return True

    def pop_blade(self) -> None:
        if self.blades:
            removed = self.blades.pop()
            print(f"Removed blade with guard {removed['guard']} and tip {removed['tip']}")
        else:
            print("No blades to undo.")

    def draw_points(self) -> None:
        self.display = self.image.copy()
        # Draw committed blades
        for idx, blade in enumerate(self.blades, 1):
            guard = blade["guard"]
            tip = blade["tip"]
            mid = blade.get("mid")
            pommel = blade["pommel"]
            drew_curve = self._draw_curve(guard, mid, tip, (120, 255, 180)) if mid else False
            if not drew_curve:
                cv2.line(self.display, guard, tip, (120, 255, 180), 2, cv2.LINE_AA)
            cv2.line(self.display, guard, pommel, (200, 200, 120), 2, cv2.LINE_AA)
            cv2.circle(self.display, tip, 6, (0, 255, 120), -1)
            if mid:
                cv2.circle(self.display, mid, 6, (0, 210, 255), -1)
                cv2.putText(self.display, "Mid", (mid[0] + 6, mid[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 255), 1, cv2.LINE_AA)
                cv2.line(self.display, tip, mid, (80, 220, 255), 1, cv2.LINE_AA)
                cv2.line(self.display, mid, guard, (80, 220, 255), 1, cv2.LINE_AA)
            cv2.circle(self.display, guard, 6, (0, 160, 255), -1)
            cv2.circle(self.display, pommel, 6, (255, 200, 120), -1)
            cv2.putText(self.display, f"B{idx}", (guard[0] - 10, guard[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

        if self.pending_tip:
            cv2.circle(self.display, self.pending_tip, 6, (0, 255, 120), -1)
            cv2.putText(self.display, "Tip?", (self.pending_tip[0] + 6, self.pending_tip[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)
        if self.pending_tip and self.pending_mid:
            cv2.circle(self.display, self.pending_mid, 6, (0, 210, 255), -1)
            cv2.putText(self.display, "Mid?", (self.pending_mid[0] + 6, self.pending_mid[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 255), 1, cv2.LINE_AA)
            cv2.line(self.display, self.pending_tip, self.pending_mid,
                     (80, 220, 255), 1, cv2.LINE_AA)
        if self.pending_mid and self.pending_guard:
            cv2.circle(self.display, self.pending_guard, 6, (0, 160, 255), -1)
            cv2.putText(self.display, "Guard?", (self.pending_guard[0] + 6, self.pending_guard[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 160, 255), 1, cv2.LINE_AA)
            cv2.line(self.display, self.pending_guard, self.pending_mid,
                     (80, 200, 255), 1, cv2.LINE_AA)
        if self.pending_tip and self.pending_mid and self.pending_guard:
            self._draw_curve(self.pending_guard, self.pending_mid, self.pending_tip, (120, 255, 180))

        if self.pending_guard and self.pending_pommel:
            cv2.circle(self.display, self.pending_pommel, 6, (255, 200, 120), -1)
            cv2.putText(self.display, "Pommel?", (self.pending_pommel[0] + 6, self.pending_pommel[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 120), 1, cv2.LINE_AA)
            cv2.line(self.display, self.pending_guard, self.pending_pommel,
                     (160, 200, 200), 1, cv2.LINE_AA)

    def show(self) -> None:
        instructions = [
            f"Image: {self.image_path.name}",
            f"Blades ready: {len(self.blades)}",
            "Mouse: left=tip->mid->guard->pommel",
            "a = Add blade (commit points)",
            "s = Save all blades",
            "p = Save bookmark",
            "z = Undo last blade",
            "r = Reset current clicks",
            "n = Next image / skip (auto-save)",
            "q = Quit session",
        ]
        y = 24
        for txt in instructions:
            cv2.putText(self.display, txt, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 20
        cv2.imshow(self.window, self.display)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blade dataset labeler using tip/mid/guard/pommel clicks.")
    parser.add_argument(
        "--images",
        type=Path,
        default=Path("Images"),
        help="Folder containing sparring frames (default: ./Images).",
    )
    parser.add_argument("--calibration", type=Path, default=Path("blade_calibration.json"))
    parser.add_argument("--output", type=Path, default=Path("blade_dataset"))
    parser.add_argument(
        "--classes",
        nargs="*",
        help="Optional class mapping in name=index form (e.g., guard=0 tip_top20=1).",
    )
    args = parser.parse_args()

    all_images = iter_images(args.images)
    if not all_images:
        print(f"No images found in {args.images}")
        return

    # Skip images that already have a non-empty label file
    labels_dir = args.output / "labels"
    image_paths = [
        p for p in all_images
        if not (labels_dir / f"{p.stem}.txt").exists()
        or (labels_dir / f"{p.stem}.txt").stat().st_size == 0
    ]
    skipped = len(all_images) - len(image_paths)
    print(f"Images total: {len(all_images)}  |  Already labeled: {skipped}  |  To label: {len(image_paths)}")
    if not image_paths:
        print("All images are already labeled.")
        return

    segments = load_segment_defs(args.calibration)
    if not segments:
        print("No segments defined; check calibration file.")
        return
    class_map = parse_class_map(args.classes or [], segments)
    # Pommel is a geometry-derived click, not a calibration segment - add it
    # after the calibration entries (grip_box=0, mid_box=1, front_span=2,
    # tip_top20=3 -> pommel=4).
    if "pommel" not in class_map:
        class_map["pommel"] = max(class_map.values(), default=-1) + 1
    print("Class map:", class_map)

    shape_outline = load_shape_outline_safe(args.calibration)
    if shape_outline:
        print(f"Loaded {len(shape_outline)}-point blade outline for curved wrapping.")

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_name = load_resume_name(args.images)
    start_idx = 0
    if resume_name:
        for i, path in enumerate(image_paths):
            if path.name == resume_name:
                start_idx = i
                print(f"Resuming from {resume_name} ({i+1}/{len(image_paths)})")
                break

    for idx in range(start_idx, len(image_paths)):
        image_path = image_paths[idx]
        session = LabelSession(image_path, segments, shape_outline)
        cv2.namedWindow(session.window, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN:
                session.add_point((x, y))
                session.draw_points()

        cv2.setMouseCallback(session.window, on_mouse)

        def finalize_frame() -> bool:
            if (
                session.pending_tip
                and session.pending_mid
                and session.pending_guard
                and session.pending_pommel
            ):
                session.commit_blade()
            if not session.blades:
                print("Need at least one blade before saving.")
                return False
            all_polys = []
            all_boxes = []
            for blade in session.blades:
                all_polys.extend(blade["polys"])
                all_boxes.extend(blade["boxes"])
            h, w = session.image.shape[:2]
            save_labels(output_dir, image_path, all_boxes, class_map, (w, h))
            save_polygons(output_dir, image_path, all_polys)
            save_keypoints(output_dir, image_path, session.blades)
            print(f"Labeled {image_path.name} with {len(session.blades)} blade(s)")
            next_name = image_paths[idx + 1].name if idx + 1 < len(image_paths) else None
            save_resume_name(args.images, next_name)
            return True

        while True:
            session.draw_points()
            session.show()
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return
            if key == ord("n"):
                if session.blades or (
                    session.pending_tip
                    and session.pending_mid
                    and session.pending_guard
                    and session.pending_pommel
                ):
                    if finalize_frame():
                        break
                    continue
                break
            if key == ord("r"):
                session.reset()
                continue
            if key == ord("z"):
                session.pop_blade()
                continue
            if key == ord("a"):
                session.commit_blade()
                continue
            if key == ord("p"):
                save_resume_name(args.images, image_path.name)
                continue
            if key == ord("s"):
                if finalize_frame():
                    break
                continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
