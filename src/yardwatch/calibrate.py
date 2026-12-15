"""Floor calibration: click a rectangle of known size so paths have metres.

    uv run yardwatch-calibrate --width 2.4 --length 5    click its corners on a camera frame
    uv run yardwatch-calibrate --new-view                the camera moved: start afresh
    uv run yardwatch-calibrate --not-moved               it did not: confirm "unconfirmed" distances
    uv run yardwatch-calibrate --list                    camera views and their calibrations

Click the four corners in order around the rectangle. The side from corner 1 to
2 is the width, from 2 to 3 the length. A grid then appears on the floor: if it
doesn't look like it lies flat on the ground, undo and click more precisely.

Left click  add corner         u / right click  undo last corner
r           reset              x                swap width and length
s           save               q / Esc          quit without saving
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .floor import FloorPlane
from .source import grab_single_frame, parse_source
from .tracks import TrackStore
from .views import MOVED_AWAY, SAME, confirm_view, resolve_view
from .zone import to_normalized

WINDOW = "yardwatch floor calibration"
MAX_DISPLAY_WIDTH = 1280
HELP = "L-click: add corner | U/R-click: undo | R: reset | X: swap sides | S: save | Q/Esc: quit"
GRID_COLOR = (0, 220, 120)
CORNER_COLOR = (0, 200, 255)


def draw_grid(img: np.ndarray, plane: FloorPlane) -> None:
    """Lines 1 m apart (wider for big rectangles) over the floor that can be measured."""
    h, w = img.shape[:2]
    reach = max(plane.width_m, plane.length_m)
    step = max(1.0, round(reach / 8))
    along = np.linspace(-reach, 2 * reach, 121)
    for fixed in np.arange(-np.floor(reach / step) * step, 2 * reach + 1e-6, step):
        for line in (np.c_[np.full_like(along, fixed), along], np.c_[along, np.full_like(along, fixed)]):
            uv = plane.to_frame(line)
            ok = np.isfinite(uv).all(axis=1) & (uv > -0.5).all(axis=1) & (uv < 1.5).all(axis=1)
            ok[ok] &= ~np.isnan(plane.project(uv[ok])[0][:, 0])
            px = np.round(np.where(ok[:, None], uv, 0) * [w - 1, h - 1]).astype(int)
            for a, b, seen in zip(px, px[1:], ok[:-1] & ok[1:]):
                if seen:
                    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), GRID_COLOR, 1, cv2.LINE_AA)


def _text(img: np.ndarray, text: str, at: tuple[int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = at
    cv2.rectangle(img, (x - 5, y - th - 6), (x + tw + 5, y + 7), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw(frame: np.ndarray, points: list[tuple[int, int]], width_m: float, length_m: float,
         plane: FloorPlane | None, message: str) -> np.ndarray:
    img = frame.copy()
    if plane is not None:
        draw_grid(img, plane)
    if len(points) >= 2:
        cv2.polylines(img, [np.array(points, np.int32)], len(points) == 4, CORNER_COLOR, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(points):
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for a, b, size in [(0, 1, width_m), (1, 2, length_m)]:
        if len(points) > b:
            (x1, y1), (x2, y2) = points[a], points[b]
            _text(img, f"{size:g} m", ((x1 + x2) // 2 - 20, (y1 + y2) // 2))
    for row, line in enumerate([HELP, message]):
        _text(img, line, (9, 28 + row * 28))
    return img


def pick_rectangle(frame: np.ndarray, width_m: float, length_m: float):
    """Let the owner click the rectangle. Returns (normalized corners, width,
    length), or None if they quit."""
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / w)
    base = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
    points: list[tuple[int, int]] = []  # full-frame pixels

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((min(int(round(x / scale)), w - 1), min(int(round(y / scale)), h - 1)))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            plane = None
            if len(points) < 4:
                side = {1: f" (1 to 2 is {width_m:g} m)", 2: f" (2 to 3 is {length_m:g} m)"}.get(len(points), "")
                message = f"Click corner {len(points) + 1} of the rectangle on the floor{side}"
            else:
                try:
                    plane = FloorPlane(to_normalized(points, (w, h)), width_m, length_m, w / h)
                    message = "Does the grid lie flat on the floor? S to save, U to redo a corner"
                except ValueError as e:
                    message = f"Can't use this: {e}"
            shown = [(int(x * scale), int(y * scale)) for x, y in points]
            cv2.imshow(WINDOW, draw(base, shown, width_m, length_m, plane, message))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("u") and points:
                points.pop()
            elif key == ord("r"):
                points.clear()
            elif key == ord("x"):
                width_m, length_m = length_m, width_m
            elif key == ord("s") and plane is not None:
                return to_normalized(points, (w, h)), width_m, length_m
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)


def _ask_metres(name: str) -> float:
    while True:
        try:
            value = float(input(f"{name} in metres: ").replace(",", "."))
            if value > 0:
                return value
        except ValueError:
            pass
        print("Type a number, e.g. 2.4")


def _list(folder: Path) -> int:
    try:
        with TrackStore(folder) as store:
            for v in store.views():
                size = f"{v.plane.width_m:g} x {v.plane.length_m:g} m" if v.plane else "not calibrated"
                note = "" if v.confirmed else f"  (unconfirmed: is it view {v.assumed_view}?)"
                print(f"view {v.id}  since {datetime.fromtimestamp(v.created_at):%Y-%m-%d %H:%M}  "
                      f"{size:<16} {v.source}{note}")
    except FileNotFoundError:
        print("No camera views yet.")
    except (sqlite3.Error, RuntimeError) as e:
        print(f"Error: can't read the movement database: {e}", file=sys.stderr)
        return 1
    return 0


def _not_moved(folder: Path, source: str, frame: np.ndarray) -> int:
    """The owner says the camera is where it was: confirm the view it shows now."""
    with TrackStore(folder) as store:
        if not store.views(source):
            print("Nothing recorded from this camera yet.")
            return 1
        view, verdict = resolve_view(store, source, frame)
        if verdict == MOVED_AWAY:
            print(f"The picture doesn't match the earlier ones, so the camera did move. It is now view {view.id}; "
                  "run yardwatch-calibrate to measure distances in it.", file=sys.stderr)
            return 1
        if view.confirmed:
            print(f"This is view {view.id}, and nothing about it was unconfirmed.")
        else:
            view = confirm_view(store, view, view.assumed_view)
            print(f"Confirmed: this is view {view.id}. It will be recognised in this light from now on.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yardwatch-calibrate",
                                description="Measure the floor, so paths have metres")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--width", type=float, help="metres from corner 1 to corner 2 (asked if left out)")
    p.add_argument("--length", type=float, help="metres from corner 2 to corner 3 (asked if left out)")
    moved = p.add_mutually_exclusive_group()
    moved.add_argument("--new-view", action="store_true",
                       help="the camera has moved: leave earlier tracks and their calibration alone")
    moved.add_argument("--not-moved", action="store_true",
                       help="the camera has not moved: confirm distances marked as unconfirmed, and exit")
    p.add_argument("--list", action="store_true", help="list camera views and exit")
    p.add_argument("--source", help="override source (device index, rtsp:// URL, or video file)")
    args = p.parse_args(argv)
    if any(v is not None and not 0 < v < 1000 for v in (args.width, args.length)):
        p.error("--width and --length must be more than 0 and less than 1000 metres")

    cfg = load_config(args.config)
    if args.source is not None:
        cfg.source = args.source
        cfg = cfg.resolve_paths(Path.cwd())
    if args.list:
        return _list(cfg.movement.folder)

    spec = parse_source(cfg.source)
    try:
        frame = grab_single_frame(spec, cfg.capture)
        if args.not_moved:
            return _not_moved(cfg.movement.folder, spec.describe(), frame)
        width = args.width if args.width is not None else _ask_metres("Width (corner 1 to 2)")
        length = args.length if args.length is not None else _ask_metres("Length (corner 2 to 3)")
        picked = pick_rectangle(frame, width, length)
        if picked is None:
            print("Exited without saving.")
            return 0
        with TrackStore(cfg.movement.folder, create=True) as store:
            view, verdict = resolve_view(store, spec.describe(), frame, force_new=args.new_view)
            # An unconfirmed view gets a calibration of its own here, and so stands by itself.
            store.calibrate(view.id, *picked)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Saved the calibration for view {view.id}.")
    if verdict == SAME:
        print("It also applies to the tracks already recorded from this camera position.")
    else:
        print("This is a new camera view. If yardwatch is running, restart it to use it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
