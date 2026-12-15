"""Interactive area editor.

    uv run yardwatch-zone                          edit the alarm area (default "yard")
    uv run yardwatch-zone --area porch             create/edit a logged-only area
    uv run yardwatch-zone --area porch --alarm     ...that also sounds the alarm
    uv run yardwatch-zone --list | --delete NAME

Left click  add point          u / right click  undo last point
r           reset              s                save to config.yaml + reference image
q / Esc     quit without saving

Other areas are shown faintly for reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import delete_area, load_config, save_area
from .source import grab_single_frame, parse_source
from .zone import to_normalized, to_pixels

WINDOW = "yardwatch zone setup"
MAX_DISPLAY_WIDTH = 1280
HELP = "L-click: add | U/R-click: undo | R: reset | S: save | Q/Esc: quit"


def draw_others(img: np.ndarray, others: list[tuple[str, bool, np.ndarray]]) -> np.ndarray:
    for name, alarm, pts in others:
        color = (80, 80, 255) if alarm else (200, 180, 0)
        cv2.polylines(img, [pts.astype(np.int32)], True, color, 1, cv2.LINE_AA)
        x, y = pts.min(axis=0)
        cv2.putText(img, name + (" (alarm)" if alarm else ""), (int(x) + 4, int(y) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def draw(frame: np.ndarray, points: list[tuple[int, int]], message: str = "") -> np.ndarray:
    img = frame.copy()
    if len(points) >= 3:
        overlay = img.copy()
        cv2.fillPoly(overlay, [np.array(points, np.int32)], (0, 200, 255))
        img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    if len(points) >= 2:
        cv2.polylines(img, [np.array(points, np.int32)], len(points) >= 3, (0, 200, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(points):
        cv2.circle(img, (x, y), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for row, text in enumerate([HELP, message] if message else [HELP]):
        y = 28 + row * 28
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (4, y - th - 8), (tw + 14, y + 8), (0, 0, 0), -1)
        cv2.putText(img, text, (9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yardwatch-zone", description="Draw named areas")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--area", help="area name to create or edit (default: first alarm area, or 'yard')")
    flag = p.add_mutually_exclusive_group()
    flag.add_argument("--alarm", dest="alarm", action="store_true", default=None,
                      help="a person in this area sounds the alarm")
    flag.add_argument("--no-alarm", dest="alarm", action="store_false",
                      help="this area is only logged")
    p.add_argument("--list", action="store_true", help="list areas and exit")
    p.add_argument("--delete", metavar="NAME", help="delete an area and exit")
    p.add_argument("--source", help="override source (device index, rtsp:// URL, or video file)")
    p.add_argument("--reference", type=Path, help="where to save the reference image "
                   "(default: zone_reference.jpg next to the config)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.list:
        if not cfg.areas:
            print("No areas yet. Draw one with: uv run yardwatch-zone --area yard --alarm")
        for a in cfg.areas:
            print(f"{a.name:<20} {'ALARM' if a.alarm else 'log only':<9} {len(a.points)} points")
        return 0
    if args.delete:
        if delete_area(args.config, args.delete):
            print(f"Deleted area '{args.delete}'.")
            return 0
        print(f"No area named '{args.delete}'.", file=sys.stderr)
        return 1

    alarm_names = [a.name for a in cfg.areas if a.alarm]
    name = args.area or (alarm_names[0] if alarm_names else "yard")
    existing = next((a for a in cfg.areas if a.name == name), None)
    # A brand-new area defaults to log-only, except the very first one (the yard).
    alarm = args.alarm if args.alarm is not None else (existing.alarm if existing else not cfg.areas)

    source = args.source if args.source is not None else cfg.source
    try:
        frame = grab_single_frame(parse_source(source), cfg.capture)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    reference = args.reference or (args.config.resolve().parent / "zone_reference.jpg")
    saved = edit_area(args.config, frame, name, alarm, reference)
    if not saved:
        print("Exited without saving.")
    return 0


def _fit(frame: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / w)
    return (cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame), scale


def save_reference(config_path: Path, frame: np.ndarray, reference: Path) -> None:
    h, w = frame.shape[:2]
    areas = load_config(config_path).areas
    ref = draw_others(frame.copy(), [(a.name, a.alarm, to_pixels(a.points, (w, h))) for a in areas])
    cv2.imwrite(str(reference), ref)


def edit_area(
    config_path: Path,
    frame: np.ndarray,
    name: str,
    alarm: bool,
    reference: Path,
    start_empty: bool = False,
) -> bool:
    """Draw/edit one area on `frame`. Returns True if it was saved.

    With start_empty the old outline is shown faintly as "<name> (old)" and you
    start a fresh polygon (used after the camera has moved).
    """
    cfg = load_config(config_path)
    existing = next((a for a in cfg.areas if a.name == name), None)
    h, w = frame.shape[:2]
    display_base, scale = _fit(frame)
    others = [
        (a.name, a.alarm, to_pixels(a.points, (w, h)) * scale) for a in cfg.areas if a.name != name
    ]
    if existing and start_empty:
        others.append((f"{name} (old)", existing.alarm, to_pixels(existing.points, (w, h)) * scale))
    display_base = draw_others(display_base.copy(), others)

    # Points are kept in full-frame pixels; display coords are mapped by `scale`.
    points: list[tuple[int, int]] = (
        [tuple(map(int, pt)) for pt in to_pixels(existing.points, (w, h))]
        if existing and not start_empty else []
    )
    kind = "ALARM area" if alarm else "logged area"
    if start_empty:
        message = f"Drawing a new '{name}' ({kind}) - S to save, Q to go back"
    else:
        message = f"Editing '{name}' ({kind})" + (" - loaded from config" if existing else " - new")

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((min(int(round(x / scale)), w - 1), min(int(round(y / scale)), h - 1)))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    saved = False

    while True:
        shown = [(int(x * scale), int(y * scale)) for x, y in points]
        cv2.imshow(WINDOW, draw(display_base, shown, message))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("u") and points:
            points.pop()
        elif key == ord("r"):
            points.clear()
            message = f"Editing '{name}' ({kind}) - reset"
        elif key == ord("s"):
            if len(points) < 3:
                message = "Need at least 3 points to save"
                continue
            try:
                save_area(config_path, name, to_normalized(points, (w, h)), alarm=alarm)
            except Exception as e:
                message = f"Not saved: {e}"[:120]
                continue
            save_reference(config_path, frame, reference)
            message = f"Saved '{name}' ({len(points)} points) to {config_path.name} and {reference.name}"
            saved = True
            print(message)
            if start_empty:
                break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyWindow(WINDOW)
    cv2.waitKey(1)
    return saved

if __name__ == "__main__":
    sys.exit(main())
