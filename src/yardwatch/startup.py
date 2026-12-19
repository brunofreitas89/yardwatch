"""Start-of-run area check, shown before watching begins (`yardwatch --show`).

The camera is shown live with the saved areas drawn on top, so you can see
whether it has moved and nudge it back into place. Then:

    Enter / Space / K   keep the areas and start watching
    E                   draw a new alarm area (old outline shown for reference);
                        F in the editor finds the floor for you
    1-9                 draw a new version of area N from the list
    Q / Esc             quit without watching
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig, load_config
from .source import LiveView, explain_stream, open_capture, parse_source
from .zone import to_pixels
from .zone_tool import _fit, draw_others, edit_area

log = logging.getLogger("yardwatch")

WINDOW = "yardwatch - check areas"
KEEP_KEYS = {13, 10, 32, ord("k")}
QUIT_KEYS = {ord("q"), 27}


def _overlay(frame: np.ndarray, cfg: AppConfig, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    img, scale = _fit(frame)
    img = img.copy()
    for a in cfg.areas:
        pts = (to_pixels(a.points, (w, h)) * scale).astype(np.int32)
        color = (0, 0, 255) if a.alarm else (200, 180, 0)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
    img = draw_others(img, [(a.name, a.alarm, to_pixels(a.points, (w, h)) * scale) for a in cfg.areas])
    for row, text in enumerate(lines):
        y = 28 + row * 26
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (4, y - th - 8), (tw + 14, y + 8), (0, 0, 0), -1)
        cv2.putText(img, text, (9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def check_areas(config_path: Path, source: int | str, reference: Path) -> bool:
    """Show the live view with areas; let the user keep or redraw them.

    Returns True to start watching, False if the user quit.
    """
    cfg = load_config(config_path)
    spec = parse_source(source)
    # A network stream goes on while somebody draws, so it needs reading all the time.
    stream = spec.kind == "stream"
    cap = LiveView(spec, cfg.capture) if stream else open_capture(spec, cfg.capture)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open source {spec.describe()} for the area check. " + (
            explain_stream(str(spec.target), cfg.capture.rtsp_transport) if stream else
            "For a camera on macOS, grant camera access to your terminal app in "
            "System Settings > Privacy & Security > Camera."))
    last: np.ndarray | None = None
    last_at = time.monotonic()
    note = ""
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        while True:
            ok, img = cap.read()
            if ok and img is not None:
                last, last_at = img, time.monotonic()
            elif spec.kind == "file" and last is not None:
                pass  # video files: keep showing the last frame
            if last is None:
                if cv2.waitKey(30) & 0xFF in QUIT_KEYS:
                    return False
                continue

            if any(a.alarm for a in cfg.areas):
                lines = ["Camera moved? Check the areas still sit on the ground where they should.",
                         "ENTER/K: keep and start watching | E: redraw alarm area | Q: quit"]
            else:
                lines = ["No alarm area yet. Press E to draw the yard (where a person sets off the alarm).",
                         "E: draw alarm area | Q: quit"]
            if len(cfg.areas) > 1:
                lines.append("Redraw one: " + "  ".join(
                    f"{i}={a.name}" for i, a in enumerate(cfg.areas[:9], start=1)))
            if note:
                lines.append(note)
            if stream and time.monotonic() - last_at > 3:
                lines.append("CAMERA LOST: this picture is old. Trying to connect again...")
            cv2.imshow(WINDOW, _overlay(last, cfg, lines))
            key = cv2.waitKey(1 if spec.kind != "file" else 30) & 0xFF

            if key in KEEP_KEYS and not any(a.alarm for a in cfg.areas):
                note = "Draw an alarm area first (E)"
                continue
            if key in KEEP_KEYS:
                log.info("areas kept: %s", ", ".join(a.name for a in cfg.areas))
                return True
            if key in QUIT_KEYS or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False

            target = None
            if key == ord("e"):
                first = next((a for a in cfg.areas if a.alarm), None)
                # No alarm area yet (fresh config): E draws the yard.
                target = (first.name, True) if first else ("yard", True)
            elif ord("1") <= key <= ord("9") and key - ord("1") < len(cfg.areas):
                a = cfg.areas[key - ord("1")]
                target = (a.name, a.alarm)
            if target is None:
                continue
            name, alarm = target

            # Freeze the current frame and draw on it.
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
            saved = edit_area(config_path, last, name, alarm, reference, start_empty=True)
            cfg = load_config(config_path)
            note = f"'{name}' updated - ENTER to start" if saved else f"'{name}' unchanged"
            if saved:
                log.info("area '%s' redrawn at startup", name)
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
