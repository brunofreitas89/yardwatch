"""Drawing for the preview window and trigger snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .arming import ArmState
from .state import State

OUTSIDE = sv.Color.from_hex("#2ecc71")  # green: person outside the zone
INSIDE = sv.Color.from_hex("#e74c3c")  # red: person inside the zone

LOG_AREA_COLOR = sv.Color.from_hex("#00bcd4")  # areas that are only logged

DISARMED_COLOR = sv.Color.from_hex("#9e9e9e")  # alarm areas while disarmed

ZONE_COLOR = {
    State.IDLE: sv.Color.from_hex("#f1c40f"),
    State.ARMED_CANDIDATE: sv.Color.from_hex("#e67e22"),
    State.ALARMING: sv.Color.from_hex("#e74c3c"),
    State.COOLDOWN: sv.Color.from_hex("#3498db"),
}


class FrameAnnotator:
    def __init__(self) -> None:
        palette = sv.ColorPalette([OUTSIDE, INSIDE])
        self.boxes = sv.BoxAnnotator(color=palette, thickness=2)
        self.labels = sv.LabelAnnotator(color=palette, text_scale=0.5, text_padding=4)

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        in_zone: np.ndarray,
        areas: list[tuple[str, bool, np.ndarray]],
        state: State,
        status_text: str = "",
        armed: bool = True,
    ) -> np.ndarray:
        """`areas`: (name, is_alarm_area, pixel polygon). `in_zone`: per detection,
        inside an alarm area."""
        scene = frame.copy()
        for name, alarm, polygon in areas:
            color = LOG_AREA_COLOR if not alarm else ZONE_COLOR[state] if armed else DISARMED_COLOR
            scene = sv.draw_polygon(scene, polygon, color=color, thickness=3 if alarm else 2)
            x, y = polygon.min(axis=0)
            cv2.putText(scene, name, (int(x) + 4, int(y) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color.as_bgr(), 2, cv2.LINE_AA)
        if len(detections):
            lookup = in_zone.astype(np.int64)
            confs = detections.confidence if detections.confidence is not None else [None] * len(detections)
            ids = detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
            labels = [
                (f"#{int(t)} " if t is not None else "") + (f"person {c:.2f}" if c is not None else "person")
                for t, c in zip(ids, confs)
            ]
            scene = self.boxes.annotate(scene, detections, custom_color_lookup=lookup)
            scene = self.labels.annotate(scene, detections, labels=labels, custom_color_lookup=lookup)
            # Mark the feet anchor used for the zone test.
            for (x, y), inside in zip(
                detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), in_zone
            ):
                color = (INSIDE if inside else OUTSIDE).as_bgr()
                cv2.circle(scene, (int(x), int(y)), 5, color, -1)
        _status_bar(scene, f"{state.value}  {status_text}".strip(), ZONE_COLOR[state].as_bgr())
        return scene


def _status_bar(scene: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp}  {text}"
    (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(scene, (0, 0), (tw + 16, th + base + 12), (0, 0, 0), -1)
    cv2.putText(scene, line, (8, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_arm_state(scene: np.ndarray, arm: ArmState) -> None:
    """Armed or disarmed, under the status bar: too big to miss, and worded, not
    only coloured. Preview only, so it's drawn in place."""
    text = f"{arm.describe()}   A: {'disarm' if arm.armed else 'arm'}"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    top = 34
    fill = (40, 110, 30) if arm.armed else (0, 190, 255)  # BGR: green / amber
    ink = (255, 255, 255) if arm.armed else (0, 0, 0)
    cv2.rectangle(scene, (0, top), (tw + 16, top + th + base + 12), fill, -1)
    cv2.putText(scene, text, (8, top + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, 2, cv2.LINE_AA)


def draw_problems(scene: np.ndarray, problems: list[str]) -> None:
    """What isn't working right now, in red under the arm state. Drawn in place."""
    top = 72
    for text in problems:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(scene, (0, top), (tw + 16, top + th + base + 12), (0, 0, 220), -1)
        cv2.putText(scene, text, (8, top + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        top += th + base + 18


def save_snapshot(image: np.ndarray, folder: Path, quality: int = 90) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3] + ".jpg"
    path = folder / name
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"failed to write snapshot {path}")
    return path
