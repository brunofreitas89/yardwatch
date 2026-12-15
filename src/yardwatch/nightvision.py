"""Night vision: lift dark frames for the preview and (optionally) for detection.

An ordinary webcam has no infrared light or sensor, so this can only brighten
what the camera already caught. It can't see in true darkness.

Two rules shape the code:

- The camera's frame is never modified. The recorder holds the same array and
  writes it out later from another thread, and clips are evidence. Every
  function here returns a new array or the untouched original.
- Nothing here may stop detection. If enhancement fails it is logged once and
  the original frame is used from then on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .config import NightVisionConfig

log = logging.getLogger(__name__)

# Chosen by measuring yolo26n on real night footage; see "Night vision" in the
# README. Local contrast (CLAHE) and stronger lifts look better to people but
# made detection worse.
# (average brightness to lift towards, 0-255; strongest gamma allowed)
DETECT_LIFT = (45.0, 0.7)
SHOW_LIFT = (90.0, 0.35)
MAX_GAP_SECONDS = 2.0  # longer without a frame and the hold time starts over
TOO_DARK = 20.0  # below this, people were often missed even with enhancement
BLUR_SIGMA = 1.2  # softens sensor noise; for a 1280-pixel-wide frame, scaled for others


def brightness(image: np.ndarray) -> float:
    """Average brightness, 0 (black) to 255, from a sparse grid of pixels."""
    return float(cv2.cvtColor(np.ascontiguousarray(image[::8, ::8]), cv2.COLOR_BGR2GRAY).mean())


def soften(image: np.ndarray) -> np.ndarray:
    """Light blur against sensor noise, the same strength at any resolution."""
    sigma = BLUR_SIGMA * image.shape[1] / 1280
    if sigma < 0.5:  # small frames have already had their noise averaged out
        return image
    size = 2 * int(2 * sigma + 0.5) + 1
    return cv2.GaussianBlur(image, (size, size), sigma)


def lift(image: np.ndarray, luma: float, target: float, min_gamma: float) -> np.ndarray:
    """New image, gamma-brightened from average brightness `luma` towards
    `target`. Never darkens."""
    level = min(max(luma, 1.0), 254.0) / 255
    gamma = float(np.clip(np.log(target / 255) / np.log(level), min_gamma, 1.0))
    table = (255 * (np.arange(256) / 255) ** gamma + 0.5).astype(np.uint8)
    return cv2.LUT(image, table)


class DarkSwitch:
    """Decides when it's night. Two thresholds and a hold time (hysteresis), so
    dusk, a passing car or the black first frames of a webcam don't flip it.
    The hold time needs a steady run of frames: time with no picture (a camera
    dropout) isn't evidence, so it starts the wait again."""

    def __init__(self, dark_below: float, bright_above: float, hold_seconds: float) -> None:
        self.dark_below = dark_below
        self.bright_above = bright_above
        self.hold_seconds = hold_seconds
        self.dark = False
        self._since: float | None = None  # when the picture first disagreed with `dark`
        self._last: float | None = None  # previous frame

    def update(self, ts: float, luma: float) -> bool:
        if self._last is not None and ts - self._last > MAX_GAP_SECONDS:
            self._since = None
        self._last = ts
        crossed = luma > self.bright_above if self.dark else luma < self.dark_below
        if not crossed:
            self._since = None
        elif self._since is None:
            self._since = ts
        elif ts - self._since >= self.hold_seconds:
            self.dark = not self.dark
            self._since = None
        return self.dark


@dataclass(frozen=True)
class NightView:
    detect: np.ndarray  # what the person detector should look at
    show: np.ndarray  # what the preview should show


class NightVision:
    def __init__(self, cfg: NightVisionConfig) -> None:
        self.cfg = cfg
        self.active = cfg.mode == "on"
        self.luma: float | None = None
        self._switch = DarkSwitch(cfg.dark_below, cfg.bright_above, cfg.hold_seconds)
        self._failed = False
        if cfg.mode != "auto":
            log.info("night vision %s (night_vision.mode: %s)", cfg.mode.upper(), cfg.mode)

    @property
    def log_mode(self) -> str:
        """For the periodic stats line, e.g. `auto:on`."""
        return "failed" if self._failed else f"{self.cfg.mode}:{'on' if self.active else 'off'}"

    @property
    def status(self) -> str:
        """Short text for the preview's status bar; empty in normal daylight."""
        if self._failed:
            return "NIGHT VISION FAILED"
        return f"NIGHT VISION ({self.cfg.mode})" if self.active else ""

    def view(self, image: np.ndarray, ts: float, detecting: bool, showing: bool) -> NightView:
        """Frames to detect on and to show. `image` itself is never changed."""
        if self.cfg.mode == "off" or self._failed:
            return NightView(image, image)
        try:
            self.luma = brightness(image)
            if self.cfg.mode == "auto":
                dark = self._switch.update(ts, self.luma)
                if dark != self.active:
                    self.active = dark
                    log.info("night vision %s (auto) brightness=%.0f detection_enhanced=%s",
                             "ON" if dark else "OFF", self.luma, dark and self.cfg.enhance_detection)
            for_detection = detecting and self.cfg.enhance_detection
            if not self.active or not (for_detection or showing):
                return NightView(image, image)
            # A light can come on while the mode is still active (hold time, or
            # mode: on). The blur caused extra wrong detections on bright frames,
            # so those go to the detector as they are.
            bright = self.luma > self.cfg.bright_above
            soft = image if bright else soften(image)
            return NightView(
                detect=lift(soft, self.luma, *DETECT_LIFT) if for_detection and not bright else image,
                show=lift(soft, self.luma, *SHOW_LIFT) if showing else image,
            )
        except Exception:
            self._failed = True
            self.active = False
            log.exception("night vision failed; carrying on with the camera's own picture")
            return NightView(image, image)
