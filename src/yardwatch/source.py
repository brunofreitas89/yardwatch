"""Video sources: local camera, RTSP stream, or video file.

Live sources (camera / RTSP) are read on a background thread that keeps only
the newest frame, so the detector always works on "now" rather than on a
backlog of buffered frames. If the camera drops, the thread reconnects with
exponential backoff. Video files are read in order with no frames dropped, so
test runs are repeatable.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .config import CaptureConfig

log = logging.getLogger(__name__)

STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://")
CONSECUTIVE_READ_FAILURES_BEFORE_RECONNECT = 5


@dataclass(frozen=True)
class SourceSpec:
    kind: Literal["device", "stream", "file"]
    target: int | str

    def describe(self) -> str:
        if self.kind == "stream":
            return _redact(str(self.target))
        return f"{self.kind}:{self.target}"


@dataclass(frozen=True)
class Frame:
    index: int  # running count of frames delivered by the source
    image: np.ndarray
    timestamp: float  # seconds: monotonic clock for live, video time for files

    @property
    def wh(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


def parse_source(value: int | str) -> SourceSpec:
    if isinstance(value, int):
        return SourceSpec("device", value)
    s = str(value).strip()
    if s.isdigit():
        return SourceSpec("device", int(s))
    if s.lower().startswith(STREAM_SCHEMES):
        return SourceSpec("stream", s)
    return SourceSpec("file", str(Path(s).expanduser()))


def _redact(url: str) -> str:
    """Hide credentials in rtsp://user:pass@host URLs before logging."""
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return url


class FrameSource(ABC):
    is_live: bool

    @abstractmethod
    def frames(self, stop: threading.Event) -> Iterator[Frame]: ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_capture(spec: SourceSpec, cfg: CaptureConfig) -> cv2.VideoCapture:
    if spec.kind == "device":
        cap = cv2.VideoCapture(int(spec.target), cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        return cap
    if spec.kind == "stream":
        if str(spec.target).lower().startswith(("rtsp://", "rtsps://")):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{cfg.rtsp_transport}"
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(cfg.open_timeout_seconds * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(cfg.read_timeout_seconds * 1000),
        ]
        return cv2.VideoCapture(str(spec.target), cv2.CAP_FFMPEG, params)
    return cv2.VideoCapture(str(spec.target))


class FileSource(FrameSource):
    is_live = False

    def __init__(self, spec: SourceSpec, cfg: CaptureConfig) -> None:
        if not Path(str(spec.target)).exists():
            raise FileNotFoundError(f"Video file not found: {spec.target}")
        self.spec = spec
        self.cap = open_capture(spec, cfg)
        if not self.cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video file: {spec.target}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0

    def frames(self, stop: threading.Event) -> Iterator[Frame]:
        index = 0
        while not stop.is_set():
            ok, img = self.cap.read()
            if not ok:
                log.info("end of video file after %d frames", index)
                return
            yield Frame(index=index, image=img, timestamp=index / self.fps)
            index += 1

    def close(self) -> None:
        self.cap.release()


class LiveSource(FrameSource):
    """Camera or RTSP source with a latest-frame reader thread and reconnect."""

    is_live = True

    def __init__(
        self,
        spec: SourceSpec,
        cfg: CaptureConfig,
        on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """`on_frame` is called from the reader thread with every captured frame
        (e.g. to feed the recorder at full frame rate). It must be fast."""
        self.spec = spec
        self.cfg = cfg
        self.on_frame = on_frame
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._reader, name="frame-reader", daemon=True)
        self._thread.start()

    def frames(self, stop: threading.Event) -> Iterator[Frame]:
        last_index = -1
        waiting_since = time.monotonic()
        warned = False
        while not stop.is_set() and not self._closing.is_set():
            with self._cond:
                self._cond.wait_for(
                    lambda: (self._latest is not None and self._latest.index > last_index)
                    or self._closing.is_set(),
                    timeout=0.5,
                )
                frame = self._latest
            if frame is None or frame.index <= last_index:
                if not warned and time.monotonic() - waiting_since > 10:
                    log.warning("no frames from %s for 10s", self.spec.describe())
                    warned = True
                continue
            last_index = frame.index
            waiting_since = time.monotonic()
            warned = False
            yield frame

    def _reader(self) -> None:
        backoff = self.cfg.reconnect_initial_backoff_seconds
        index = 0
        first_connect = True
        while not self._closing.is_set():
            cap = open_capture(self.spec, self.cfg)
            if not cap.isOpened():
                cap.release()
                hint = (
                    " (on macOS, check Privacy & Security > Camera for your terminal app)"
                    if self.spec.kind == "device" and first_connect
                    else ""
                )
                log.error(
                    "cannot open source=%s; retrying in %.1fs%s",
                    self.spec.describe(), backoff, hint,
                )
                if self._closing.wait(backoff):
                    break
                backoff = min(backoff * 2, self.cfg.reconnect_max_backoff_seconds)
                continue

            event = "connected" if first_connect else "reconnected"
            log.info(
                "%s source=%s resolution=%dx%d", event, self.spec.describe(),
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            first_connect = False
            failures = 0
            got_frame = False
            while not self._closing.is_set():
                ok, img = cap.read()
                if not ok or img is None:
                    failures += 1
                    if failures >= CONSECUTIVE_READ_FAILURES_BEFORE_RECONNECT:
                        log.warning("source=%s stopped delivering frames; reconnecting", self.spec.describe())
                        break
                    time.sleep(0.05)
                    continue
                failures = 0
                if not got_frame:
                    got_frame = True
                    backoff = self.cfg.reconnect_initial_backoff_seconds
                with self._cond:
                    self._latest = Frame(index=index, image=img, timestamp=time.monotonic())
                    self._cond.notify_all()
                if self.on_frame is not None:
                    try:
                        self.on_frame(img)
                    except Exception:
                        log.exception("on_frame callback failed")
                index += 1
            cap.release()
            if not self._closing.is_set() and not got_frame:
                if self._closing.wait(backoff):
                    break
                backoff = min(backoff * 2, self.cfg.reconnect_max_backoff_seconds)

    def close(self) -> None:
        self._closing.set()
        with self._cond:
            self._cond.notify_all()
        # A blocked cap.read() is bounded by the read timeout; don't hang shutdown on it.
        self._thread.join(timeout=self.cfg.read_timeout_seconds + 1)


def open_source(
    spec: SourceSpec, cfg: CaptureConfig, on_frame: Callable[[np.ndarray], None] | None = None
) -> FrameSource:
    if spec.kind == "file":
        return FileSource(spec, cfg)
    return LiveSource(spec, cfg, on_frame=on_frame)


def grab_single_frame(spec: SourceSpec, cfg: CaptureConfig, warmup_frames: int = 15) -> np.ndarray:
    """One frame for the zone tool. Skips a few frames on cameras so exposure settles."""
    cap = open_capture(spec, cfg)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open source {spec.describe()}. For a camera on macOS, grant "
                "camera access to your terminal app in System Settings > Privacy & Security > Camera."
            )
        n = warmup_frames if spec.kind != "file" else 1
        frame = None
        for _ in range(max(n, 1) * 4):
            ok, img = cap.read()
            if ok and img is not None:
                frame = img
                n -= 1
                if n <= 0:
                    break
        if frame is None:
            raise RuntimeError(f"Source {spec.describe()} opened but returned no frames")
        return frame
    finally:
        cap.release()
