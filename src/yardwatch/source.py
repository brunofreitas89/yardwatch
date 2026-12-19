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
import re
import socket
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import cv2
import numpy as np

from .config import CaptureConfig

log = logging.getLogger(__name__)

_CREDENTIALS = re.compile(r"""(\b[a-z][a-z0-9+]*://)[^\s"'<>]*@""", re.IGNORECASE)
_QUERY_SECRET = re.compile(r"""([?&](?:pass|password|pwd|token)=)[^\s"'<>&]*""", re.IGNORECASE)

STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://")
CONSECUTIVE_READ_FAILURES_BEFORE_RECONNECT = 5
# How OpenCV opens a network stream. Without nobuffer, the frames read while
# working out the format stay queued; with more than one decoding thread, ffmpeg
# holds back a frame per thread. Measured on 14 cores at 30 fps: 0.58 s behind
# with the defaults, 0.14 s with these. nobuffer throws away what it reads while
# working out the format, so that has to be short (microseconds), or a camera
# with few keyframes takes 10 s to start.
STREAM_OPTIONS = "fflags;nobuffer|analyzeduration;1000000"
STREAM_DECODER_THREADS = 1


@dataclass(frozen=True)
class SourceSpec:
    kind: Literal["device", "stream", "file"]
    target: int | str

    def describe(self) -> str:
        if self.kind == "stream":
            return redact_text(str(self.target))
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


def redact_text(text: str) -> str:
    """Hide the login in rtsp://user:pass@host URLs, also inside longer text such
    as ffmpeg's error messages. Up to the last @, as a password may contain one."""
    return _QUERY_SECRET.sub(r"\1***", _CREDENTIALS.sub(r"\1***@", text))


def repeated(times: int) -> int:
    """Log level for something that fails again and again, for hours perhaps: an
    error the first few times and now and then, else only visible with DEBUG."""
    return logging.ERROR if times <= 3 or times % 60 == 0 else logging.DEBUG


class FrameSource(ABC):
    is_live: bool

    @abstractmethod
    def frames(self, stop: threading.Event, idle: float | None = None) -> Iterator[Frame | None]:
        """With `idle`, a live source also yields None each time that many seconds
        pass without a frame, so the caller can carry on while the camera is gone."""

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
        options = STREAM_OPTIONS
        if str(spec.target).lower().startswith(("rtsp://", "rtsps://")):
            options = f"rtsp_transport;{cfg.rtsp_transport}|{options}"
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(cfg.open_timeout_seconds * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(cfg.read_timeout_seconds * 1000),
            cv2.CAP_PROP_N_THREADS, STREAM_DECODER_THREADS,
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

    def frames(self, stop: threading.Event, idle: float | None = None) -> Iterator[Frame | None]:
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

    def frames(self, stop: threading.Event, idle: float | None = None) -> Iterator[Frame | None]:
        last_index = -1
        waiting_since = time.monotonic()
        warned = False
        while not stop.is_set() and not self._closing.is_set():
            with self._cond:
                self._cond.wait_for(
                    lambda: (self._latest is not None and self._latest.index > last_index)
                    or self._closing.is_set(),
                    timeout=idle or 0.5,
                )
                frame = self._latest
            if frame is None or frame.index <= last_index:
                if not warned and time.monotonic() - waiting_since > 10:
                    log.warning("no frames from %s for 10s", self.spec.describe())
                    warned = True
                if idle is not None and not self._closing.is_set():
                    yield None
                continue
            last_index = frame.index
            waiting_since = time.monotonic()
            warned = False
            yield frame

    def _reader(self) -> None:
        backoff = self.cfg.reconnect_initial_backoff_seconds
        index = 0
        first_connect = True
        explained = False
        tries = 0  # in a row
        while not self._closing.is_set():
            cap = open_capture(self.spec, self.cfg)
            if not cap.isOpened():
                cap.release()
                hint = (
                    " (on macOS, check Privacy & Security > Camera for your terminal app)"
                    if self.spec.kind == "device" and first_connect
                    else ""
                )
                tries += 1
                log.log(
                    repeated(tries), "cannot open source=%s; retrying in %.1fs%s",
                    self.spec.describe(), backoff, hint,
                )
                if self.spec.kind == "stream" and not explained:
                    explained = True  # once per outage: it takes a moment
                    log.error("%s", explain_stream(str(self.spec.target), self.cfg.rtsp_transport))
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
                asked = time.monotonic()
                ok, img = cap.read()
                if ok and self.spec.kind == "stream" and time.monotonic() - asked > 0.8 * self.cfg.read_timeout_seconds:
                    # Nothing came until the time-out, and then ffmpeg hands over a
                    # picture it still had. That one is old: it must not pass for now.
                    log.warning("source=%s stalled; reconnecting", self.spec.describe())
                    break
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
                    explained, tries = False, 0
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


class LiveView:
    """Reads a live source like cv2.VideoCapture, but always the newest frame and
    with reconnecting. For windows that may leave a stream unread for minutes
    (somebody is drawing): a capture read directly would come back far behind, or
    cut off by the server."""

    def __init__(self, spec: SourceSpec, cfg: CaptureConfig) -> None:
        self._source = LiveSource(spec, cfg)
        self._stop = threading.Event()
        self._frames = self._source.frames(self._stop, idle=0.05)
        self._first: np.ndarray | None = None
        deadline = time.monotonic() + cfg.open_timeout_seconds
        while self._first is None and time.monotonic() < deadline:
            frame = next(self._frames, None)
            self._first = frame.image if frame else None

    def isOpened(self) -> bool:  # noqa: N802 - cv2's name
        return self._first is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = next(self._frames, None)
        return (True, frame.image) if frame else (False, None)

    def release(self) -> None:
        self._stop.set()
        self._source.close()


def _open_hint(spec: SourceSpec) -> str:
    if spec.kind == "stream":
        return "Run `uv run yardwatch-check`: it says what is wrong with the connection."
    return ("For a camera on macOS, grant camera access to your terminal app in "
            "System Settings > Privacy & Security > Camera.")


def explain_stream(url: str, transport: str = "tcp", timeout: float = 5.0) -> str:
    """Why a network stream doesn't open, in words the owner can act on."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port or {"rtsp": 554, "rtsps": 322, "http": 80,
                                                          "https": 443, "rtmp": 1935}[parts.scheme.lower()]
    except (ValueError, KeyError):
        return f"not a valid camera address: {redact_text(url)}"
    try:
        socket.create_connection((host, port), timeout).close()
    except socket.gaierror:
        return f"no computer called '{host}' on this network: check the name or use its IP address"
    except ConnectionRefusedError:
        return f"{host} is there, but nothing is listening on port {port}: is the camera service running on it?"
    except OSError as e:
        return (f"{host} doesn't answer ({e.strerror or 'timed out'}): is it switched on and on this network? "
                "On a Mac, also check System Settings > Privacy & Security > Local Network for your terminal app")
    cmd = ["ffprobe", "-v", "error"]
    if parts.scheme.lower().startswith("rtsp"):
        cmd += ["-rtsp_transport", transport]
    try:
        p = subprocess.run([*cmd, "-i", url], capture_output=True, text=True, errors="replace", timeout=timeout + 5)
    except subprocess.TimeoutExpired:
        return f"{host} accepts the connection, but sends no video"
    except OSError:
        return f"{host} answers on port {port}, but the stream doesn't open"
    if p.returncode == 0:
        return f"{host} answers and has a stream now"
    if "401" in p.stderr or "403" in p.stderr:
        return f"{host} refuses the user name or password in `source`"
    if "404" in p.stderr:
        return (f"{host} answers, but has no video at '{parts.path}' right now: "
                "is the webcam plugged into it, and is the address right?")
    last = (p.stderr.strip().splitlines() or ["no reason given"])[-1]
    return f"{host} answers, but the stream doesn't open: {redact_text(last)}"


def grab_single_frame(spec: SourceSpec, cfg: CaptureConfig, warmup_frames: int = 15) -> np.ndarray:
    """One frame for the zone tool. Skips a few frames on cameras so exposure settles."""
    cap = open_capture(spec, cfg)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open source {spec.describe()}. {_open_hint(spec)}"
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
