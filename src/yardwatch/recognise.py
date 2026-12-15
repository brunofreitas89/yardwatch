"""Recognises returning people while yardwatch runs.

The main loop only cuts a few pictures out of the frames. When a visit ends, they
go to a worker thread that makes the vectors, compares them with people seen
before and saves the result. If the worker can't keep up, visits are skipped, and
if a model is missing, nobody is recognised; nothing in here may delay or stop
detection or the alarm, or change when it sounds.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .config import PeopleConfig
from .events import WallClock
from .features import BodyEncoder, FaceEncoder, unit
from .floor import EDGE_MARGIN, foot_point
from .height import Height, measure
from .matching import Look, split
from .people import DB_NAME, MIXED, UNCLEAR, PeopleStore, SeenVisit
from .tracks import TrackStore
from .visits import Visit, VisitTracker

log = logging.getLogger(__name__)

MAX_PICTURES = 8  # per visit, spread over its whole length
FIRST_INTERVAL = 0.5  # seconds between pictures; doubles each time there are too many
MIN_PICTURES = 3  # fewer good ones than this and the visit isn't compared
MAX_OPEN = 12  # people followed at the same time, to limit memory
MAX_WAITING = 16  # finished visits waiting for the worker
MAX_POSTURES = 200

# A good picture: big enough, sure, whole, and not covered by somebody else.
MIN_BOX_HEIGHT = 100  # pixels
MIN_CONFIDENCE = 0.6
BOX_SHAPE = (1.5, 4.5)  # height / width of somebody standing or walking
MAX_COVERED = 0.2
MIN_LIGHT = 30.0  # mean brightness 0..255
MIN_CONTRAST = 10.0
# Below these, clothes can't be told apart well enough to be sure of anybody.
DARK = 60.0  # mean brightness
GREY = 3.0  # mean difference between the colour channels: an infrared picture

TOGETHER_CHECKS = 3  # checks with both in view before two visits can't simply be matched
MAX_OVERLAP = 0.3  # boxes that always share more than this may be one person detected twice

TRACK_WAIT = 3.0  # positions are saved every 2 s; needed for the height
PRUNE_SECONDS = 3600.0
RETRY_SECONDS = 600.0  # after a model couldn't be loaded
CLOSE_SECONDS = 10.0


@dataclass
class _Open:
    """What is collected while a visit goes on."""

    visit: Visit
    pictures: list[tuple[float, np.ndarray]] = field(default_factory=list)
    interval: float = FIRST_INTERVAL
    next_picture: float = float("-inf")
    postures: list[tuple[float, float, float]] = field(default_factory=list)  # x and y of feet, y of head
    next_posture: float = float("-inf")
    together: set[str] = field(default_factory=set)  # visits of certainly somebody else
    close: set[str] = field(default_factory=set)  # in view too, but maybe the same person detected twice


@dataclass(frozen=True)
class _Finished:
    visit_id: str
    start: float
    end: float
    pictures: list[np.ndarray]
    postures: list[tuple[float, float, float]]
    together: set[str]
    close: set[str]


def poor_light(crop: np.ndarray) -> bool:
    small = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float((small.max(axis=2) - small.min(axis=2)).mean()) < GREY or float(small.mean()) < DARK


def usable(crop: np.ndarray) -> bool:
    """Enough light and contrast to recognise anything."""
    small = cv2.cvtColor(cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(small.mean()) >= MIN_LIGHT and float(small.std()) >= MIN_CONTRAST


def look_of(pictures: list[np.ndarray], body, face=None, height: Height | None = None,
            ) -> tuple[Look, str | None, tuple[Look, ...]]:
    """(what the visit's person looks like, UNCLEAR/MIXED/None, the parts if MIXED).
    `body` and `face` turn a picture into a vector."""
    pictures = [p for p in pictures if usable(p)]
    if len(pictures) < MIN_PICTURES:
        return Look(height=height), UNCLEAR, ()
    vectors = [body(p) for p in pictures]
    poor = sum(map(poor_light, pictures)) * 2 > len(pictures)
    at = split(vectors)
    if at is not None:
        # Not one person's height or face either.
        parts = tuple(Look(unit(np.mean(v, axis=0)), poor_light=poor) for v in (vectors[:at], vectors[at:]))
        return Look(poor_light=poor), MIXED, parts
    faces = [f for p in pictures if (f := face(p)) is not None] if face else []
    return Look(unit(np.mean(vectors, axis=0)), unit(np.mean(faces, axis=0)) if faces else None, height, poor), None, ()


class _Worker:
    def __init__(self, cfg: PeopleConfig, models: Path, movement: Path | None) -> None:
        self.cfg = cfg
        self.models = models
        self.movement = movement
        self.queue: queue.Queue[_Finished] = queue.Queue(MAX_WAITING)
        self._stop = threading.Event()
        self._encoders: tuple | None = None
        self._retry_at = float("-inf")
        self._last_prune = float("-inf")
        self._store: PeopleStore | None = None
        self._thread = threading.Thread(target=self._run, name="people", daemon=True)
        self._thread.start()

    def close(self, timeout: float = CLOSE_SECONDS) -> None:
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            log.warning("people: still busy; the last visits are not compared")

    def _run(self) -> None:
        self._guard(self._tidy)
        while True:
            try:
                job = self.queue.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set():
                    break
                self._guard(self._tidy)
                continue
            self._guard(self._handle, job)
        if self._store is not None:
            self._store.close()

    def _guard(self, work: Callable, *args) -> None:
        try:
            work(*args)
        except Exception:
            log.exception("people: %s failed", work.__name__.strip("_"))

    def _open_store(self) -> PeopleStore:
        if self._store is None:
            self._store = PeopleStore(self.cfg.folder, create=self.cfg.enabled)
        return self._store

    def _tidy(self) -> None:
        if time.monotonic() - self._last_prune < PRUNE_SECONDS:
            return
        self._last_prune = time.monotonic()
        deleted = self._open_store().prune(self.cfg.retention_days)
        if deleted:
            log.info("people: deleted %d visits older than %g days", deleted, self.cfg.retention_days)

    def _load(self) -> tuple | None:
        """(body, face or None), or None if there is no appearance model."""
        if self._encoders is None and time.monotonic() >= self._retry_at:
            self._retry_at = time.monotonic() + RETRY_SECONDS
            try:
                body = BodyEncoder(self.models)
            except Exception as e:
                log.error("people are not recognised: can't load the appearance model (%s). "
                          "Trying again in %.0f min", e, RETRY_SECONDS / 60)
                return None
            face = None
            if self.cfg.faces:
                try:
                    face = FaceEncoder(self.models)
                except Exception as e:
                    log.error("faces are not used in this run: can't load the face models (%s)", e)
            self._encoders = (body, face)
        return self._encoders

    def _handle(self, job: _Finished) -> None:
        store = self._open_store()
        store.add_together([(job.visit_id, other) for other in job.together], job.end)
        store.add_together([(job.visit_id, other) for other in job.close - job.together], job.end, sure=False)
        encoders = self._load()
        if encoders is None:
            return
        body, face = encoders
        look, outcome, parts = look_of(job.pictures, body, face, self._height(job))
        link = store.add(SeenVisit(
            job.visit_id, job.start, job.end, look, body.model, face.model if face else "",
            max(job.pictures, key=lambda p: p.shape[0]) if job.pictures else None, outcome, parts))
        if link is None:
            log.info("visit %s was already compared", job.visit_id)
        else:
            # Numbers only: a name in the log would outlast `yardwatch-people forget`.
            log.info("visit %s: %s, %s%s", job.visit_id, f"person {link.person.id}" if link.person else "nobody",
                     link.outcome, "".join(f", possibly person {m.person.id}" for m in link.maybe))

    def _height(self, job: _Finished) -> Height | None:
        if self.movement is None or not job.postures:
            return None
        try:
            deadline = time.monotonic() + TRACK_WAIT
            while True:
                try:
                    with TrackStore(self.movement) as tracks:
                        track = tracks.track(job.visit_id)
                except FileNotFoundError:
                    track = None
                if track is not None or self._stop.is_set() or time.monotonic() > deadline:
                    break
                self._stop.wait(0.5)
            if track is None or track.shared_id:
                return None
            # Whether the camera is still where it was calibrated is only known after its
            # next check. Until then a height is good enough to hold against a match, which
            # makes it "possible" at worst; `yardwatch-people` only shows confirmed ones.
            return measure(track.view.plane, job.postures)
        except Exception:
            log.exception("people: could not measure the height")
            return None


class PeopleRecorder:
    """The main loop's side. Does nothing in walk tests. With `enabled: false`, only
    the worker runs, to delete what was saved earlier once it is old enough."""

    def __init__(self, cfg: PeopleConfig, wall: Callable[[float], datetime] | WallClock, models: Path,
                 movement: Path | None = None, test: bool = False) -> None:
        """`movement`: folder of the movement database, for heights."""
        self.wall = wall
        self._on = cfg.enabled and not test
        wanted = self._on or (not test and (Path(cfg.folder) / DB_NAME).exists())
        self._worker = _Worker(cfg, models, movement) if wanted else None
        self._open: dict[str, _Open] = {}
        self._pairs: dict[tuple[str, str], tuple[int, int]] = {}  # checks in view together, and apart
        self._last_error = float("-inf")
        self._dropped = 0

    def update(self, ts: float, detections: sv.Detections, visits: VisitTracker, frame: np.ndarray) -> None:
        """Call after `visits.update()` for the same check, before drawing on the frame."""
        if not self._on:
            return
        try:
            self._update(ts, detections, visits, frame)
        except Exception:
            self._log_error("collecting pictures of people failed")

    def close(self) -> None:
        """Call after the movement recorder has saved its positions."""
        if self._worker is None:
            return
        try:
            for visit_id in list(self._open):
                self._finish(visit_id)
            self._worker.close()
        except Exception:
            self._log_error("closing people failed")

    def _log_error(self, message: str) -> None:
        if time.monotonic() - self._last_error >= 60:
            self._last_error = time.monotonic()
            log.exception(message)

    def _update(self, ts: float, detections: sv.Detections, visits: VisitTracker, frame: np.ndarray) -> None:
        for visit_id, o in list(self._open.items()):
            if visits.visit_for(o.visit.track_id) is not o.visit:
                self._finish(visit_id)
        if detections.tracker_id is None or len(detections) == 0:
            return
        boxes = detections.xyxy
        seen: list[tuple[int, _Open]] = []
        for i, track in enumerate(detections.tracker_id):
            visit = visits.visit_for(int(track))
            if visit is None:
                continue
            o = self._open.get(visit.id)
            if o is None:
                if len(self._open) >= MAX_OPEN:
                    continue
                o = self._open[visit.id] = _Open(visit)
            seen.append((i, o))
        overlap = _overlaps(boxes) if len(boxes) > 1 else np.zeros((1, 1))
        self._note_together(seen, overlap)
        h, w = frame.shape[:2]
        for i, o in seen:
            if ts < min(o.next_picture, o.next_posture):
                continue
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            x, y, whole = foot_point(boxes[i], (w, h))
            shape = (y2 - y1) / max(x2 - x1, 1.0)
            confidence = 1.0 if detections.confidence is None else float(detections.confidence[i])
            if (not whole or y1 <= EDGE_MARGIN * h or y2 - y1 < MIN_BOX_HEIGHT or confidence < MIN_CONFIDENCE
                    or not BOX_SHAPE[0] <= shape <= BOX_SHAPE[1] or overlap[i].max() > MAX_COVERED):
                continue
            if ts >= o.next_posture and len(o.postures) < MAX_POSTURES:
                o.next_posture = ts + FIRST_INTERVAL
                o.postures.append((x, y, y1 / (h - 1)))
            if ts >= o.next_picture:
                o.pictures.append((ts, frame[int(y1):int(y2), int(x1):int(x2)].copy()))
                if len(o.pictures) > MAX_PICTURES:  # keep every other one and slow down
                    o.pictures = o.pictures[::2]
                    o.interval *= 2
                o.next_picture = ts + o.interval

    def _note_together(self, seen: list[tuple[int, _Open]], overlap: np.ndarray) -> None:
        for n, (i, a) in enumerate(seen):
            for j, b in seen[n + 1:]:
                if b.visit.id in a.together:
                    continue
                pair = (a.visit.id, b.visit.id) if a.visit.id < b.visit.id else (b.visit.id, a.visit.id)
                checks, apart = self._pairs.get(pair, (0, 0))
                checks, apart = self._pairs[pair] = checks + 1, apart + (overlap[i, j] <= MAX_OVERLAP)
                if apart >= TOGETHER_CHECKS:
                    a.together.add(b.visit.id)
                    b.together.add(a.visit.id)
                elif checks >= TOGETHER_CHECKS:
                    a.close.add(b.visit.id)
                    b.close.add(a.visit.id)

    def _finish(self, visit_id: str) -> None:
        o = self._open.pop(visit_id)
        self._pairs = {pair: n for pair, n in self._pairs.items() if visit_id not in pair}
        if not o.visit.confirmed:
            return
        job = _Finished(visit_id, self.wall(o.visit.first_ts).timestamp(), self.wall(o.visit.last_ts).timestamp(),
                        [p for _, p in o.pictures], o.postures, o.together, o.close)
        try:
            self._worker.queue.put_nowait(job)
        except queue.Full:
            self._dropped += 1
            log.warning("people: too busy, visit %s is not compared (%d so far)", visit_id, self._dropped)


def _overlaps(boxes: np.ndarray) -> np.ndarray:
    """N x N: the shared area of two boxes as a fraction of the smaller one; 0 with itself."""
    a, b = boxes[:, None], boxes[None]
    sides = np.maximum(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    out = sides.prod(axis=2) / np.maximum(np.minimum(area[:, None], area[None]), 1e-9)
    np.fill_diagonal(out, 0)
    return out
