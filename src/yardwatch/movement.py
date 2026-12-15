"""Records where people walk while yardwatch runs, and draws their recent trails.

The main loop only appends positions to a list. A writer thread saves them
every couple of seconds (a crash loses at most that much) and does the slow
jobs: recognising the camera view, background pictures, deleting old tracks.
Nothing in here may stop detection or the alarm, so errors are logged and the
loop carries on.

Camera views: a second into each run, the picture is compared with the views
already known for this source. The same view is used again, including its
calibration. If the camera has clearly moved, a new, uncalibrated view starts,
so old tracks and measurements never get mixed with the new position.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .config import MovementConfig
from .events import WallClock
from .floor import GAP_SECONDS, foot_point
from .tracks import TrackStore, View, VisitPoints
from .visits import VisitTracker

log = logging.getLogger(__name__)

FLUSH_SECONDS = 2.0
PRUNE_SECONDS = 3600.0
MAX_PENDING_POINTS = 50_000  # kept in memory if the disk can't be written; over 2 h of one person
VIEW_SETTLE_SECONDS = 1.0  # webcams start dark; wait before looking at the view

MOVED = 0.015  # a shift by this fraction of the frame width means the camera moved
MIN_MATCHES = 25  # matching details needed to judge that
KNOWN_VIEWS_TRIED = 5

TRAIL_STEP = 0.01  # a trail grows once the person moved this far, so standing still doesn't scribble


# -- camera views ------------------------------------------------------------


def view_shift(reference: np.ndarray, frame: np.ndarray) -> float | None:
    """How far the camera moved between two pictures, as a fraction of the frame
    width. None if they have too little in common to tell (night against day, or
    a completely different direction)."""
    width = 640
    grays = []
    for img in (reference, frame):
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grays.append(cv2.resize(gray, (width, round(width * h / w))))
    orb = cv2.ORB_create(nfeatures=1500)
    (ka, da), (kb, db) = (orb.detectAndCompute(g, None) for g in grays)
    if da is None or db is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < MIN_MATCHES:
        return None
    a = np.float32([ka[m.queryIdx].pt for m in matches])
    b = np.float32([kb[m.trainIdx].pt for m in matches])
    moved, inliers = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3.0)
    if moved is None or int(inliers.sum()) < max(MIN_MATCHES, 0.2 * len(matches)):
        return None
    if np.ptp(a[inliers.ravel() == 1, 0]) < 0.3 * width:
        return None  # only one object matched, and that may have moved by itself
    h = grays[0].shape[0]
    spots = np.array([[0, 0], [width, 0], [width, h], [0, h]], float)
    return float(np.linalg.norm(spots @ moved[:, :2].T + moved[:, 2] - spots, axis=1).max() / width)


def resolve_view(store: TrackStore, source: str, frame: np.ndarray, force_new: bool = False) -> tuple[View, str]:
    """The stored view this picture shows, or a new one. The second value says
    what happened: "new", "same", "unsure" (assumed unchanged) or "moved"."""
    h, w = frame.shape[:2]
    known = [v for v in store.views(source) if abs(v.frame_wh[0] / v.frame_wh[1] - w / h) < 0.02]
    if force_new or not known:
        return store.add_view(source, frame), "new"
    shifts = []
    for view in known[:KNOWN_VIEWS_TRIED]:
        picture = cv2.imread(str(view.background)) if view.background else None
        try:
            shifts.append(view_shift(picture, frame) if picture is not None else None)
        except cv2.error:
            log.exception("could not compare the camera view")
            shifts.append(None)
        if shifts[-1] is not None and shifts[-1] <= MOVED:
            store.use_view(view.id)
            return view, "same"  # maybe an earlier view: the camera was put back
    if shifts[0] is None:
        store.use_view(known[0].id)
        return known[0], "unsure"
    return store.add_view(source, frame), "moved"


# -- writing -----------------------------------------------------------------


class _Writer:
    """Saves positions from a background thread. Positions wait in memory until
    the view is known, since every track has to belong to one."""

    def __init__(self, cfg: MovementConfig, source: str, test: bool) -> None:
        self.cfg = cfg
        self.source = source
        self.test = test
        self.view: View | None = None
        self.is_new_view = False
        self._lock = threading.Lock()
        self._pending: dict[str, VisitPoints] = {}
        self._view_frame: np.ndarray | None = None
        self._background: np.ndarray | None = None
        self._store: TrackStore | None = None
        self._last_prune = float("-inf")
        self._last_error = float("-inf")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="movement-writer", daemon=True)
        self._thread.start()

    def add(self, visit_id: str, track_id: int, started_at: float, points: list) -> None:
        with self._lock:
            entry = self._pending.get(visit_id)
            if entry is None:
                entry = self._pending[visit_id] = VisitPoints(visit_id, track_id, started_at, [])
            entry.points.extend(points)

    def set_view_frame(self, frame: np.ndarray) -> None:
        self._view_frame = frame

    def set_background(self, frame: np.ndarray) -> None:
        self._background = frame

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            log.error("movement database is still busy; the last few seconds may not be saved")

    def _run(self) -> None:
        stopping = False
        while not stopping:
            stopping = self._stop.wait(FLUSH_SECONDS)
            try:
                self._work()
            except Exception:
                # Kept in memory and tried again (disk full, database locked, ...).
                now = time.monotonic()
                if now - self._last_error >= 60:
                    self._last_error = now
                    log.exception("could not save movement data; trying again")
        if self._store is not None:
            self._store.close()

    def _work(self) -> None:
        if self._store is None:
            self._store = TrackStore(self.cfg.folder, create=True)
        if self.view is None and self._view_frame is not None:
            self._find_view(self._store, self._view_frame)
            self._view_frame = None
        if self.view is not None and self._background is not None:
            self._store.set_background(self.view.id, self._background)
            self._background = None
        if self.view is not None:
            self._save(self._store, self.view.id)
        if time.monotonic() - self._last_prune > PRUNE_SECONDS:
            deleted = self._store.prune(self.cfg.retention_days)
            self._last_prune = time.monotonic()
            if deleted:
                log.info("deleted %d movement tracks older than %g days", deleted, self.cfg.retention_days)

    def _save(self, store: TrackStore, view_id: int) -> None:
        with self._lock:
            batch, self._pending = list(self._pending.values()), {}
        if not batch:
            return
        try:
            store.add(view_id, batch, self.test)
        except Exception:
            with self._lock:  # put it back in front of what came in meanwhile
                for v in batch:
                    newer = self._pending.get(v.visit_id)
                    if newer is not None:
                        v.points.extend(newer.points)
                    self._pending[v.visit_id] = v
                if sum(len(v.points) for v in self._pending.values()) > MAX_PENDING_POINTS:
                    log.error("movement data can't be saved and memory is full; dropping what is waiting")
                    self._pending.clear()
            raise

    def _find_view(self, store: TrackStore, frame: np.ndarray) -> None:
        view, verdict = resolve_view(store, self.source, frame)
        self.is_new_view = verdict in ("new", "moved")
        calibrated = "calibrated" if view.plane else "not calibrated, distances unknown"
        if verdict == "moved":
            log.warning("the camera has moved: movement starts a new view (%d). "
                        "Run yardwatch-calibrate to measure distances in it.", view.id)
        elif verdict == "unsure" and view.plane:
            log.warning("can't tell if the camera moved (light too different?); using view %d and its "
                        "calibration. If it did move, run: yardwatch-calibrate --new-view", view.id)
        else:
            log.info("movement view=%d (%s, %s)", view.id, verdict, calibrated)
        self.view = view


# -- the main loop's side ----------------------------------------------------


class MovementRecorder:
    """Collects positions from each check. With `enabled: false` it does nothing."""

    def __init__(self, cfg: MovementConfig, source: str, wall: Callable[[float], datetime] | WallClock,
                 test: bool = False, visit_end_seconds: float = 5.0) -> None:
        self.cfg = cfg
        self.wall = wall
        self.visit_end_seconds = visit_end_seconds
        self._writer = _Writer(cfg, source, test) if cfg.enabled else None
        self._unconfirmed: dict[str, list[tuple[float, float, float, bool]]] = {}
        self._last_sample: dict[str, float] = {}
        # Per visit: (ts, x, y), with x = None where the trail is broken.
        self._trails: dict[str, deque] = {}
        self._colors: dict[str, tuple[int, int, int]] = {}
        self._first_ts: float | None = None
        self._frame: np.ndarray | None = None
        self._view_sent = False
        self._clean_sent = False
        self._last_error = float("-inf")

    def update(self, ts: float, detections: sv.Detections, visits: VisitTracker, frame: np.ndarray) -> None:
        """Call after `visits.update()` for the same check."""
        if self._writer is None:
            return
        try:
            self._update(ts, detections, visits, frame)
        except Exception:
            self._log_error("recording movement failed")

    def draw(self, scene: np.ndarray) -> None:
        """Draw recent trails onto a preview image, in place."""
        if self._writer is None:
            return
        try:
            self._draw(scene)
        except Exception:
            self._log_error("drawing trails failed")

    def close(self) -> None:
        if self._writer is None:
            return
        try:
            if not self._view_sent and self._frame is not None:
                self._writer.set_view_frame(self._frame)
            self._writer.close()
        except Exception:
            self._log_error("closing movement failed")

    def _log_error(self, message: str) -> None:
        if time.monotonic() - self._last_error >= 60:  # this runs 10 times a second
            self._last_error = time.monotonic()
            log.exception(message)

    def _update(self, ts: float, detections: sv.Detections, visits: VisitTracker, frame: np.ndarray) -> None:
        self._look_at_view(ts, frame, empty=len(detections) == 0)
        h, w = frame.shape[:2]
        for i, track in enumerate(detections.tracker_id if detections.tracker_id is not None else ()):
            visit = visits.visit_for(int(track))
            if visit is None:
                continue
            if ts - self._last_sample.get(visit.id, float("-inf")) < self.cfg.sample_seconds - 1e-3:
                continue
            self._last_sample[visit.id] = ts
            x, y, visible = foot_point(detections.xyxy[i], (w, h))
            points = self._unconfirmed.setdefault(visit.id, [])
            points.append((self.wall(ts).timestamp(), x, y, visible))
            if visit.confirmed:
                self._writer.add(visit.id, visit.track_id, self.wall(visit.first_ts).timestamp(), points)
                del self._unconfirmed[visit.id]
            if self.cfg.trail_seconds:
                self._grow_trail(visit.id, visit.track_id, ts, x, y, visible)
        for visit_id, last in list(self._last_sample.items()):
            if ts - last > self.visit_end_seconds + 1:  # over, or never confirmed
                del self._last_sample[visit_id]
                self._unconfirmed.pop(visit_id, None)
        for visit_id, trail in list(self._trails.items()):
            while trail and ts - trail[0][0] > self.cfg.trail_seconds:
                trail.popleft()
            if not trail:
                del self._trails[visit_id], self._colors[visit_id]

    def _look_at_view(self, ts: float, frame: np.ndarray, empty: bool) -> None:
        self._frame = frame
        if self._first_ts is None:
            self._first_ts = ts
        if not self._view_sent:
            if ts - self._first_ts >= VIEW_SETTLE_SECONDS:
                self._writer.set_view_frame(frame)
                self._view_sent, self._clean_sent = True, empty
        elif not self._clean_sent and empty and self._writer.view is not None:
            # A new view's picture had someone in it; use the first empty one instead.
            self._clean_sent = True
            if self._writer.is_new_view:
                self._writer.set_background(frame)

    def _grow_trail(self, visit_id: str, track_id: int, ts: float, x: float, y: float, visible: bool) -> None:
        trail = self._trails.get(visit_id)
        if trail is None:
            trail = self._trails[visit_id] = deque()
            self._colors[visit_id] = sv.ColorPalette.DEFAULT.by_idx(track_id).as_bgr()
        if not visible:
            if trail and trail[-1][1] is not None:
                trail.append((ts, None, None))
            return
        if trail and trail[-1][1] is not None:
            if ts - trail[-1][0] > GAP_SECONDS and abs(x - trail[-1][1]) + abs(y - trail[-1][2]) > 0.1:
                trail.append((ts, None, None))  # out of sight for a while: don't draw a shortcut
            elif max(abs(x - trail[-1][1]), abs(y - trail[-1][2])) < TRAIL_STEP:
                return
        trail.append((ts, x, y))

    def _draw(self, scene: np.ndarray) -> None:
        # sv.TraceAnnotator doesn't fit here: it adds points on every drawn frame
        # rather than every check, joins gaps with a straight line, and drops the
        # trail as soon as the person is out of sight.
        h, w = scene.shape[:2]
        for visit_id, trail in self._trails.items():
            line: list[tuple[int, int]] = []
            for _, x, y in [*trail, (0.0, None, None)]:
                if x is not None:
                    line.append((round(x * (w - 1)), round(y * (h - 1))))
                elif line:
                    cv2.polylines(scene, [np.array(line, np.int32)], False, self._colors[visit_id], 2, cv2.LINE_AA)
                    line = []
