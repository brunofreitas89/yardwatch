"""Records where people walk while yardwatch runs, and draws their recent trails.

The main loop only appends positions to a list. A writer thread saves them
every couple of seconds (a crash loses at most that much) and does the slow
jobs: recognising the camera view, background pictures, deleting old tracks.
Nothing in here may stop detection or the alarm, so errors are logged and the
loop carries on.

Camera views: a second into each run, the picture is compared with the views
already known for this source (see views.py), and the matching one is used again
with its calibration. The check is repeated every few minutes. That teaches the
view what it looks like as the light changes, so it is recognised at night too;
it settles a view that was unsure at the start; and it notices a camera that
moves during a run.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
import time
import uuid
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
from .views import EXACT, MOVED_AWAY, NEW, SAME, UNSURE, Look, confirm_view, judge, look_at, resolve_view, view_shift

__all__ = ["MovementRecorder", "resolve_view", "view_shift"]

log = logging.getLogger(__name__)

FLUSH_SECONDS = 2.0
PRUNE_SECONDS = 3600.0
MAX_PENDING_POINTS = 50_000  # kept in memory if the disk can't be written; over 2 h of one person
VIEW_SETTLE_SECONDS = 1.0  # webcams start dark; wait before looking at the view
VIEW_FRAMES = 8  # averaged for each look at the view
VIEW_CHECK_SECONDS = 300.0
VIEW_RECHECK_SECONDS = 30.0  # before believing that the camera moved during a run
NEW_LIGHT = 1.4  # remember a view again when it is this many times brighter or darker
EMPTY_CHECKS = 10  # checks in a row without anybody before a picture counts as empty

TRAIL_STEP = 0.01  # a trail grows once the person moved this far, so standing still doesn't scribble


# -- writing -----------------------------------------------------------------


class _Writer:
    """Saves positions from a background thread. Positions wait in memory until
    the view is known, since every track has to belong to one."""

    def __init__(self, cfg: MovementConfig, source: str, test: bool) -> None:
        self.cfg = cfg
        self.source = source
        self.test = test
        self.run_id = uuid.uuid4().hex
        self.view: View | None = None
        self.wants_frames = True  # the recorder collects a few and calls give_frames()
        self._lock = threading.Lock()
        self._pending: dict[str, VisitPoints] = {}
        self._pending_points = 0
        self._refused: set[str] = set()
        self._frames: tuple[list[np.ndarray], float, bool] | None = None
        self._background: np.ndarray | None = None
        self._last_look: Look | None = None  # the newest one known to be this view
        self._last_look_at = 0.0  # wall clock
        self._seen_moved = False
        self._next_check = math.inf
        self._store: TrackStore | None = None
        self._last_prune = -math.inf
        self._last_error = -math.inf
        self._last_full = -math.inf
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="movement-writer", daemon=True)
        self._thread.start()

    # Called from the main loop

    def add(self, visit_id: str, track_id: int, started_at: float, points: list) -> None:
        with self._lock:
            if self._pending_points + len(points) > MAX_PENDING_POINTS:
                if time.monotonic() - self._last_full >= 60:
                    self._last_full = time.monotonic()
                    log.error("movement data can't be saved and memory is full; new positions are dropped")
                return
            entry = self._pending.get(visit_id)
            if entry is None:
                entry = self._pending[visit_id] = VisitPoints(visit_id, track_id, started_at, [])
            entry.points.extend(points)
            self._pending_points += len(points)

    def give_frames(self, frames: list[np.ndarray], taken_at: float, empty: bool) -> None:
        self.wants_frames = False
        self._frames = (frames, taken_at, empty)

    def set_background(self, frame: np.ndarray) -> None:
        self._background = frame

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            log.error("movement database is still busy; the last few seconds may not be saved")

    # The writer thread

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
        given = self._frames
        if given is not None:
            if self.view is None:
                self._find_view(self._store, *given)
            else:
                self._save(self._store)  # these belong to the view as it was
                self._check_view(self._store, *given)
            if self._frames is given:
                self._frames = None
        if self.view is not None:
            if self._background is not None:
                self._store.refresh_background(self.view.id, self._background)
                self._background = None
            self._save(self._store)
        if time.monotonic() >= self._next_check:
            self._next_check = time.monotonic() + VIEW_CHECK_SECONDS
            self.wants_frames = True
        if time.monotonic() - self._last_prune > PRUNE_SECONDS:
            if self.view is not None:
                self._store.use_view(self.view.id)  # still in use, for other programs that prune
            deleted = self._store.prune(self.cfg.retention_days, keep_views=[self.view.id] if self.view else [])
            self._last_prune = time.monotonic()
            if deleted:
                log.info("deleted %d movement tracks older than %g days", deleted, self.cfg.retention_days)

    def _save(self, store: TrackStore) -> None:
        with self._lock:
            batch, self._pending = list(self._pending.values()), {}
        if not batch:
            return
        size = sum(len(v.points) for v in batch)
        try:
            refused = store.add(self.view.id, [v for v in batch if v.visit_id not in self._refused],
                                self.test, self.run_id)
        except Exception as e:
            with self._lock:  # put it back in front of what came in meanwhile
                for v in batch:
                    newer = self._pending.get(v.visit_id)
                    if newer is not None:
                        v.points.extend(newer.points)
                    self._pending[v.visit_id] = v
            if isinstance(e, sqlite3.IntegrityError) and self.view.id not in {v.id for v in store.views()}:
                # Another program deleted or merged the view: look again which one this is.
                self.view, self.wants_frames = None, True
            raise
        with self._lock:
            self._pending_points -= size
        for visit_id in refused:
            self._refused.add(visit_id)
            log.error("visit %s was already recorded by another yardwatch run started in the same second; "
                      "its positions are not saved and its distance is unknown", visit_id)

    def _find_view(self, store: TrackStore, frames: list[np.ndarray], taken_at: float, empty: bool) -> None:
        view, verdict = resolve_view(store, self.source, frames, empty=empty)
        if verdict == MOVED_AWAY:
            log.warning("the camera has moved: movement starts a new view (%d). "
                        "Run yardwatch-calibrate to measure distances in it.", view.id)
        elif not view.confirmed:
            log.warning("can't tell if the camera moved (different light?): distances are marked as "
                        "unconfirmed until that is clear. If it did not move, run: yardwatch-calibrate "
                        "--not-moved. If it did, run: yardwatch-calibrate --new-view")
        else:
            log.info("movement view=%d (%s, %s)", view.id, verdict,
                     "calibrated" if view.plane else "not calibrated, distances unknown")
        self.view = view
        self._seen_moved = False
        self._next_check = time.monotonic() + VIEW_CHECK_SECONDS
        self._remember(store, look_at(frames), taken_at, exact=verdict in (NEW, UNSURE, MOVED_AWAY))

    def _remember(self, store: TrackStore, look: Look, taken_at: float, exact: bool) -> None:
        self._last_look_at = taken_at
        if not exact and self._last_look is not None:
            return  # near enough to be the same view, but errors must not add up
        self._last_look = look
        if not exact:
            return
        lights = [old.light for old in store.looks(self.view.id)]
        if all(max(look.light, old, 1) / max(min(look.light, old), 1) >= NEW_LIGHT for old in lights):
            store.add_look(self.view.id, look)

    def _check_view(self, store: TrackStore, frames: list[np.ndarray], taken_at: float, empty: bool) -> None:
        """The periodic check during a run."""
        self.view = store.view(self.view.id)  # it may have been calibrated or confirmed meanwhile
        look = look_at(frames)
        verdict, shift = judge(store.looks(self.view.id), look)
        if verdict == UNSURE:
            # The last look is from minutes ago, so this works across dusk and dawn.
            verdict, shift = judge([self._last_look], look)
        if verdict == MOVED_AWAY:
            if not self._seen_moved:  # something large may be in the way: look again
                self._seen_moved = True
                self._next_check = time.monotonic() + VIEW_RECHECK_SECONDS
                return
            log.warning("the camera moved during this run")
            store.doubt_visits(self.view.id, self._last_look_at)
            self._find_view(store, frames, taken_at, empty)
            return
        self._seen_moved = False
        if verdict != SAME:
            return
        self._remember(store, look, taken_at, exact=shift <= EXACT)
        if self.view.confirmed:
            return
        for known in store.views(self.source):
            if known.confirmed and judge(store.looks(known.id), look)[0] == SAME:
                self.view = confirm_view(store, self.view, known.id)
                log.info("the camera has not moved: distances are confirmed (view %d)", known.id)
                return
        if judge(store.looks(self.view.assumed_view), look)[0] == MOVED_AWAY:
            self.view = store.separate_view(self.view.id)
            log.warning("the camera did move before this run: view %d is a new, uncalibrated one. "
                        "Run yardwatch-calibrate to measure distances in it.", self.view.id)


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
        self._frames: list[np.ndarray] = []  # for the writer's next look at the view
        self._last_frame: tuple[float, np.ndarray] | None = None
        self._empty_checks = 0
        self._background_sent = False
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
            if self._last_frame is not None and self._writer.view is None and self._writer.wants_frames:
                ts, frame = self._last_frame  # a run too short for the usual look
                self._writer.give_frames(self._frames or [frame], self.wall(ts).timestamp(), False)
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
            waiting = self._unconfirmed.get(visit.id)
            # The check that confirms a visit is saved even if it comes too soon: it
            # may be the last one, and the positions from before wait for it.
            due = ts - self._last_sample.get(visit.id, float("-inf")) >= self.cfg.sample_seconds - 1e-3
            if not due and not (visit.confirmed and waiting):
                continue
            self._last_sample[visit.id] = ts
            x, y, visible = foot_point(detections.xyxy[i], (w, h))
            points = [*(waiting or []), (self.wall(ts).timestamp(), x, y, visible)]
            if visit.confirmed:
                self._writer.add(visit.id, visit.track_id, self.wall(visit.first_ts).timestamp(), points)
                self._unconfirmed.pop(visit.id, None)
            else:
                self._unconfirmed[visit.id] = points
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
        self._last_frame = (ts, frame)
        self._empty_checks = self._empty_checks + 1 if empty else 0
        if self._first_ts is None:
            self._first_ts = ts
        if ts - self._first_ts < VIEW_SETTLE_SECONDS:
            return
        if self._writer.wants_frames:
            self._frames.append(frame)
            if len(self._frames) >= VIEW_FRAMES:
                self._writer.give_frames(self._frames, self.wall(ts).timestamp(), self._empty_checks >= EMPTY_CHECKS)
                self._frames = []
        if not self._background_sent and self._empty_checks >= EMPTY_CHECKS:
            # Once per run, so the picture stays current and nobody stays in it.
            self._background_sent = True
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
