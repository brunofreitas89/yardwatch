"""Records where people walk while yardwatch runs, and draws their recent trails.

The main loop only appends positions to a list. A writer thread saves them
every couple of seconds (a crash loses at most that much) and does the slow
jobs: recognising the camera view, background pictures, deleting old tracks.
Nothing in here may stop detection or the alarm, so errors are logged and the
loop carries on.

Camera views: a second into each run, every minute, and when it stops, the
picture is compared with the views already known for this source (see views.py).
One rule decides which visits can be trusted: the view must have been recognised
before the visit and after it, and by every check in between. Those stretches are
stored as sightings (TrackStore.saw_view); a visit outside them is unconfirmed,
so there is nothing to take back when a check fails or never happens. The last
check of one run and the first of the next bridge the time in between.

A run that starts in a light the view isn't known in (at night, say) can't be
placed yet. Its checks are still compared with each other, and if a later one is
recognised, all since the first belong to that view too. The view then also
learns what it looks like in that light.
"""

from __future__ import annotations

import logging
import math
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
from .views import EXACT, MOVED_AWAY, NEW, SAME, UNSURE, Look, find_view, judge, look_at, new_view
from .visits import VisitTracker

log = logging.getLogger(__name__)

FLUSH_SECONDS = 2.0
PRUNE_SECONDS = 3600.0
MAX_PENDING_POINTS = 50_000  # kept in memory if the disk can't be written; over 2 h of one person
VIEW_SETTLE_SECONDS = 1.0  # webcams start dark; wait before looking at the view
VIEW_FRAMES = 8  # averaged for each look at the view
LAST_FRAMES = 4  # and for the one when the run ends
VIEW_CHECK_SECONDS = 60.0
VIEW_RECHECK_SECONDS = 20.0  # after one that didn't recognise the view, or failed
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
        self._frames: tuple[list[np.ndarray], float, float, bool] | None = None
        self._background: np.ndarray | None = None
        # The latest checks that all saw the same position, whichever that is.
        self._same_since: float | None = None  # wall clock
        self._last_look: Look | None = None
        self._new_looks: list[Look] = []  # to teach the view, once it is known
        self._sure = False  # that position is self.view
        self._exact = False  # and the last look fits it well enough to teach it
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

    def give_frames(self, frames: list[np.ndarray], started_at: float, taken_at: float, empty: bool) -> None:
        """`started_at`: the first frame of the run, `taken_at`: the last of these."""
        self.wants_frames = False
        self._frames = (frames, started_at, taken_at, empty)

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
        # Positions come first, and don't wait for anything that can go wrong below.
        if self.view is not None:
            self._save(self._store)
        given = self._frames
        if given is not None:
            self._look(self._store, *given)
            if self._frames is given:
                self._frames = None
            self._save(self._store)
        if self._background is not None and self.view is not None:
            background, self._background = self._background, None
            try:
                self._store.refresh_background(self.view.id, background)
            except Exception:
                log.exception("could not save the background picture; the old one stays")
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
            if isinstance(e, KeyError):
                # Another program deleted the view: look again which one this is.
                self.view, self._last_look, self._sure, self.wants_frames = None, None, False, True
            raise
        with self._lock:
            self._pending_points -= size
        for visit_id in refused:
            self._refused.add(visit_id)
            log.error("visit %s was already recorded by another yardwatch run started in the same second; "
                      "its positions are not saved and its distance is unknown", visit_id)

    def _look(self, store: TrackStore, frames: list[np.ndarray], started_at: float, taken_at: float,
              empty: bool) -> None:
        """One check of the view. If it fails, positions go to the last known view, unconfirmed."""
        self._next_check = time.monotonic() + VIEW_CHECK_SECONDS
        try:
            self._check_view(store, frames, look_at(frames), started_at, taken_at, empty)
        except Exception:
            self._next_check = time.monotonic() + VIEW_RECHECK_SECONDS
            self._last_look, self._sure = None, False
            if self.view is None:
                known = store.views(self.source)
                nothing = Look(0.0, np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8))
                self.view = known[0] if known else store.add_view(self.source, frames[-1], look=nothing)
            store.lost_view(self.view.id)
            log.exception("could not check the camera view; distances stay unconfirmed until that works")

    def _check_view(self, store: TrackStore, frames: list[np.ndarray], look: Look, started_at: float,
                    taken_at: float, empty: bool) -> None:
        first, was_sure = self.view is None, self._sure
        h, w = frames[-1].shape[:2]
        view, verdict = find_view(store, self.source, look, (w, h))
        # The last look is a minute old, so this works across dusk and dawn.
        linked, shift = judge([self._last_look], look) if self._last_look is not None else (UNSURE, None)
        linked = linked == SAME
        if verdict == UNSURE and linked and was_sure:
            view, verdict = store.view(self.view.id), SAME
        # During a run, something large in the way could look like a move: it takes two checks.
        if verdict == NEW or (verdict == MOVED_AWAY and (first or (linked and not was_sure))):
            view = new_view(store, self.source, frames[-1], look, empty)
            if verdict == MOVED_AWAY:
                log.warning("the camera has moved: movement starts a new view (%d). Run yardwatch-calibrate to "
                            "measure distances in it. If it did not move, run: yardwatch-calibrate --not-moved",
                            view.id)
        self._sure = view is not None and verdict != UNSURE
        view = view or self.view
        same_view = not first and view.id == self.view.id

        if first and self._same_since is None and taken_at - started_at < 10:
            self._same_since = started_at  # this check speaks for the moments before it
        elif not (linked if not was_sure else self._sure and same_view):
            self._same_since = taken_at
        if not linked:
            self._last_look, self._new_looks, self._exact = look, [look], False
        elif shift <= EXACT:  # no more than that, or errors would add up
            self._last_look = look
            if _new_light(look, self._new_looks):
                self._new_looks.append(look)

        if self._sure:
            if not same_view:
                store.use_view(view.id)
            store.saw_view(view.id, self._same_since, taken_at, self.run_id)
            self._teach(store, view, look)
            if not (was_sure and same_view):
                log.info("movement view=%d recognised (%s)", view.id,
                         "calibrated" if view.plane else "not calibrated, distances unknown")
        else:
            self._exact = False
            store.lost_view(view.id, moved=verdict == MOVED_AWAY)
            if was_sure or first:
                self._next_check = time.monotonic() + VIEW_RECHECK_SECONDS
                log.warning("can't recognise the camera view (different light, or it moved?): distances stay "
                            "unconfirmed until that is clear. If it did not move, run: yardwatch-calibrate "
                            "--not-moved. If it did, run: yardwatch-calibrate --new-view")
        self.view = view

    def _teach(self, store: TrackStore, view: View, look: Look) -> None:
        """Let the view learn what it looks like in this light."""
        known = store.looks(view.id)
        verdict, shift = judge(known, look)
        if verdict == SAME and shift <= EXACT:
            self._last_look, self._exact = look, True
        elif not (verdict == UNSURE and self._exact and self._last_look is look):
            return
        for new in self._new_looks:
            if _new_light(new, known):
                store.add_look(view.id, new)
                known.append(new)
        self._new_looks = [look]


def _new_light(look: Look, known: list[Look]) -> bool:
    return all(max(look.light, old.light, 1) / max(min(look.light, old.light), 1) >= NEW_LIGHT for old in known)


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
        self._last_frames: deque[np.ndarray] = deque(maxlen=LAST_FRAMES)
        self._last_ts = 0.0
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
            if self._last_frames:  # the visits since the last check need one after them
                self._give_frames(self._last_ts, list(self._last_frames))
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
        self._last_ts = ts
        self._last_frames.append(frame)
        self._empty_checks = self._empty_checks + 1 if empty else 0
        if self._first_ts is None:
            self._first_ts = ts
        if ts - self._first_ts < VIEW_SETTLE_SECONDS:
            return
        if self._writer.wants_frames:
            self._frames.append(frame)
            if len(self._frames) >= VIEW_FRAMES:
                self._give_frames(ts, self._frames)
                self._frames = []
        if not self._background_sent and self._empty_checks >= EMPTY_CHECKS:
            # Once per run, so the picture stays current and nobody stays in it.
            self._background_sent = True
            self._writer.set_background(frame)

    def _give_frames(self, ts: float, frames: list[np.ndarray]) -> None:
        self._writer.give_frames(frames, self.wall(self._first_ts).timestamp(), self.wall(ts).timestamp(),
                                 self._empty_checks >= EMPTY_CHECKS)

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
