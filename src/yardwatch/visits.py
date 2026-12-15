"""Visits: one per tracked person, from first sighting until out of sight.

The tracker (ByteTrack via ultralytics) gives each person a track ID while they
stay in view. This module turns those IDs into visits with a path through the
named areas, time spent in each area, a best thumbnail, and events in the
activity log.

A track must be seen in `min_visit_checks` checks before it becomes a visit,
which filters one-off false detections. Area changes are debounced by
`area_debounce_checks` so feet flickering on an area edge don't spam the log.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .events import EventLog, WallClock, iso

log = logging.getLogger(__name__)


@dataclass
class Visit:
    id: str
    track_id: int
    first_ts: float
    last_ts: float
    checks: int = 1
    confirmed: bool = False
    area: str | None = None  # committed current area
    path: list[str] = field(default_factory=list)
    area_seconds: dict[str, float] = field(default_factory=dict)
    alarm_area_seconds: float = 0.0
    in_alarm_disarmed: bool = False  # was in an alarm area while disarmed
    alarmed: bool = False  # this visit set off (or was present for) an alarm
    max_confidence: float = 0.0
    incidents: list[str] = field(default_factory=list)
    _in_alarm: bool = False  # state at the previous check
    _candidate: str | None = None
    _candidate_count: int = 0
    _best_score: float = -1.0
    _best_crop: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return self.last_ts - self.first_ts


class VisitTracker:
    def __init__(
        self,
        events: EventLog,
        wall: WallClock,
        thumbs_dir: Callable[[datetime], Path],
        visit_end_seconds: float = 5.0,
        min_visit_checks: int = 3,
        area_debounce_checks: int = 2,
        current_incident: Callable[[], str | None] = lambda: None,
    ) -> None:
        self.events = events
        self.wall = wall
        self.thumbs_dir = thumbs_dir
        self.visit_end_seconds = visit_end_seconds
        self.min_visit_checks = min_visit_checks
        self.area_debounce_checks = area_debounce_checks
        self.current_incident = current_incident
        self._by_track: dict[int, Visit] = {}
        self.visit_count = 0
        self.armed = True  # kept up to date by the main loop

    # -- queries -------------------------------------------------------------

    def active(self) -> list[Visit]:
        return [v for v in self._by_track.values() if v.confirmed]

    @property
    def anyone_present(self) -> bool:
        return any(v.confirmed for v in self._by_track.values())

    def seen_at(self, ts: float) -> list[Visit]:
        """Confirmed visits whose person was detected at check time `ts`."""
        return [v for v in self._by_track.values() if v.confirmed and v.last_ts >= ts]

    def visit_ids(self, detections: sv.Detections, mask: np.ndarray | None = None) -> list[str]:
        """Visit IDs of the detections selected by `mask` (all if None)."""
        if detections.tracker_id is None or len(detections) == 0:
            return []
        ids = detections.tracker_id if mask is None else detections.tracker_id[mask]
        return [self._by_track[int(t)].id for t in ids if int(t) in self._by_track]

    def visit_for(self, track_id: int) -> Visit | None:
        """The open visit of a track, confirmed or not."""
        return self._by_track.get(int(track_id))

    def label_for(self, track_id: int) -> str:
        v = self._by_track.get(int(track_id))
        return f"#{v.track_id}" if v else f"#{int(track_id)}"

    def mark_alarmed(self, visit_ids: list[str]) -> None:
        wanted = set(visit_ids)
        for v in self._by_track.values():
            if v.id in wanted:
                v.alarmed = True

    # -- updates -------------------------------------------------------------

    def update(
        self,
        ts: float,
        detections: sv.Detections,
        area_labels: list[str | None],
        in_alarm: np.ndarray,
        frame: np.ndarray | None = None,
    ) -> None:
        if detections.tracker_id is not None:
            for i, track in enumerate(detections.tracker_id):
                conf = float(detections.confidence[i]) if detections.confidence is not None else 1.0
                self._observe(
                    ts, int(track), area_labels[i], bool(in_alarm[i]),
                    detections.xyxy[i], conf, frame,
                )
        self.expire(ts)

    def expire(self, ts: float) -> None:
        for track, v in list(self._by_track.items()):
            if ts - v.last_ts >= self.visit_end_seconds:
                self._end(v)
                del self._by_track[track]

    def close_all(self) -> None:
        for v in self._by_track.values():
            self._end(v)
        self._by_track.clear()

    # -- internals -----------------------------------------------------------

    def _observe(self, ts, track, area, in_alarm, xyxy, conf, frame) -> None:
        v = self._by_track.get(track)
        if v is None:
            start = self.wall(ts)
            v = Visit(id=f"v{start:%Y%m%d-%H%M%S}-{track}", track_id=track, first_ts=ts, last_ts=ts)
            v.area = area
            v._in_alarm = in_alarm
            if area:
                v.path.append(area)
            self._by_track[track] = v
        else:
            # The time since the last check is credited to where the person was
            # at that check (same rule for areas and the alarm area).
            dt = ts - v.last_ts
            if v.area:
                v.area_seconds[v.area] = v.area_seconds.get(v.area, 0.0) + dt
            if v._in_alarm:
                v.alarm_area_seconds += dt
            v._in_alarm = in_alarm
            v.last_ts = ts
            v.checks += 1
            self._update_area(v, ts, area)

        if in_alarm and not self.armed:
            v.in_alarm_disarmed = True
        v.max_confidence = max(v.max_confidence, conf)
        incident = self.current_incident()
        if incident and incident not in v.incidents:
            v.incidents.append(incident)
        if frame is not None:
            self._keep_best_crop(v, frame, xyxy, conf)

        if not v.confirmed and v.checks >= self.min_visit_checks:
            v.confirmed = True
            self.visit_count += 1
            self.events.emit(
                "visit_start", self.wall(v.first_ts), visit=v.id, track=v.track_id, area=v.area
            )
            log.info("visit started %s area=%s", v.id, v.area or "-")

    def _update_area(self, v: Visit, ts: float, area: str | None) -> None:
        if area == v.area:
            v._candidate, v._candidate_count = None, 0
            return
        if area == v._candidate:
            v._candidate_count += 1
        else:
            v._candidate, v._candidate_count = area, 1
        if v._candidate_count < self.area_debounce_checks:
            return
        old = v.area
        v.area = area
        v._candidate, v._candidate_count = None, 0
        if area and (not v.path or v.path[-1] != area):
            v.path.append(area)
        if v.confirmed:
            when = self.wall(ts)
            if old:
                self.events.emit("area_exit", when, visit=v.id, area=old)
            if area:
                self.events.emit("area_enter", when, visit=v.id, area=area)
            log.info("visit %s moved %s -> %s", v.id, old or "-", area or "-")

    def _keep_best_crop(self, v: Visit, frame: np.ndarray, xyxy, conf: float) -> None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(c) for c in xyxy]
        bw, bh = x2 - x1, y2 - y1
        # Prefer big, confident, fully visible boxes.
        touches_edge = x1 <= 2 or y1 <= 2 or x2 >= w - 3 or y2 >= h - 3
        score = bw * bh * conf * (0.5 if touches_edge else 1.0)
        if score <= v._best_score:
            return
        mx, my = 0.15 * bw, 0.10 * bh
        cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        cx2, cy2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            return
        v._best_score = score
        v._best_crop = frame[cy1:cy2, cx1:cx2].copy()

    def _end(self, v: Visit) -> None:
        if not v.confirmed:
            log.debug("dropped unconfirmed track %d (%d checks)", v.track_id, v.checks)
            return
        start, end = self.wall(v.first_ts), self.wall(v.last_ts)
        thumb = None
        if v._best_crop is not None:
            folder = self.thumbs_dir(start)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{v.id}.jpg"
            if cv2.imwrite(str(path), v._best_crop, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                thumb = str(path)
        self.events.emit(
            "visit_end", end,
            visit=v.id, track=v.track_id, start=iso(start), end=iso(end),
            duration_s=round(v.duration, 1), path=v.path,
            area_seconds={k: round(s, 1) for k, s in v.area_seconds.items()},
            alarm_area_s=round(v.alarm_area_seconds, 1), alarm=v.alarmed,
            alarm_area_while_disarmed=v.in_alarm_disarmed,
            max_confidence=round(v.max_confidence, 2), thumbnail=thumb,
            incidents=v.incidents,
        )
        log.info(
            "visit ended %s duration=%.0fs path=%s", v.id, v.duration, " > ".join(v.path) or "-"
        )
