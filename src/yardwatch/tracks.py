"""Where people walked: a local SQLite database of floor positions per visit.

    movement/tracks.db        positions, visits, camera views, calibrations
    movement/views/*.jpg      one picture of the scene per camera view

## Reading tracks from Python

    from yardwatch.tracks import TrackStore

    with TrackStore(cfg.movement.folder) as store:
        for track in store.tracks(date(2026, 12, 15)):   # or tracks(first, last)
            track.visit_id, track.start, track.end       # same ID as in events and reports
            track.t, track.xy, track.visible             # epoch seconds, 0..1 of the frame
            track.metres()                               # N x 2 floor metres, NaN = unknown
            track.distance()                             # floor.Distance

        store.distance("v20261215-140201-3")             # one visit
        store.total_distance(["v2026...", "v2026..."])   # several, e.g. one person's day

`Distance.metres` is None when the distance isn't known (no calibration, or
nothing measurable); `Distance.complete` is False when it is only a minimum.
Distances are worked out when asked for, so a calibration also applies to
earlier tracks from the same camera view.

Reading is safe while yardwatch runs (SQLite WAL mode); tracks show up within a
couple of seconds. A track belongs to the local day its visit started on.
Walk-test visits are left out unless you pass include_test=True.

## Views: when the camera moves

Every visit belongs to a view: one source in one position. Calibrations and
background pictures belong to a view too, so nothing measured or drawn for one
position is applied to another. See movement.py for how a new view starts.

## Changing the schema

Append a list of SQL statements to MIGRATIONS and never edit an earlier one.
Databases are upgraded one step at a time when opened, each in a transaction.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .floor import Distance, FloorPlane, total, walked

log = logging.getLogger(__name__)

DB_NAME = "tracks.db"

# Version N of the schema is MIGRATIONS[:N]; the database keeps N in user_version.
MIGRATIONS: list[list[str]] = [
    [
        # One source in one camera position. `background` is relative to the folder.
        """CREATE TABLE views (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            created_at REAL NOT NULL,
            last_used_at REAL NOT NULL,
            background TEXT)""",
        # The newest one of a view is in force for all its tracks; older ones are history.
        """CREATE TABLE calibrations (
            id INTEGER PRIMARY KEY,
            view_id INTEGER NOT NULL REFERENCES views(id) ON DELETE CASCADE,
            created_at REAL NOT NULL,
            corners TEXT NOT NULL,
            width_m REAL NOT NULL,
            length_m REAL NOT NULL)""",
        # `visit_id` is the ID used in events and reports; `id` keeps points small.
        """CREATE TABLE visits (
            id INTEGER PRIMARY KEY,
            visit_id TEXT NOT NULL UNIQUE,
            view_id INTEGER NOT NULL REFERENCES views(id),
            track_id INTEGER NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL,
            test INTEGER NOT NULL DEFAULT 0)""",
        "CREATE INDEX visits_started ON visits(started_at)",
        "CREATE INDEX visits_view ON visits(view_id)",
        # t: epoch seconds. x, y: 0..1 of the frame. visible: 0 = feet cut off by the frame edge.
        """CREATE TABLE points (
            visit INTEGER NOT NULL REFERENCES visits(id) ON DELETE CASCADE,
            t REAL NOT NULL,
            x REAL NOT NULL,
            y REAL NOT NULL,
            visible INTEGER NOT NULL,
            PRIMARY KEY (visit, t)) WITHOUT ROWID""",
    ],
]


@dataclass(frozen=True)
class View:
    id: int
    source: str
    frame_wh: tuple[int, int]
    created_at: float
    background: Path | None
    plane: FloorPlane | None  # None: not calibrated


@dataclass(frozen=True)
class VisitPoints:
    """New positions of one visit, on their way to the database."""

    visit_id: str
    track_id: int
    started_at: float
    points: list[tuple[float, float, float, bool]]  # (t, x, y, visible)


@dataclass(frozen=True)
class Track:
    visit_id: str
    track_id: int
    view: View
    start: datetime
    end: datetime
    test: bool
    t: np.ndarray  # epoch seconds, increasing
    xy: np.ndarray  # N x 2, 0..1 of the frame
    visible: np.ndarray  # False: the frame edge cut the person off, so xy isn't the floor position

    def metres(self) -> np.ndarray:
        """N x 2 positions on the floor, measured from the first calibration
        corner. NaN where unknown. Not smoothed: use distance() for distances."""
        if self.view.plane is None:
            return np.full((len(self.t), 2), np.nan)
        out, _ = self.view.plane.project(self.xy)
        out[~self.visible] = np.nan
        return out

    def distance(self) -> Distance:
        return walked(self.t, self.xy, self.visible, self.view.plane)


class TrackStore:
    """The movement database. Use one instance per thread."""

    def __init__(self, folder: Path, create: bool = False) -> None:
        """Opens an existing database, upgrading its schema if needed. Raises
        FileNotFoundError if there is none, unless create=True."""
        self.folder = Path(folder)
        self.path = self.folder / DB_NAME
        if create:
            self.folder.mkdir(parents=True, exist_ok=True)
        elif not self.path.exists():
            raise FileNotFoundError(f"no movement recorded yet ({self.path} does not exist)")
        # isolation_level=None: transactions are explicit, through _write().
        self._db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            # WAL lets others read while yardwatch writes. A crash of yardwatch loses
            # nothing already committed; a power cut can lose the last few commits.
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA secure_delete = ON")  # expired tracks are really gone
            self._migrate()
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> "TrackStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @property
    def schema_version(self) -> int:
        return self._db.execute("PRAGMA user_version").fetchone()[0]

    def _migrate(self) -> None:
        if self.schema_version > len(MIGRATIONS):
            raise RuntimeError(
                f"{self.path} was written by a newer yardwatch (schema {self.schema_version}, "
                f"this version knows {len(MIGRATIONS)}). Update yardwatch to use it."
            )
        while self.schema_version < len(MIGRATIONS):
            with self._write():
                version = self.schema_version  # another process may have got here first
                if version < len(MIGRATIONS):
                    for statement in MIGRATIONS[version]:
                        self._db.execute(statement)
                    self._db.execute(f"PRAGMA user_version = {version + 1}")

    def _write(self) -> "_Transaction":
        return _Transaction(self._db)

    # -- tracks --------------------------------------------------------------

    def tracks(self, first: date, last: date | None = None, include_test: bool = False) -> list[Track]:
        """Visits that started on a local day, or from `first` to `last` inclusive."""
        start = datetime(first.year, first.month, first.day).timestamp()
        after = (last or first) + timedelta(days=1)
        end = datetime(after.year, after.month, after.day).timestamp()
        return self._tracks(
            "started_at >= ? AND started_at < ?" + ("" if include_test else " AND test = 0"), (start, end)
        )

    def track(self, visit_id: str) -> Track | None:
        return next(iter(self._tracks("visit_id = ?", (visit_id,))), None)

    def distance(self, visit_id: str) -> Distance:
        track = self.track(visit_id)
        return track.distance() if track else Distance(None, reason="no track recorded")

    def total_distance(self, visit_ids: Iterable[str]) -> Distance:
        return total([self.distance(v) for v in visit_ids])

    def _tracks(self, where: str, params: tuple) -> list[Track]:
        rows = self._db.execute(
            "SELECT id, visit_id, view_id, track_id, started_at, ended_at, test "
            f"FROM visits WHERE {where} ORDER BY started_at, id", params,
        ).fetchall()
        views: dict[int, View] = {}
        out = []
        for key, visit_id, view_id, track_id, started, ended, test in rows:
            if view_id not in views:
                views[view_id] = self.view(view_id)
            pts = np.array(
                self._db.execute("SELECT t, x, y, visible FROM points WHERE visit = ? ORDER BY t", (key,)).fetchall(),
                dtype=np.float64,
            ).reshape(-1, 4)
            out.append(Track(
                visit_id, track_id, views[view_id],
                datetime.fromtimestamp(started).astimezone(), datetime.fromtimestamp(ended).astimezone(),
                bool(test), pts[:, 0], pts[:, 1:3], pts[:, 3].astype(bool),
            ))
        return out

    def add(self, view_id: int, batch: list[VisitPoints], test: bool = False) -> None:
        """Save new positions in one transaction. Visits are created on first use."""
        with self._write():
            for v in batch:
                last = max((p[0] for p in v.points), default=v.started_at)
                key = self._db.execute(
                    "INSERT INTO visits (visit_id, view_id, track_id, started_at, ended_at, test) "
                    "VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (visit_id) DO UPDATE SET ended_at = max(ended_at, excluded.ended_at) "
                    "RETURNING id",
                    (v.visit_id, view_id, v.track_id, v.started_at, last, int(test)),
                ).fetchone()[0]
                self._db.executemany(
                    "INSERT OR REPLACE INTO points (visit, t, x, y, visible) VALUES (?, ?, ?, ?, ?)",
                    [(key, round(t, 3), round(x, 5), round(y, 5), int(ok)) for t, x, y, ok in v.points],
                )

    def prune(self, retention_days: float, now: float | None = None) -> int:
        """Delete visits older than `retention_days`, and views nothing uses any
        more. Returns the number of visits deleted."""
        cutoff = (time.time() if now is None else now) - retention_days * 86400
        with self._write():
            deleted = self._db.execute("DELETE FROM visits WHERE ended_at < ?", (cutoff,)).rowcount
            old = self._db.execute(
                "DELETE FROM views WHERE last_used_at < ? AND id NOT IN (SELECT view_id FROM visits) "
                "AND id NOT IN (SELECT id FROM (SELECT id, max(last_used_at) FROM views GROUP BY source)) "
                "RETURNING background", (cutoff,),
            ).fetchall()
        for (name,) in old:
            if name:
                (self.folder / name).unlink(missing_ok=True)
        return deleted

    # -- views and calibrations ----------------------------------------------

    def view(self, view_id: int) -> View:
        found = self._views("id = ?", (view_id,))
        if not found:
            raise KeyError(f"no view {view_id}")
        return found[0]

    def views(self, source: str | None = None) -> list[View]:
        """Camera views, most recently used first."""
        return self._views("source = ?", (source,)) if source else self._views("1", ())

    def _views(self, where: str, params: tuple) -> list[View]:
        out = []
        for id_, source, w, h, created, background in self._db.execute(
            f"SELECT id, source, width, height, created_at, background FROM views WHERE {where} "
            "ORDER BY last_used_at DESC, id DESC", params,
        ).fetchall():
            cal = self._db.execute(
                "SELECT corners, width_m, length_m FROM calibrations WHERE view_id = ? ORDER BY id DESC LIMIT 1",
                (id_,),
            ).fetchone()
            plane = FloorPlane(json.loads(cal[0]), cal[1], cal[2], w / h) if cal else None
            out.append(View(id_, source, (w, h), created, self.folder / background if background else None, plane))
        return out

    def add_view(self, source: str, frame: np.ndarray, now: float | None = None) -> View:
        now = time.time() if now is None else now
        h, w = frame.shape[:2]
        with self._write():
            id_ = self._db.execute(
                "INSERT INTO views (source, width, height, created_at, last_used_at) VALUES (?, ?, ?, ?, ?)",
                (source, w, h, now, now),
            ).lastrowid
        try:
            self.set_background(id_, frame)
        except OSError:  # the view works without its picture
            log.exception("could not save the background picture of view %d", id_)
        return self.view(id_)

    def use_view(self, view_id: int, now: float | None = None) -> None:
        with self._write():
            self._db.execute("UPDATE views SET last_used_at = ? WHERE id = ?",
                             (time.time() if now is None else now, view_id))

    def set_background(self, view_id: int, frame: np.ndarray) -> None:
        name = f"views/view-{view_id}.jpg"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"could not write {path}")
        with self._write():
            self._db.execute("UPDATE views SET background = ? WHERE id = ?", (name, view_id))

    def calibrate(self, view_id: int, corners, width_m: float, length_m: float) -> View:
        """Set a view's calibration. It applies to all tracks of that view."""
        w, h = self.view(view_id).frame_wh
        FloorPlane(corners, width_m, length_m, w / h)  # raises ValueError if unusable
        points = [[round(float(x), 5), round(float(y), 5)] for x, y in corners]
        with self._write():
            self._db.execute(
                "INSERT INTO calibrations (view_id, created_at, corners, width_m, length_m) VALUES (?, ?, ?, ?, ?)",
                (view_id, time.time(), json.dumps(points), float(width_m), float(length_m)),
            )
        return self.view(view_id)


class _Transaction:
    """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK on any error."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def __enter__(self) -> None:
        self.db.execute("BEGIN IMMEDIATE")

    def __exit__(self, exc_type, *_) -> None:
        self.db.execute("ROLLBACK" if exc_type else "COMMIT")
