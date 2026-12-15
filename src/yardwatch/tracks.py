"""Where people walked: a local SQLite database of floor positions per visit.

    movement/tracks.db        positions, visits, camera views, calibrations
    movement/views/*.jpg      one picture of the scene per camera view

## Reading tracks from Python

    from yardwatch.tracks import TrackStore

    with TrackStore(cfg.movement.folder) as store:
        for track in store.tracks(date(2026, 12, 15)):   # or tracks(first, last)
            track.visit_id, track.start, track.end       # same ID as in events and reports
            track.t, track.xy, track.visible             # epoch seconds, 0..1 of the frame
            track.confirmed                              # the camera was where the view says
            track.metres()                               # N x 2 floor metres, NaN = unknown
            track.distance()                             # floor.Distance

        store.distance("v20261215-140201-3")             # one visit
        store.total_distance(["v2026...", "v2026..."])   # several, e.g. one person's day

Check `Distance.status` before using `Distance.metres`:

    "complete"     metres is the distance walked
    "partial"      metres is a minimum, some movement couldn't be measured
    "unconfirmed"  it isn't certain (yet) that the camera was where it was
                   calibrated; metres may be wrong (and a minimum too, if
                   `partial` is True)
    "unknown"      metres is None, `reason` says why

A total is only as good as its worst visit. `Distance.describe()` words all this
for people. Distances are worked out when asked for, so a calibration also
applies to earlier tracks from the same camera view.

Reading is safe while yardwatch runs (SQLite WAL mode); tracks show up within a
couple of seconds. A track belongs to the local day its visit started on.
Walk-test visits are left out unless you pass include_test=True.

## Views: when the camera moves

Every visit belongs to a view: one source in one position. Calibrations and
background pictures belong to a view too, so nothing measured or drawn for one
position is applied to another.

A visit starts out unconfirmed. It is confirmed if it lies within a "sighting" of
its view: a stretch of time in which every check recognised the view, the first
one before the visit began and the last one after it ended. That is worked out
when tracks are read, so whatever prevents a check (a crash, a dark picture, a
full disk) leaves visits unconfirmed. Visits of the last minute usually are: the
check after them is still to come. Programs that add visits themselves report
what they know with saw_view().

View IDs are never used twice. If two views turn out to be one, merge_view() keeps
the old ID as another name for the one that stays. See views.py and movement.py.

## Changing the schema

Append a list of SQL statements to MIGRATIONS and never edit an earlier one.
Databases are upgraded one step at a time when opened, each in a transaction.
Foreign keys are not enforced during a step, so a table can be rebuilt the usual
SQLite way (create new, copy, drop old, rename) without deleting what refers to
it. They are checked before the step is committed.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .floor import Distance, FloorPlane, total, unconfirmed, walked
from .views import Look, look_at

log = logging.getLogger(__name__)

DB_NAME = "tracks.db"
MAX_LOOKS = 12  # per view, about 60 KB each; the newest are kept
GOING_ON, UNSURE, MOVED = 0, 1, 2  # how a sighting ended: not yet, or what the next check found

# Version N of the schema is MIGRATIONS[:N]; the database keeps N in user_version.
MIGRATIONS: list[list[str]] = [
    [
        # One source in one camera position. `background` is relative to the folder;
        # `background_empty`: nobody is in it. `follows`: the view before it, if the camera
        # moved. `merged_into`: this is only another name for that view. AUTOINCREMENT: a
        # running yardwatch may still hold the ID of a deleted view.
        """CREATE TABLE views (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            created_at REAL NOT NULL,
            last_used_at REAL NOT NULL,
            background TEXT,
            background_light REAL,
            background_empty INTEGER NOT NULL DEFAULT 0,
            follows INTEGER REFERENCES views(id) ON DELETE SET NULL,
            merged_into INTEGER REFERENCES views(id) ON DELETE CASCADE)""",
        # From `since` to `until`, every check recognised the view. `ended`: 0 = the next check
        # may extend it, 1 = the next one couldn't tell, 2 = the next one saw that the camera moved.
        """CREATE TABLE sightings (
            id INTEGER PRIMARY KEY,
            view_id INTEGER NOT NULL REFERENCES views(id) ON DELETE CASCADE,
            since REAL NOT NULL,
            until REAL NOT NULL,
            ended INTEGER NOT NULL DEFAULT 0)""",
        "CREATE INDEX sightings_view ON sightings(view_id, since)",
        # What a view looks like at different light levels, to recognise it (views.Look).
        """CREATE TABLE view_looks (
            id INTEGER PRIMARY KEY,
            view_id INTEGER NOT NULL REFERENCES views(id) ON DELETE CASCADE,
            light REAL NOT NULL,
            points BLOB NOT NULL,
            descriptors BLOB NOT NULL)""",
        # The newest one of a view is in force for all its tracks; older ones are history.
        """CREATE TABLE calibrations (
            id INTEGER PRIMARY KEY,
            view_id INTEGER NOT NULL REFERENCES views(id) ON DELETE CASCADE,
            created_at REAL NOT NULL,
            corners TEXT NOT NULL,
            width_m REAL NOT NULL,
            length_m REAL NOT NULL)""",
        # `visit_id` is the ID used in events and reports; `id` keeps points small.
        # `run` is the yardwatch run that recorded it. Two runs started in the same second
        # can make the same ID: the second is refused, and `shared_id` is set because an
        # event with that ID may belong to either.
        """CREATE TABLE visits (
            id INTEGER PRIMARY KEY,
            visit_id TEXT NOT NULL UNIQUE,
            view_id INTEGER NOT NULL REFERENCES views(id),
            track_id INTEGER NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL,
            test INTEGER NOT NULL DEFAULT 0,
            run TEXT NOT NULL DEFAULT '',
            shared_id INTEGER NOT NULL DEFAULT 0)""",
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
    follows: int | None = None  # the view before this one, if the camera moved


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
    shared_id: bool = False  # two runs used this visit ID; these are the positions of one of them
    confirmed: bool = False  # the view was recognised before, during and after this visit

    def metres(self) -> np.ndarray:
        """N x 2 positions on the floor, measured from the first calibration
        corner. NaN where unknown. Not smoothed: use distance() for distances.
        Only certain if `confirmed`."""
        if self.view.plane is None:
            return np.full((len(self.t), 2), np.nan)
        out, _ = self.view.plane.project(self.xy)
        out[~self.visible] = np.nan
        return out

    def distance(self) -> Distance:
        if self.shared_id:
            return Distance(None, samples=len(self.t), reason="two runs used this visit ID")
        distance = walked(self.t, self.xy, self.visible, self.view.plane)
        return distance if self.confirmed else unconfirmed(distance)


class TrackStore:
    """The movement database. Use one instance per thread."""

    def __init__(self, folder: Path, create: bool = False) -> None:
        """Opens an existing database, upgrading its schema if needed. Raises
        FileNotFoundError if there is none, unless create=True."""
        self.folder = Path(folder)
        self.path = self.folder / DB_NAME
        self._run = uuid.uuid4().hex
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
            self._db.execute("PRAGMA secure_delete = ON")  # expired tracks are really gone
            self._db.execute("PRAGMA foreign_keys = OFF")  # or dropping a table in a rebuild empties others
            self._migrate()
            self._db.execute("PRAGMA foreign_keys = ON")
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
                    broken = self._db.execute("PRAGMA foreign_key_check").fetchall()
                    if broken:
                        raise RuntimeError(f"schema step {version + 1} would break references: {broken[:3]}")
                    self._db.execute(f"PRAGMA user_version = {version + 1}")

    def _write(self) -> "_Transaction":
        return _Transaction(self._db, "IMMEDIATE")

    def _read(self) -> "_Transaction":
        """Everything read inside is from one moment, whatever others write."""
        return _Transaction(self._db, "DEFERRED")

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
        with self._read():
            return total([self.distance(v) for v in visit_ids])

    def _tracks(self, where: str, params: tuple) -> list[Track]:
        views: dict[int, View] = {}
        out = []
        with self._read():
            for key, visit_id, view_id, track_id, started, ended, test, shared, confirmed in self._db.execute(
                "SELECT id, visit_id, view_id, track_id, started_at, ended_at, test, shared_id, "
                "EXISTS (SELECT 1 FROM sightings s WHERE s.view_id = visits.view_id "
                "        AND s.since <= started_at AND s.until >= ended_at) "
                f"FROM visits WHERE {where} ORDER BY started_at, id", params,
            ).fetchall():
                if view_id not in views:
                    views[view_id] = self.view(view_id)
                pts = np.array(self._db.execute(
                    "SELECT t, x, y, visible FROM points WHERE visit = ? ORDER BY t", (key,)).fetchall(),
                    dtype=np.float64,
                ).reshape(-1, 4)
                out.append(Track(
                    visit_id, track_id, views[view_id],
                    datetime.fromtimestamp(started).astimezone(), datetime.fromtimestamp(ended).astimezone(),
                    bool(test), pts[:, 0], pts[:, 1:3], pts[:, 3].astype(bool), bool(shared), bool(confirmed),
                ))
        return out

    def add(self, view_id: int, batch: list[VisitPoints], test: bool = False, run: str | None = None) -> list[str]:
        """Save new positions in one transaction. Visits are created on first use.
        `run` identifies the recording run (default: this TrackStore). Returns the
        visit IDs refused because another run already used them. Raises KeyError
        if the view has been deleted. The visits are unconfirmed, see saw_view()."""
        refused = []
        with self._write():
            view_id = self._actual(view_id)
            for v in batch:
                last = max((p[0] for p in v.points), default=v.started_at)
                row = self._db.execute(
                    "INSERT INTO visits (visit_id, view_id, track_id, started_at, ended_at, test, run) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (visit_id) DO UPDATE SET ended_at = max(ended_at, excluded.ended_at) "
                    "WHERE run = excluded.run RETURNING id",
                    (v.visit_id, view_id, v.track_id, v.started_at, last, int(test), run or self._run),
                ).fetchone()
                if row is None:
                    self._db.execute("UPDATE visits SET shared_id = 1 WHERE visit_id = ?", (v.visit_id,))
                    refused.append(v.visit_id)
                    continue
                self._db.executemany(
                    "INSERT OR REPLACE INTO points (visit, t, x, y, visible) VALUES (?, ?, ?, ?, ?)",
                    [(row[0], round(t, 3), round(x, 5), round(y, 5), int(ok)) for t, x, y, ok in v.points],
                )
        return refused

    def delete(self, visit_ids: Iterable[str]) -> bool:
        """Delete visits with their positions, e.g. of a person to be forgotten. False if
        another program is reading, so that traces stay in the -wal file until prune()."""
        with self._write():
            self._db.executemany("DELETE FROM visits WHERE visit_id = ?", [(v,) for v in visit_ids])
        return self._checkpoint()

    def _checkpoint(self) -> bool:
        return not self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]

    def prune(self, retention_days: float, now: float | None = None, keep_views: Collection[int] = ()) -> int:
        """Delete visits older than `retention_days`, and views nothing uses any
        more except `keep_views`. Returns the number of visits deleted."""
        cutoff = (time.time() if now is None else now) - retention_days * 86400
        with self._write():
            deleted = self._db.execute("DELETE FROM visits WHERE ended_at < ?", (cutoff,)).rowcount
            # Each view keeps its newest sighting, which the next check extends.
            self._db.execute("DELETE FROM sightings WHERE until < ? AND id NOT IN "
                             "(SELECT id FROM (SELECT id, max(until) FROM sightings GROUP BY view_id))", (cutoff,))
            keep = [self._actual(v) for v in keep_views]
            # Merged views stay as long as the one they are another name for.
            old = self._db.execute(
                "DELETE FROM views WHERE last_used_at < ? AND merged_into IS NULL "
                "AND id NOT IN (SELECT view_id FROM visits) "
                f"AND id NOT IN ({','.join(str(int(v)) for v in keep)}) "
                "AND id NOT IN (SELECT id FROM (SELECT id, max(last_used_at) FROM views "
                "               WHERE merged_into IS NULL GROUP BY source)) "
                "RETURNING background", (cutoff,),
            ).fetchall()
        for (name,) in old:
            if name:
                (self.folder / name).unlink(missing_ok=True)
        self._checkpoint()  # also finishes what delete() could not
        return deleted

    # -- views and calibrations ----------------------------------------------

    def view(self, view_id: int) -> View:
        """Raises KeyError if it doesn't exist. A merged view's ID gives the view it became."""
        with self._read():
            return self._views("id = ?", (self._actual(view_id),))[0]

    def views(self, source: str | None = None) -> list[View]:
        """Camera views, most recently used first."""
        with self._read():
            return self._views("source = ?", (source,)) if source else self._views("1", ())

    def _actual(self, view_id: int) -> int:
        row = self._db.execute("SELECT coalesce(merged_into, id) FROM views WHERE id = ?", (view_id,)).fetchone()
        if row is None:
            raise KeyError(f"no view {view_id}")
        return row[0]

    def _views(self, where: str, params: tuple) -> list[View]:
        out = []
        for id_, source, w, h, created, background, follows in self._db.execute(
            "SELECT id, source, width, height, created_at, background, follows "
            f"FROM views WHERE merged_into IS NULL AND {where} ORDER BY last_used_at DESC, id DESC", params,
        ).fetchall():
            cal = self._db.execute(
                "SELECT corners, width_m, length_m FROM calibrations WHERE view_id = ? ORDER BY id DESC LIMIT 1",
                (id_,),
            ).fetchone()
            plane = FloorPlane(json.loads(cal[0]), cal[1], cal[2], w / h) if cal else None
            out.append(View(id_, source, (w, h), created, self.folder / background if background else None,
                            plane, follows))
        return out

    def add_view(self, source: str, frame: np.ndarray, now: float | None = None, look: Look | None = None,
                 empty: bool = False) -> View:
        """A new camera position. `empty`: nobody is in `frame`."""
        now = time.time() if now is None else now
        h, w = frame.shape[:2]
        with self._write():
            before = self._views("source = ?", (source,))
            id_ = self._db.execute(
                "INSERT INTO views (source, width, height, created_at, last_used_at, follows) "
                "VALUES (?, ?, ?, ?, ?, ?)", (source, w, h, now, now, before[0].id if before else None),
            ).lastrowid
            self._insert_look(id_, look or look_at(frame))
        try:
            self.set_background(id_, frame, empty)
        except Exception:  # the view works without its picture
            log.exception("could not save the background picture of view %d", id_)
        return self.view(id_)

    def use_view(self, view_id: int, now: float | None = None) -> None:
        with self._write():
            self._db.execute("UPDATE views SET last_used_at = ? WHERE id = ?",
                             (time.time() if now is None else now, self._actual(view_id)))

    def set_background(self, view_id: int, frame: np.ndarray, empty: bool = False) -> None:
        view_id = self.view(view_id).id
        name = f"views/view-{view_id}.jpg"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"could not write {path}")
        with self._write():
            self._db.execute(
                "UPDATE views SET background = ?, background_light = ?, background_empty = ? WHERE id = ?",
                (name, float(frame.mean()), int(empty), view_id),
            )

    def refresh_background(self, view_id: int, frame: np.ndarray) -> bool:
        """Use a picture without people, unless the one there has none either and
        is clearly brighter (a day picture is more use than a night one)."""
        light, empty = self._db.execute(
            "SELECT coalesce(background_light, 0), background_empty FROM views WHERE id = ?",
            (self.view(view_id).id,),
        ).fetchone()
        if empty and frame.mean() < 0.8 * light:
            return False
        self.set_background(view_id, frame, empty=True)
        return True

    def looks(self, view_id: int) -> list[Look]:
        return [
            Look(light, np.frombuffer(points, np.float32).reshape(-1, 2),
                 np.frombuffer(descriptors, np.uint8).reshape(-1, 32))
            for light, points, descriptors in self._db.execute(
                "SELECT light, points, descriptors FROM view_looks WHERE view_id = ? ORDER BY id DESC",
                (self.view(view_id).id,))
        ]

    def add_look(self, view_id: int, look: Look) -> None:
        with self._write():
            self._insert_look(self._actual(view_id), look)

    def _insert_look(self, view_id: int, look: Look) -> None:
        self._db.execute(
            "INSERT INTO view_looks (view_id, light, points, descriptors) VALUES (?, ?, ?, ?)",
            (view_id, look.light, look.points.tobytes(), look.descriptors.tobytes()),
        )
        self._trim_looks(view_id)

    def _trim_looks(self, view_id: int) -> None:
        self._db.execute(
            "DELETE FROM view_looks WHERE view_id = ?1 AND id NOT IN "
            "(SELECT id FROM view_looks WHERE view_id = ?1 ORDER BY id DESC LIMIT ?2)", (view_id, MAX_LOOKS))

    def saw_view(self, view_id: int, since: float, until: float, run: str | None = None) -> None:
        """Every check from `since` to `until` (epoch seconds) recognised this view,
        so visits in that time are confirmed. This carries on from the last sighting
        if no check failed to recognise the view after it, also in an earlier run.

        With `run`, that run's visits since then that were saved under another view,
        before it was clear which one this is, are moved here."""
        with self._write():
            view_id = self._actual(view_id)
            self._end_sightings(UNSURE, "view_id != ?1 AND view_id IN (SELECT id FROM views "
                                        "WHERE source = (SELECT source FROM views WHERE id = ?1))", view_id)
            row = self._db.execute("UPDATE sightings SET since = min(since, ?), until = max(until, ?) "
                                   "WHERE view_id = ? AND ended = ? RETURNING id",
                                   (since, until, view_id, GOING_ON)).fetchone()
            if row is None:
                self._db.execute("INSERT INTO sightings (view_id, since, until) VALUES (?, ?, ?)",
                                 (view_id, since, until))
            if run is not None:
                self._db.execute("UPDATE visits SET view_id = ? WHERE run = ? AND started_at >= ? AND view_id != ?",
                                 (view_id, run, since, view_id))

    def lost_view(self, view_id: int, moved: bool = False) -> None:
        """A check didn't recognise this view (`moved`: it saw that the camera has
        moved). Visits that go on after the last sighting stay unconfirmed."""
        with self._write():
            self._end_sightings(MOVED if moved else UNSURE, "view_id = ?1", self._actual(view_id))

    def _end_sightings(self, how: int, where: str, view_id: int) -> None:
        self._db.execute(f"UPDATE sightings SET ended = ?2 WHERE ended = {GOING_ON} AND {where}", (view_id, how))

    def vouch_for(self, view_id: int, now: float | None = None) -> float:
        """The owner says that the camera has not moved, which settles every check
        that couldn't tell, back to the last one that saw it move. Returns since when."""
        now = time.time() if now is None else now
        with self._write():
            view_id = self._actual(view_id)
            since, joined = None, []
            for id_, start, ended in self._db.execute(
                "SELECT id, since, ended FROM sightings WHERE view_id = ? ORDER BY until DESC, id DESC", (view_id,)
            ).fetchall():
                if joined and ended == MOVED:
                    break
                since = start if since is None else min(since, start)
                joined.append((id_,))
            if since is None:
                since = self._db.execute("SELECT created_at FROM views WHERE id = ?", (view_id,)).fetchone()[0]
            self._db.executemany("DELETE FROM sightings WHERE id = ?", joined)
            self._db.execute("INSERT INTO sightings (view_id, since, until) VALUES (?, ?, ?)", (view_id, since, now))
        return since

    def merge_view(self, view_id: int, same_as: int) -> View:
        """The camera never moved from view `same_as` to `view_id`: make them one.
        `view_id` stays valid as another name, since a running yardwatch may use it."""
        with self._write():
            view_id, same_as = self._actual(view_id), self._actual(same_as)
            if view_id == same_as:
                return self._views("id = ?", (same_as,))[0]
            background = self._views("id = ?", (view_id,))[0].background
            self._db.execute("UPDATE visits SET view_id = ? WHERE view_id = ?", (same_as, view_id))
            self._db.execute("UPDATE view_looks SET view_id = ? WHERE view_id = ?", (same_as, view_id))
            self._trim_looks(same_as)
            # What ended the last sighting before view_id began was not a move after all.
            self._db.execute(
                "UPDATE sightings SET ended = ? WHERE ended != 0 AND id = (SELECT id FROM sightings WHERE view_id = ? "
                "AND since <= (SELECT created_at FROM views WHERE id = ?) ORDER BY until DESC LIMIT 1)",
                (UNSURE, same_as, view_id))
            self._db.execute("UPDATE sightings SET view_id = ? WHERE view_id = ?", (same_as, view_id))
            if self._views("id = ?", (same_as,))[0].plane is None:
                self._db.execute("UPDATE calibrations SET view_id = ? WHERE view_id = ?", (same_as, view_id))
            self._db.execute("UPDATE views SET follows = NULLIF(?1, id) WHERE follows = ?2", (same_as, view_id))
            self._db.execute("UPDATE views SET merged_into = ?1, background = NULL WHERE id = ?2 OR merged_into = ?2",
                             (same_as, view_id))
            self._db.execute("UPDATE views SET last_used_at = ? WHERE id = ?", (time.time(), same_as))
            merged = self._views("id = ?", (same_as,))[0]
        if background:
            background.unlink(missing_ok=True)
        return merged

    def calibrate(self, view_id: int, corners, width_m: float, length_m: float) -> View:
        """Set a view's calibration. It applies to all tracks of that view."""
        w, h = self.view(view_id).frame_wh
        FloorPlane(corners, width_m, length_m, w / h)  # raises ValueError if unusable
        points = [[round(float(x), 5), round(float(y), 5)] for x, y in corners]
        with self._write():
            self._db.execute(
                "INSERT INTO calibrations (view_id, created_at, corners, width_m, length_m) VALUES (?, ?, ?, ?, ?)",
                (self._actual(view_id), time.time(), json.dumps(points), float(width_m), float(length_m)),
            )
        return self.view(view_id)


class _Transaction:
    """BEGIN ... COMMIT, or ROLLBACK on any error. Part of the outer one if nested."""

    def __init__(self, db: sqlite3.Connection, kind: str) -> None:
        self.db = db
        self.kind = kind

    def __enter__(self) -> None:
        self.nested = self.db.in_transaction
        if not self.nested:
            self.db.execute(f"BEGIN {self.kind}")

    def __exit__(self, exc_type, *_) -> None:
        if self.nested:
            return
        try:
            if exc_type is None:
                self.db.execute("COMMIT")
        finally:
            if self.db.in_transaction:  # an error, or the commit itself failed (disk full)
                self.db.execute("ROLLBACK")
