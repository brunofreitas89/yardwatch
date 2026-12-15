"""Who came back: people, the visits that belong to them, and what they look like.

    people/people.db       people, visits, how sure each link is, feature vectors
    people/pictures/*.jpg  one small picture per visit

## Reading from Python

    from yardwatch.people import PeopleStore

    with PeopleStore(cfg.people.folder) as store:
        links = store.links(visit_ids)          # visit ID -> Link
        person = store.find("Anna")             # by name or number
        store.visits_of(person.id)              # their Links, oldest first
        store.possible_visits(person.id)        # Links that may be theirs: never add these up

`Link.person` is None when a visit can't be given to one person, because there
was no clear picture ("unclear") or because it seems to show two ("mixed").

## Rules

- A possible match is never a visit of that person. The visit gets a person of
  its own, with a note of who it may be.
- The program only ever assigns visits it hasn't assigned before, so what the
  owner corrects stays corrected. Later visits are compared with the corrected
  groups.
- Two visits in view at the same time never go to one person automatically. If their
  boxes always overlapped, it may have been one person detected twice: "possible" at most.
- Person numbers are never used twice, not even after a person is forgotten.

The schema is versioned like the one in tracks.py: append to MIGRATIONS, never
edit an earlier step.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .height import Height
from .matching import NEW, POSSIBLE, SAME, Candidate, Decision, Known, Look, decide

log = logging.getLogger(__name__)

DB_NAME = "people.db"
UNCLEAR, MIXED = "unclear", "mixed"
PICTURE_HEIGHT = 256

MIGRATIONS: list[list[str]] = [
    [
        # AUTOINCREMENT: the number of a forgotten person is not given to somebody else.
        """CREATE TABLE people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE COLLATE NOCASE,
            created_at REAL NOT NULL)""",
        # outcome: same, possible, new, unclear or mixed, as decided when the visit ended.
        # by_owner: the owner put it here. poor_light: dark or black-and-white.
        """CREATE TABLE visits (
            visit_id TEXT PRIMARY KEY,
            person_id INTEGER REFERENCES people(id) ON DELETE CASCADE,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL,
            outcome TEXT NOT NULL,
            basis TEXT NOT NULL DEFAULT '',
            score REAL,
            by_owner INTEGER NOT NULL DEFAULT 0,
            poor_light INTEGER NOT NULL DEFAULT 0,
            height_m REAL,
            height_error REAL,
            picture TEXT)""",
        "CREATE INDEX visits_person ON visits(person_id)",
        # kind: body or face. Vectors of different models can't be compared.
        """CREATE TABLE vectors (
            visit_id TEXT NOT NULL REFERENCES visits(visit_id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            model TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (visit_id, kind)) WITHOUT ROWID""",
        # Who a visit may also have been.
        """CREATE TABLE possible (
            visit_id TEXT NOT NULL REFERENCES visits(visit_id) ON DELETE CASCADE,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            basis TEXT NOT NULL,
            score REAL NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (visit_id, person_id)) WITHOUT ROWID""",
        # Visits in view at the same time, so of different people. The other visit may not
        # have ended yet, or had no clear picture, hence no references.
        """CREATE TABLE together (
            a TEXT NOT NULL, b TEXT NOT NULL, at REAL NOT NULL,
            PRIMARY KEY (a, b)) WITHOUT ROWID""",
        # The owner said that these two are different people (a < b).
        """CREATE TABLE different (
            a INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            b INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            PRIMARY KEY (a, b)) WITHOUT ROWID""",
    ],
    [
        # sure = 0: their boxes always overlapped, so it may be one person detected twice.
        "ALTER TABLE together ADD COLUMN sure INTEGER NOT NULL DEFAULT 1",
        # Tells a running yardwatch that the owner deleted the faces.
        "CREATE TABLE faces_deleted (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL)",
    ],
]


@dataclass(frozen=True)
class Person:
    id: int
    name: str | None = None

    @property
    def label(self) -> str:
        return f"{self.name} (person {self.id})" if self.name else f"person {self.id}"


@dataclass(frozen=True)
class Maybe:
    person: Person
    basis: str
    score: float
    note: str = ""


@dataclass(frozen=True)
class Link:
    """Who a visit belongs to, and why."""

    visit_id: str
    person: Person | None
    start: datetime
    end: datetime
    outcome: str
    basis: str = ""
    score: float | None = None
    by_owner: bool = False
    height: Height | None = None
    picture: Path | None = None
    maybe: tuple[Maybe, ...] = field(default=())

    def who(self) -> str:
        """For a table. Says so if the visit may be somebody else's."""
        maybe = " or ".join(m.person.label for m in self.maybe)
        if self.person is None:
            why = "may show two people" if self.outcome == MIXED else "no clear picture"
            return f"unknown ({why}{'; possibly ' + maybe if maybe else ''})"
        return self.person.label + (f" (possibly {maybe})" if maybe else "")

    def why(self) -> str:
        if self.by_owner:
            return "set by owner"
        if self.outcome == SAME:
            return f"matched by {self.basis} ({self.score:.2f})"
        if self.maybe:
            return "possible match only: " + "; ".join(
                f"{m.person.label} by {m.basis} ({m.score:.2f}{', ' + m.note if m.note else ''})" for m in self.maybe)
        if self.person is None:
            return "not compared"
        return "new, like nobody seen before"


@dataclass(frozen=True)
class SeenVisit:
    """A finished visit, ready to be matched. `body_model` and `face_model` name
    what made the vectors. `outcome` is set if it can't be one person."""

    visit_id: str
    start: float
    end: float
    look: Look = Look()
    body_model: str = ""
    face_model: str = ""
    picture: np.ndarray | None = None
    outcome: str | None = None  # UNCLEAR or MIXED
    parts: tuple[Look, ...] = ()  # of a MIXED visit


class PeopleStore:
    """The database of people. Use one instance per thread."""

    traces_left = False  # the last deletion waits in the -wal file for another program; prune() finishes it

    def __init__(self, folder: Path, create: bool = False) -> None:
        self.folder = Path(folder)
        self.path = self.folder / DB_NAME
        if create:
            if not self.folder.exists():
                self.folder.mkdir(parents=True)
                self.folder.chmod(0o700)  # only for this Mac user
        elif not self.path.exists():
            raise FileNotFoundError(f"nobody has been recorded yet ({self.path} does not exist)")
        self._db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.execute("PRAGMA secure_delete = ON")  # forgotten means overwritten
            self._db.execute("PRAGMA foreign_keys = OFF")
            self._migrate()
            self._db.execute("PRAGMA foreign_keys = ON")
            self._faces_deleted = self._last_faces_deleted()
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> "PeopleStore":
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
            raise RuntimeError(f"{self.path} was written by a newer yardwatch (schema {self.schema_version}, "
                               f"this version knows {len(MIGRATIONS)}). Update yardwatch to use it.")
        while self.schema_version < len(MIGRATIONS):
            with _Write(self._db):
                version = self.schema_version  # another process may have got here first
                if version < len(MIGRATIONS):
                    for statement in MIGRATIONS[version]:
                        self._db.execute(statement)
                    if self._db.execute("PRAGMA foreign_key_check").fetchall():
                        raise RuntimeError(f"schema step {version + 1} would break references")
                    self._db.execute(f"PRAGMA user_version = {version + 1}")

    # -- reading -------------------------------------------------------------

    def people(self) -> list[Person]:
        return [Person(*row) for row in self._db.execute("SELECT id, name FROM people ORDER BY id")]

    def find(self, who: str | int) -> Person | None:
        """By number, or by name in any case."""
        who = str(who).strip()
        where = "id = ?" if who.isdecimal() else "name = ?"
        row = self._db.execute(f"SELECT id, name FROM people WHERE {where}", (who,)).fetchone()
        return Person(*row) if row else None

    def links(self, visit_ids: Iterable[str]) -> dict[str, Link]:
        out = {}
        for visit_id in visit_ids:
            for link in self._links("v.visit_id = ?", (visit_id,)):
                out[visit_id] = link
        return out

    def visits_of(self, person_id: int) -> list[Link]:
        return self._links("v.person_id = ?", (person_id,))

    def possible_visits(self, person_id: int) -> list[Link]:
        """Visits that may be this person's: ones noted as possibly them, the other visits
        of the people those belong to, and visits of whoever this person may be."""
        return self._links(
            """v.person_id IS NOT ?1 AND (
                   v.visit_id IN (SELECT visit_id FROM possible WHERE person_id = ?1)
                OR v.person_id IN (SELECT o.person_id FROM possible p JOIN visits o USING (visit_id)
                                   WHERE p.person_id = ?1)
                OR v.person_id IN (SELECT p.person_id FROM possible p JOIN visits m USING (visit_id)
                                   WHERE m.person_id = ?1))""", (person_id,))

    def _links(self, where: str, params: tuple) -> list[Link]:
        maybe: dict[str, list[Maybe]] = {}
        for visit_id, id_, name, basis, score, note in self._db.execute(
            "SELECT p.visit_id, p.person_id, n.name, p.basis, p.score, p.note FROM possible p "
            f"JOIN people n ON n.id = p.person_id JOIN visits v ON v.visit_id = p.visit_id WHERE {where} "
            "ORDER BY p.score DESC", params,
        ):
            maybe.setdefault(visit_id, []).append(Maybe(Person(id_, name), basis, score, note))
        return [
            Link(visit_id, Person(person, name) if person is not None else None,
                 datetime.fromtimestamp(start).astimezone(), datetime.fromtimestamp(end).astimezone(),
                 outcome, basis, score, bool(owner), Height(height, error) if height is not None else None,
                 self.folder / picture if picture else None, tuple(maybe.get(visit_id, ())))
            for visit_id, person, name, start, end, outcome, basis, score, owner, height, error, picture
            in self._db.execute(
                "SELECT v.visit_id, v.person_id, n.name, v.started_at, v.ended_at, v.outcome, v.basis, v.score, "
                "v.by_owner, v.height_m, v.height_error, v.picture FROM visits v "
                f"LEFT JOIN people n ON n.id = v.person_id WHERE {where} ORDER BY v.started_at, v.visit_id", params,
            ).fetchall()
        ]

    def in_view_together(self, visits_a: Iterable[str], visits_b: Iterable[str]) -> tuple[str, str] | None:
        """A pair of visits, one of each, that were certainly in view at the same time."""
        others = set(visits_b)
        for a in visits_a:
            for pair in self._db.execute("SELECT a, b FROM together WHERE sure AND (a = ?1 OR b = ?1)", (a,)):
                other = pair[0] if pair[1] == a else pair[1]
                if other in others:
                    return a, other
        return None

    # -- what yardwatch adds -------------------------------------------------

    def add_together(self, pairs: Iterable[tuple[str, str]], at: float, sure: bool = True) -> None:
        """Pairs of visits in view at the same time. Not `sure`: it may be one person detected twice."""
        with _Write(self._db):
            self._db.executemany("INSERT INTO together (a, b, at, sure) VALUES (?, ?, ?, ?) "
                                 "ON CONFLICT (a, b) DO UPDATE SET sure = max(sure, excluded.sure)",
                                 [(*sorted(pair), at, int(sure)) for pair in pairs])

    def add(self, visit: SeenVisit) -> Link | None:
        """Match a finished visit and save it. None if it was saved before: whatever
        is known about it, maybe from the owner, stays."""
        picture = None
        try:
            # One transaction, so a person can't be merged or forgotten in between.
            with _Write(self._db):
                if self._db.execute("SELECT 1 FROM visits WHERE visit_id = ?", (visit.visit_id,)).fetchone():
                    return None  # its picture stays too
                if visit.outcome is None and visit.picture is not None:
                    picture = self._save_picture(visit)
                self._insert(visit, picture)
        except BaseException:
            if picture:
                (self.folder / picture).unlink(missing_ok=True)
            raise
        return self.links([visit.visit_id])[visit.visit_id]

    def _insert(self, visit: SeenVisit, picture: str | None) -> None:
        not_them, unsure = set(), set()
        for other, sure in self._db.execute(
            "SELECT v.person_id, t.sure FROM together t JOIN visits v ON v.visit_id = iif(t.a = ?1, t.b, t.a) "
            "WHERE (t.a = ?1 OR t.b = ?1) AND v.person_id IS NOT NULL", (visit.visit_id,)):
            (not_them if sure else unsure).add(other)
        known = self._known(visit.body_model, visit.face_model)
        look, person, basis, score = visit.look, None, "", None
        if look.face is not None and self._last_faces_deleted() != self._faces_deleted:
            look = replace(look, face=None)  # deleted while this yardwatch runs: no new ones until a restart
        if visit.outcome is None:
            decision = decide(look, visit.start, visit.end, known, not_them, unsure)
            maybe = decision.candidates if decision.outcome == POSSIBLE else ()
            outcome = decision.outcome
            if outcome == SAME:
                person, basis, score = (decision.candidates[0].person, decision.candidates[0].basis,
                                        decision.candidates[0].score)
            else:
                person = self._db.execute("INSERT INTO people (created_at) VALUES (?)", (visit.start,)).lastrowid
        else:
            outcome, best = visit.outcome, {}
            for part in visit.parts:
                for c in decide(part, visit.start, visit.end, known, not_them, unsure).candidates:
                    if c.person not in best or best[c.person].score < c.score:
                        best[c.person] = Candidate(c.person, POSSIBLE, c.basis, c.score, "for part of the visit")
            maybe = tuple(best.values())
        h = look.height
        self._db.execute(
            "INSERT INTO visits (visit_id, person_id, started_at, ended_at, outcome, basis, score, poor_light, "
            "height_m, height_error, picture) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (visit.visit_id, person, visit.start, visit.end, outcome, basis, score, int(look.poor_light),
             h.metres if h else None, h.error if h else None, picture))
        self._db.executemany("INSERT INTO possible VALUES (?, ?, ?, ?, ?)",
                             [(visit.visit_id, c.person, c.basis, c.score, c.note) for c in maybe])
        if visit.outcome is None:  # vectors of nobody in particular are of no use
            self._db.executemany("INSERT INTO vectors VALUES (?, ?, ?, ?)", [
                (visit.visit_id, kind, model, np.asarray(v, np.float32).tobytes())
                for kind, model, v in (("body", visit.body_model, look.body), ("face", visit.face_model, look.face))
                if v is not None])

    def _known(self, body_model: str, face_model: str) -> list[Known]:
        vectors: dict[str, dict[str, np.ndarray]] = {}
        for visit_id, kind, blob in self._db.execute(
            "SELECT visit_id, kind, vector FROM vectors WHERE (kind = 'body' AND model = ?) "
            "OR (kind = 'face' AND model = ?)", (body_model, face_model),
        ):
            vectors.setdefault(visit_id, {})[kind] = np.frombuffer(blob, np.float32)
        return [
            Known(person, Look(v.get("body"), v.get("face"), Height(height, error) if height is not None else None,
                               bool(poor)), start, end)
            for visit_id, person, start, end, poor, height, error in self._db.execute(
                "SELECT visit_id, person_id, started_at, ended_at, poor_light, height_m, height_error FROM visits "
                "WHERE person_id IS NOT NULL")
            if (v := vectors.get(visit_id, {})) or height is not None
        ]

    def _save_picture(self, visit: SeenVisit) -> str:
        name = f"pictures/{visit.visit_id}.jpg"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = visit.picture.shape[:2]
        scale = min(1.0, PICTURE_HEIGHT / h)
        small = cv2.resize(visit.picture, (max(round(w * scale), 1), max(round(h * scale), 1)),
                           interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError(f"could not write {path}")
        return name

    def prune(self, retention_days: float, now: float | None = None) -> int:
        """Delete visits older than that with their vectors and pictures, and
        people without any visit left, named or not. Also clears what is left of
        earlier deletions in the -wal file."""
        cutoff = (time.time() if now is None else now) - retention_days * 86400
        with _Write(self._db):
            gone = self._db.execute("DELETE FROM visits WHERE ended_at < ? RETURNING picture", (cutoff,)).fetchall()
            self._db.execute("DELETE FROM together WHERE at < ?", (cutoff,))
            self._drop_empty()
        for (picture,) in gone:
            self._unlink(picture)
        if not self._checkpoint():
            log.info("people.db is in use; the last traces of deleted data go at the next clean-up")
        return len(gone)

    # -- what the owner changes ----------------------------------------------

    def name(self, person_id: int, name: str | None) -> None:
        name = (name or "").strip() or None
        if name and (name.isdecimal() or not name.isprintable() or "|" in name):
            raise ValueError("a name can't be just a number, or contain | or line breaks")
        try:
            with _Write(self._db):
                self._db.execute("UPDATE people SET name = ? WHERE id = ?", (name, person_id))
        except sqlite3.IntegrityError:
            raise ValueError(f"somebody is already called {name}. To join them: yardwatch-people merge") from None

    def merge(self, person_id: int, into: int, force: bool = False) -> None:
        """Two people are one. The visits of the first go to the second."""
        if person_id == into:
            raise ValueError("that is the same person already")
        with _Write(self._db):
            self._refuse_together([v.visit_id for v in self.visits_of(person_id)], into, force)
            self._db.execute("UPDATE visits SET person_id = ?, by_owner = 1 WHERE person_id = ?", (into, person_id))
            self._db.execute("UPDATE OR IGNORE possible SET person_id = ? WHERE person_id = ?", (into, person_id))
            others = [r[0] for r in self._db.execute(
                "SELECT iif(a = ?1, b, a) FROM different WHERE ?1 IN (a, b)", (person_id,))]
            name = self._db.execute("SELECT name FROM people WHERE id = ?", (person_id,)).fetchone()[0]
            self._db.execute("DELETE FROM people WHERE id = ?", (person_id,))
            self._db.execute("UPDATE people SET name = ? WHERE id = ? AND name IS NULL", (name, into))
            self._set_different([(into, o) for o in others if o != into])
            self._tidy_possible()

    def different(self, a: int, b: int) -> None:
        """Two people are not one, whatever they look like: drops "possibly"."""
        if a == b:
            raise ValueError("that is one person; use `move` to take visits away from them")
        with _Write(self._db):
            self._set_different([(a, b)])
            self._tidy_possible()

    def move(self, visit_id: str, to: int | None, span: tuple[float, float] | None = None,
             force: bool = False) -> Person:
        """Give a visit to a person (None: somebody new). `span`: start and end,
        for a visit that was never compared. Who the other visits of the person it
        is taken from may be, is as open as before."""
        new = to is None
        with _Write(self._db):
            row = self._db.execute("SELECT person_id FROM visits WHERE visit_id = ?", (visit_id,)).fetchone()
            if row is None and span is None:
                raise ValueError(f"no visit {visit_id}")
            if to is None:
                started = self._db.execute("SELECT started_at FROM visits WHERE visit_id = ?", (visit_id,)).fetchone()
                to = self._db.execute("INSERT INTO people (created_at) VALUES (?)",
                                      (started or span)[:1]).lastrowid
            else:
                self._refuse_together([visit_id], to, force)
            if row is None:
                self._db.execute("INSERT INTO visits (visit_id, person_id, started_at, ended_at, outcome, by_owner) "
                                 "VALUES (?, ?, ?, ?, ?, 1)", (visit_id, to, *span, UNCLEAR))
            else:
                self._db.execute("UPDATE visits SET person_id = ?, by_owner = 1 WHERE visit_id = ?", (to, visit_id))
                if row[0] is not None and row[0] != to:
                    self._leave(visit_id, row[0], to, new)
                self._db.execute("DELETE FROM possible WHERE visit_id = ?", (visit_id,))
            self._tidy_possible()
            self._drop_empty()
            return Person(*self._db.execute("SELECT id, name FROM people WHERE id = ?", (to,)).fetchone())

    def forget(self, person_id: int, handled: Collection[str] | None = None) -> bool:
        """Delete a person with their vectors, pictures and links. `handled`: the visits
        whose other data (paths, thumbnails) is gone already. If the person has got
        another one since, nothing is deleted and this returns False. If a picture
        can't be deleted it raises OSError and the person stays, to try again."""
        with _Write(self._db):
            rows = self._db.execute("SELECT visit_id, picture FROM visits WHERE person_id = ?", (person_id,)).fetchall()
            if handled is not None and any(visit_id not in handled for visit_id, _ in rows):
                return False
            for _, picture in rows:
                self._unlink(picture)
            self._db.execute("DELETE FROM visits WHERE person_id = ?", (person_id,))
            self._db.executemany("DELETE FROM together WHERE a = ?1 OR b = ?1", [(v,) for v, _ in rows])
            self._db.execute("DELETE FROM people WHERE id = ?", (person_id,))
        self.traces_left = not self._checkpoint()
        return True

    def delete_faces(self) -> int:
        """Delete all face vectors, for when faces are turned off again. Stores that are
        open now, such as that of a running yardwatch, don't save new ones."""
        with _Write(self._db):
            count = self._db.execute("DELETE FROM vectors WHERE kind = 'face'").rowcount
            self._db.execute("INSERT INTO faces_deleted (at) VALUES (?)", (time.time(),))
        self.traces_left = not self._checkpoint()
        return count

    # -- helpers -------------------------------------------------------------

    def _refuse_together(self, visit_ids: list[str], person_id: int, force: bool) -> None:
        pair = None if force else self.in_view_together(
            visit_ids, [v.visit_id for v in self.visits_of(person_id) if v.visit_id not in visit_ids])
        if pair:
            raise ValueError(f"{pair[0]} and {pair[1]} were in view at the same time, so they are two people. "
                             "If the camera saw one person twice (a reflection), add --force")

    def _leave(self, visit_id: str, person: int, to: int, new: bool) -> None:
        """Before a visit of `person` goes to `to`: keeps "possibly" right for the others."""
        rest = self._db.execute("SELECT visit_id FROM visits WHERE person_id = ? AND visit_id != ? "
                                "ORDER BY started_at LIMIT 1", (person, visit_id)).fetchone()
        if rest is None:  # nobody is left there, so whoever may be `person` may be `to`
            self._db.execute("UPDATE OR IGNORE possible SET person_id = ? WHERE person_id = ?", (to, person))
            return
        self._db.execute("UPDATE OR IGNORE possible SET visit_id = ? WHERE visit_id = ?", (rest[0], visit_id))
        if new:
            # Somebody else than `person`, says the owner. Going to a known person doesn't
            # say that: the others may have to go there too.
            self._set_different([(person, to)])

    def _last_faces_deleted(self) -> int:
        return self._db.execute("SELECT ifnull(max(id), 0) FROM faces_deleted").fetchone()[0]

    def _set_different(self, pairs: list[tuple[int, int]]) -> None:
        self._db.executemany("INSERT OR IGNORE INTO different VALUES (?, ?)", [tuple(sorted(p)) for p in pairs])

    def _tidy_possible(self) -> None:
        """"Possibly X" is settled once the visit is X's, or the owner said it isn't X."""
        self._db.execute(
            "DELETE FROM possible WHERE EXISTS (SELECT 1 FROM visits v WHERE v.visit_id = possible.visit_id AND ("
            "v.person_id = possible.person_id OR EXISTS (SELECT 1 FROM different d WHERE "
            "d.a = min(v.person_id, possible.person_id) AND d.b = max(v.person_id, possible.person_id))))")

    def _drop_empty(self) -> None:
        self._db.execute("DELETE FROM people WHERE id NOT IN "
                         "(SELECT person_id FROM visits WHERE person_id IS NOT NULL)")

    def _unlink(self, picture: str | None) -> None:
        if picture:
            (self.folder / picture).unlink(missing_ok=True)

    def _checkpoint(self) -> bool:
        """Deleted rows would otherwise stay readable in the -wal file for a while.
        False if another program is reading."""
        return not self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]


class _Write:
    """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK on any error."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def __enter__(self) -> None:
        self.db.execute("BEGIN IMMEDIATE")

    def __exit__(self, exc_type, *_) -> None:
        self.db.execute("ROLLBACK" if exc_type else "COMMIT")
