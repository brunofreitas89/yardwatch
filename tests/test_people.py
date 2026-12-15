"""Recognising returning people: matching rules, the database, collecting pictures
in the loop, the command and the report. Uses a stand-in for the models that goes
by colour; how well the real ones do is in the README."""

import json
import logging
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from yardwatch import features, matching, people_tool, recognise, report
from yardwatch.config import PeopleConfig, load_config
from yardwatch.events import EventLog, WallClock
from yardwatch.floor import FloorPlane
from yardwatch.height import Height, measure
from yardwatch.matching import NEW, POSSIBLE, SAME, Known, Look, decide, split
from yardwatch.people import MIXED, UNCLEAR, PeopleStore, SeenVisit
from yardwatch.recognise import PeopleRecorder
from yardwatch.tracks import TrackStore, VisitPoints
from yardwatch.visits import VisitTracker

from conftest import ROOT, make_user_config

W, H = 1280, 720
HOUR = 3600.0
T0 = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0).astimezone()
NOON = T0.timestamp()


def vec(*parts):
    """A unit vector; give each person an axis of their own."""
    return features.unit(np.array([*parts, *[0.0] * (8 - len(parts))]))


def like(score, axis=0, other=7):
    """A vector that scores `score` against the axis."""
    v = np.zeros(8)
    v[axis], v[other] = score, np.sqrt(1 - score**2)
    return features.unit(v)


ANNA, BEN = vec(1), vec(0, 1)
SURE = (1 + matching.BODY_SAME) / 2
MAYBE = (matching.BODY_POSSIBLE + matching.BODY_SAME) / 2


def known(person, body=None, hours_ago=1.0, **look):
    return Known(person, Look(body, **look), -hours_ago * HOUR, -hours_ago * HOUR)


# -- matching ----------------------------------------------------------------


def test_three_outcomes():
    assert decide(Look(like(SURE)), 0, 0, [known(1, ANNA), known(2, BEN)]).outcome == SAME
    d = decide(Look(like(MAYBE)), 0, 0, [known(1, ANNA), known(2, BEN)])
    assert (d.outcome, [c.person for c in d.candidates]) == (POSSIBLE, [1])
    assert decide(Look(like(0.1)), 0, 0, [known(1, ANNA)]).outcome == NEW
    assert decide(Look(ANNA), 0, 0, []).outcome == NEW


def test_clothes_only_count_on_the_same_day():
    old = known(1, ANNA, hours_ago=matching.SAME_CLOTHES_HOURS + 1)
    assert decide(Look(ANNA), 0, 0, [old]).outcome == POSSIBLE
    assert decide(Look(ANNA), 0, 0, [old, known(1, ANNA)]).outcome == SAME


def test_two_people_who_look_alike_are_only_possible():
    d = decide(Look(ANNA), 0, 0, [known(1, ANNA), known(2, like(0.99))])
    assert d.outcome == POSSIBLE and {c.person for c in d.candidates} == {1, 2}


@pytest.mark.parametrize("mine, theirs", [
    ({"poor_light": True}, {}), ({}, {"poor_light": True}),
    ({"height": Height(1.60, 0.03)}, {"height": Height(1.90, 0.03)}),
])
def test_doubts_make_it_possible_at_most(mine, theirs):
    assert decide(Look(ANNA, **mine), 0, 0, [known(1, ANNA, **theirs)]).outcome == POSSIBLE


def test_an_uncertain_height_counts_as_much_as_a_certain_one():
    tall = known(1, ANNA, height=Height(1.95, 0.09))
    assert decide(Look(ANNA, height=Height(1.60, 0.09)), 0, 0, [tall]).outcome == POSSIBLE
    assert decide(Look(ANNA, height=Height(1.80, 0.09)), 0, 0, [tall]).outcome == SAME


def test_height_is_compared_with_every_visit_of_the_person():
    visits = [known(1, ANNA, height=Height(1.50, 0.03)), known(1, ANNA), known(1, None, height=Height(1.50, 0.03))]
    for some in (visits[:2], visits[1:]):
        d = decide(Look(ANNA, height=Height(1.95, 0.03)), 0, 0, some)
        assert d.outcome == POSSIBLE and d.candidates[0].note == "different height"
    face = vec(0, 0, 1)
    assert decide(Look(BEN, face, Height(1.95, 0.03)), 0, 0,
                  [known(1, ANNA, face=face, height=Height(1.50, 0.03))]).outcome == POSSIBLE


def test_seen_together_but_never_apart_is_possible_at_most():
    face = vec(0, 0, 1)
    for look, before in ((Look(ANNA), known(1, ANNA)), (Look(BEN, face), known(1, ANNA, face=face))):
        assert decide(look, 0, 0, [before]).outcome == SAME
        assert decide(look, 0, 0, [before], unsure={1}).outcome == POSSIBLE


def test_faces_outrank_clothes():
    face, other = vec(0, 0, 1), vec(0, 0, 0, 1)
    week_ago = known(1, ANNA, hours_ago=200, face=face)
    assert decide(Look(BEN, face), 0, 0, [week_ago]).outcome == SAME  # new clothes, same face
    assert decide(Look(ANNA, other), 0, 0, [known(1, ANNA, face=face)]).outcome == NEW  # same clothes, other face
    assert decide(Look(ANNA), 0, 0, [known(1, ANNA, face=face)]).outcome == SAME  # no face seen this time


def test_a_swap_inside_a_visit_is_found():
    assert split([ANNA, ANNA, ANNA, BEN, BEN]) == 3
    assert split([ANNA, ANNA, BEN, ANNA, ANNA]) is None  # one odd picture
    assert split([ANNA, BEN, BEN]) is None  # too few to say
    assert split([like(0.9)] * 8) is None


# -- height ------------------------------------------------------------------


def seen(x, y, z=0.0, tilt=20, f=920, up=3.0):
    """A pinhole camera `up` metres above the floor, looking down by `tilt` degrees."""
    x, y, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, z)))
    t = np.radians(tilt)
    depth, down = y * np.cos(t) + (up - z) * np.sin(t), (up - z) * np.cos(t) - y * np.sin(t)
    return np.c_[(W / 2 + f * x / depth) / (W - 1), (H / 2 + f * down / depth) / (H - 1)]


@pytest.mark.parametrize("tall", [1.5, 1.8])
@pytest.mark.parametrize("order", [1, -1])  # corners clicked clockwise or the other way
def test_height_from_the_floor_calibration(tall, order):
    corners = seen([-1.5, 1.5, 1.5, -1.5][::order], [5, 5, 9, 9][::order])
    x, y = np.linspace(-1, 1, 10), np.linspace(5, 9, 10)
    h = measure(FloorPlane(corners, 3, 4, W / H), np.c_[seen(x, y), seen(x, y, tall)[:, 1]])
    assert h.metres == pytest.approx(tall, abs=0.05) and h.error < 0.1


def test_no_height_without_enough_to_go_on():
    samples = np.c_[seen(np.zeros(10), 7), seen(np.zeros(10), 7, 1.8)[:, 1]]
    assert measure(None, samples) is None
    good = FloorPlane(seen([-1.5, 1.5, 1.5, -1.5], [5, 5, 9, 9]), 3, 4, W / H)
    assert measure(good, samples[:3]) is None
    above = FloorPlane([(0.3, 0.3), (0.6, 0.3), (0.6, 0.8), (0.3, 0.8)], 3, 3, W / H)  # no perspective
    assert measure(above, samples) is None


# -- the database ------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    with PeopleStore(tmp_path / "people", create=True) as s:
        yield s


def add(store, name, body=None, at=0.0, **kw):
    return store.add(SeenVisit(name, NOON + at * HOUR, NOON + at * HOUR + 60, Look(body), "m", "f",
                               np.full((300, 100, 3), 90, np.uint8), **kw))


def test_returning_person_keeps_their_number(store):
    first, second, third = add(store, "v1", ANNA), add(store, "v2", BEN, 1), add(store, "v3", like(SURE), 2)
    assert (first.outcome, second.outcome, third.outcome) == (NEW, NEW, SAME)
    assert first.person == third.person != second.person
    assert "matched by appearance" in third.why() and third.picture.exists()
    assert cv2.imread(str(third.picture)).shape[0] == 256


def test_a_possible_match_is_never_counted(store):
    add(store, "v1", ANNA)
    maybe = add(store, "v2", like(MAYBE), 1)
    assert maybe.person.id == 2 and maybe.maybe[0].person.id == 1 and "possibly person 1" in maybe.who()
    assert [v.visit_id for v in store.visits_of(1)] == ["v1"]
    assert [v.visit_id for v in store.possible_visits(1)] == ["v2"]
    assert [v.visit_id for v in store.possible_visits(2)] == ["v1"]


def test_people_in_view_together_are_different(store):
    add(store, "v1", ANNA)
    store.add_together([("v2", "v1")], NOON)  # v1 ended first, so it has a person already
    assert add(store, "v2", ANNA).person.id == 2
    with pytest.raises(ValueError, match="at the same time"):
        store.merge(2, 1)
    with pytest.raises(ValueError, match="at the same time"):
        store.move("v2", 1)
    store.merge(2, 1, force=True)
    assert len(store.visits_of(1)) == 2


def test_owner_corrections_last(store):
    add(store, "v1", ANNA)
    add(store, "v2", ANNA, 1)  # wrongly matched: it was somebody else
    moved = store.move("v2", None)
    assert moved.id == 2 and store.links(["v2"])["v2"].why() == "set by owner"
    assert add(store, "v2", ANNA) is None  # seeing the same visit again changes nothing
    again = store.links(["v2"])["v2"]
    assert again.person.id == 2 and again.picture.exists()
    # Both look like the next visitor now, so it isn't given to either.
    assert add(store, "v3", ANNA, 2).outcome == POSSIBLE


def test_merge_moves_visits_names_and_possibilities(store):
    add(store, "v1", ANNA)
    add(store, "v2", like(MAYBE), 1)
    store.name(2, "Anna")
    store.merge(2, 1)
    assert store.find("anna").id == 1 and store.find(2) is None
    assert len(store.visits_of(1)) == 2 and store.possible_visits(1) == []
    # What was learned counts: a look like the merged visit is now a sure match.
    assert add(store, "v3", like(MAYBE), 2).person.id == 1


def test_different_settles_a_possibility(store):
    add(store, "v1", ANNA)
    add(store, "v2", like(MAYBE), 1)
    store.different(1, 2)
    assert store.possible_visits(1) == [] and store.links(["v2"])["v2"].who() == "person 2"


def test_names(store):
    add(store, "v1", ANNA)
    add(store, "v2", BEN)
    store.name(1, "Anna")
    for bad in ("12", "a|b", "a\nb", "anna"):
        with pytest.raises(ValueError):
            store.name(2, bad)
    store.name(1, "")
    assert store.find("Anna") is None


def test_forget_leaves_no_trace_and_no_number_to_reuse(store):
    body, other = (features.unit(v) for v in np.random.default_rng(0).normal(size=(2, 256)))
    add(store, "v1", body)
    add(store, "v2", other)
    store.name(1, "Zebulon")
    picture = store.links(["v1"])["v1"].picture
    raw = lambda: b"".join(p.read_bytes() for p in store.folder.glob("people.db*"))  # noqa: E731
    assert body.tobytes()[:64] in raw() and b"Zebulon" in raw()
    assert store.forget(1) and not store.traces_left
    assert body.tobytes()[:64] not in raw() and b"Zebulon" not in raw() and not picture.exists()
    assert add(store, "v3", body, 1).person.id == 3
    store.forget(3)
    assert add(store, "v4", body, 1).person.id == 4


def test_retention_deletes_visits_pictures_and_empty_people(store):
    add(store, "v1", ANNA, at=-24 * 31)
    add(store, "v2", BEN)
    store.name(1, "Anna")
    old = store.links(["v1"])["v1"].picture
    assert store.prune(30, now=NOON + HOUR) == 1
    assert [p.id for p in store.people()] == [2] and not old.exists()


def test_visits_that_are_not_one_person(store):
    add(store, "v1", ANNA)
    assert add(store, "v2", outcome=UNCLEAR).who() == "unknown (no clear picture)"
    mixed = add(store, "v3", outcome=MIXED, parts=(Look(ANNA), Look(BEN)))
    assert mixed.person is None and "two people" in mixed.who() and "possibly person 1" in mixed.who()
    assert len(store.people()) == 1 and len(store.visits_of(1)) == 1
    assert store.move("v3", 1).id == 1 and store.links(["v3"])["v3"].who() == "person 1"


def test_database_of_a_newer_version_is_refused(store):
    store._db.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="newer"):
        PeopleStore(store.folder)


def test_delete_faces(store):
    store.add(SeenVisit("v1", NOON, NOON, Look(ANNA, BEN), "m", "f"))
    assert store.delete_faces() == 1 and store.delete_faces() == 0
    assert add(store, "v2", ANNA, 1).person.id == 1  # clothes still work


def test_vectors_of_another_model_are_not_compared(store):
    add(store, "v1", ANNA)
    assert store.add(SeenVisit("v2", NOON, NOON, Look(ANNA), "newer model")).outcome == NEW


def raw(folder):
    return b"".join(p.read_bytes() for p in folder.glob("*.db*"))


def test_traces_kept_by_a_reader_are_reported_and_cleared_later(store):
    body = features.unit(np.random.default_rng(0).normal(size=256))
    add(store, "v1", body)
    reader = sqlite3.connect(store.path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM visits").fetchall()
    store._db.execute("PRAGMA busy_timeout = 50")
    assert store.forget(1) and store.traces_left
    reader.execute("COMMIT")
    assert body.tobytes()[:64] in raw(store.folder)
    assert store.prune(30) == 0  # nothing old, but it finishes the job
    assert body.tobytes()[:64] not in raw(store.folder)
    reader.close()


@pytest.mark.parametrize("busy", [False, True])
def test_deleted_paths_leave_no_trace(tmp_path, busy):
    with TrackStore(tmp_path, create=True) as tracks:
        view = tracks.add_view("device:0", scene())
        tracks.add(view.id, [VisitPoints("v-secret", 1, NOON, [(NOON, 0.5, 0.5, True)])])
        reader = sqlite3.connect(tmp_path / "tracks.db", isolation_level=None)
        if busy:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM visits").fetchall()
            tracks._db.execute("PRAGMA busy_timeout = 50")
        assert tracks.delete(["v-secret"]) is not busy
        if busy:
            reader.execute("COMMIT")
            assert b"v-secret" in raw(tmp_path)
            tracks.prune(1e6)
        assert b"v-secret" not in raw(tmp_path)
        reader.close()


def test_forget_keeps_the_person_until_all_is_gone(store):
    add(store, "v1", ANNA)
    add(store, "v2", ANNA, 1)
    assert store.forget(1, {"v1"}) is False and len(store.visits_of(1)) == 2
    folder = store.folder / "pictures"
    folder.chmod(0o500)
    try:
        with pytest.raises(OSError):
            store.forget(1, {"v1", "v2"})
    finally:
        folder.chmod(0o700)
    assert len(store.visits_of(1)) == 2
    assert store.forget(1, {"v1", "v2"}) and store.find(1) is None and not list(folder.iterdir())


def test_moving_one_visit_leaves_the_others_possible(store):
    add(store, "v1", ANNA)
    add(store, "v2", like(MAYBE), 1)
    add(store, "v3", like(MAYBE), 2)
    assert [v.visit_id for v in store.possible_visits(1)] == ["v2", "v3"]
    store.move("v2", 1)
    assert [v.visit_id for v in store.possible_visits(1)] == ["v3"]
    assert store.links(["v3"])["v3"].who() == "person 2 (possibly person 1)"
    store.move("v3", 1)
    assert store.possible_visits(1) == [] and len(store.visits_of(1)) == 3


def test_moving_the_last_visit_takes_possibilities_along(store):
    add(store, "v1", BEN)
    add(store, "v2", ANNA)
    add(store, "v3", like(MAYBE), 1)
    store.move("v2", 1)
    assert [v.visit_id for v in store.possible_visits(1)] == ["v3"]


def test_moving_to_somebody_new_says_they_differ(store):
    add(store, "v1", ANNA)
    add(store, "v2", ANNA, 1)
    store.move("v2", None)  # person 2, so not person 1
    add(store, "v3", like(MAYBE), 2)  # person 3, possibly 1 or 2
    store.merge(3, 2)
    assert store.links(["v3"])["v3"].who() == "person 2" and store.possible_visits(1) == []


def test_height_of_a_visit_without_clear_pictures_counts_too(store):
    store.add(SeenVisit("v1", NOON, NOON, Look(height=Height(1.50, 0.03)), outcome=UNCLEAR))
    add(store, "v2", ANNA, 1)
    store.move("v1", 1)
    assert store.add(SeenVisit("v3", NOON, NOON, Look(ANNA, height=Height(1.95, 0.03)), "m")).outcome == POSSIBLE


def test_database_from_before_unsure_pairs_is_upgraded(tmp_path, monkeypatch):
    from yardwatch import people

    with monkeypatch.context() as m:
        m.setattr(people, "MIGRATIONS", people.MIGRATIONS[:1])
        m.setattr(PeopleStore, "_last_faces_deleted", lambda self: 0)
        with PeopleStore(tmp_path / "people", create=True) as s:
            s._db.execute("INSERT INTO together VALUES ('v1', 'v2', 0)")
    with PeopleStore(tmp_path / "people") as s:
        assert s.schema_version == 2 and s.in_view_together(["v1"], ["v2"])


# -- collecting in the main loop ---------------------------------------------


class ByColour:
    """Stands in for the model: people look alike if their colours do."""

    model = "colour"

    def __init__(self, folder=None):
        pass

    def __call__(self, crop):
        return features.unit(crop.reshape(-1, 3).mean(axis=0) - 85)


RED, GREEN, BLUE = (40, 40, 220), (40, 220, 40), (220, 40, 40)


def scene(*figures):
    """A frame with coloured figures: (x, colour)."""
    img = np.full((H, W, 3), 120, np.uint8)
    for x, colour in figures:
        img[200:500, x:x + 110] = colour
        img[200:260, x + 30:x + 80] = 230  # some contrast
    return img


class Loop:
    """Drives the visit tracker and the recorder like the main loop does."""

    def __init__(self, tmp_path, cfg=None, **kw):
        self.cfg = cfg or PeopleConfig(folder=tmp_path / "people")
        wall = WallClock(live=False, start=T0)
        self.visits = VisitTracker(EventLog(tmp_path / "events"), wall, thumbs_dir=lambda d: tmp_path / "thumbs")
        self.rec = PeopleRecorder(self.cfg, wall, tmp_path / "models", **kw)
        self.ts = 0.0

    def run(self, seconds, *people):
        """People: (track ID, x, colour)."""
        frame = scene(*[(x, c) for _, x, c in people])
        for _ in range(round(seconds * 10)):
            self.ts += 0.1
            d = sv.Detections(
                xyxy=np.array([[x, 200, x + 110, 500] for _, x, _ in people], float).reshape(-1, 4),
                class_id=np.zeros(len(people), int), confidence=np.full(len(people), 0.9),
                tracker_id=np.array([t for t, _, _ in people], int))
            self.visits.update(self.ts, d, [None] * len(d), np.zeros(len(d), bool), None)
            self.rec.update(self.ts, d, self.visits, frame)

    def links(self):
        with PeopleStore(self.cfg.folder) as s:
            ids = [r[0] for r in s._db.execute("SELECT visit_id FROM visits ORDER BY started_at, visit_id")]
            return list(s.links(ids).values())


@pytest.fixture
def colours(monkeypatch):
    monkeypatch.setattr(recognise, "BodyEncoder", ByColour)


def test_somebody_who_comes_back_is_recognised(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED))
    loop.run(8)
    loop.run(4, (2, 700, GREEN))
    loop.run(8)
    loop.run(4, (3, 500, RED))
    loop.rec.close()
    assert [(v.person.id, v.outcome) for v in loop.links()] == [(1, NEW), (2, NEW), (1, SAME)]


def test_two_alike_in_view_at_once_stay_two(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED), (2, 700, RED))
    loop.rec.close()
    assert sorted(v.person.id for v in loop.links()) == [1, 2]


def test_one_person_detected_twice_is_not_called_two(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(1, (1, 300, RED), (2, 310, RED))  # boxes on top of each other
    loop.run(4, (1, 300, RED))
    loop.run(8)
    loop.run(4, (3, 300, RED))
    loop.rec.close()
    with PeopleStore(loop.cfg.folder) as s:
        assert s._db.execute("SELECT count(*) FROM together WHERE sure").fetchone()[0] == 0
    assert loop.links()[-1].person.id == 1 and loop.links()[-1].outcome == SAME


@pytest.mark.parametrize("apart", [False, True])
def test_two_alike_behind_each_other_are_possible_at_most(tmp_path, colours, apart):
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED))
    if apart:
        loop.run(1, (1, 300, RED), (2, 500, RED))
    loop.run(6, (1, 300, RED), (2, 360, RED))  # the boxes share 45%
    loop.run(4, (2, 360, RED))
    loop.rec.close()
    first, second = loop.links()
    assert first.person != second.person
    assert (second.outcome, len(second.maybe)) == ((NEW, 0) if apart else (POSSIBLE, 1))
    with PeopleStore(loop.cfg.folder) as s:  # the owner can join them, unless they were seen apart
        if apart:
            with pytest.raises(ValueError, match="at the same time"):
                s.merge(2, 1)
        else:
            s.merge(2, 1)


def test_names_stay_out_of_the_log(tmp_path, colours, caplog):
    caplog.set_level(logging.INFO)
    with PeopleStore(tmp_path / "people", create=True) as s:
        add(s, "v1", ByColour()(np.full((9, 9, 3), RED, np.uint8)), at=-1)
        s._db.execute("UPDATE vectors SET model = 'colour'")
        s.name(1, "Zebulon")
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED))
    loop.rec.close()
    assert "person 1" in caplog.text and "Zebulon" not in caplog.text


def test_dark_pictures_make_a_match_possible_at_most(tmp_path, colours):
    dim = tuple(c // 4 for c in RED)
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, dim))
    loop.run(8)
    loop.run(4, (2, 300, dim))
    loop.rec.close()
    assert [v.outcome for v in loop.links()] == [NEW, POSSIBLE]
    assert "too dark" in loop.links()[1].why()


def test_pictures_of_covered_people_are_not_used(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED), (2, 380, BLUE))  # 27% of the box is somebody else
    assert [len(o.pictures) for o in loop.rec._open.values()] == [0, 0]
    loop.run(4, (1, 300, RED), (2, 600, BLUE))
    assert all(o.pictures for o in loop.rec._open.values())
    loop.rec.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_old_data_goes_even_when_switched_off(tmp_path, colours, enabled):
    cfg = PeopleConfig(folder=tmp_path / "people", enabled=enabled)
    with PeopleStore(cfg.folder, create=True) as s:
        add(s, "v1", ANNA, at=-24 * 90)
        add(s, "v2", BEN)
    loop = Loop(tmp_path, cfg)
    loop.run(1 if enabled else 4, (1, 300, RED))
    loop.rec.close()
    assert "v1" not in [v.visit_id for v in loop.links()]
    if not enabled:
        assert [v.visit_id for v in loop.links()] == ["v2"]


def test_deleted_faces_stay_away_while_yardwatch_runs(tmp_path, colours, monkeypatch):
    class Face(ByColour):
        model = "face"

    monkeypatch.setattr(recognise, "FaceEncoder", Face)
    cfg = PeopleConfig(folder=tmp_path / "people", faces=True)

    def faces():
        with PeopleStore(cfg.folder) as s:
            return s._db.execute("SELECT count(*) FROM vectors WHERE kind = 'face'").fetchone()[0]

    def visit(loop, track):
        loop.run(4, (track, 300, RED))
        loop.run(8)
        deadline = time.monotonic() + 10
        while len(loop.links()) < track and time.monotonic() < deadline:
            time.sleep(0.05)

    loop = Loop(tmp_path, cfg)
    visit(loop, 1)
    assert faces() == 1
    with PeopleStore(cfg.folder) as s:
        assert s.delete_faces() == 1
    visit(loop, 2)
    loop.rec.close()
    assert len(loop.links()) == 2 and faces() == 0
    later = Loop(tmp_path, cfg)  # after a restart the setting counts again
    later.ts = 60.0
    later.run(4, (3, 300, RED))
    later.rec.close()
    assert faces() == 1


def test_tracker_swap_is_not_given_to_anybody(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(4, (1, 300, RED))
    loop.run(4, (1, 300, BLUE))
    loop.rec.close()
    assert [(v.person, v.outcome) for v in loop.links()] == [(None, MIXED)]


def test_short_small_or_dark_visits_are_unclear(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(0.6, (1, 300, RED))
    loop.run(6)
    loop.run(4, (2, 300, (8, 8, 8)))
    loop.rec.close()
    assert {v.outcome for v in loop.links()} <= {UNCLEAR, NEW} and loop.links()[0].outcome == UNCLEAR
    assert recognise.usable(np.full((200, 80, 3), 10, np.uint8)) is False
    assert recognise.poor_light(cv2.cvtColor(scene((0, RED))[:, :, 0], cv2.COLOR_GRAY2BGR))


def test_long_visits_keep_a_few_pictures_spread_over_time(tmp_path, colours):
    loop = Loop(tmp_path)
    loop.run(120, (1, 300, RED))
    times = [t for t, _ in next(iter(loop.rec._open.values())).pictures]
    assert 4 <= len(times) <= recognise.MAX_PICTURES and times[0] < 1 and times[-1] > 80
    loop.rec.close()


def test_missing_model_changes_nothing_else(tmp_path, caplog):
    loop = Loop(tmp_path)  # conftest refuses the download
    loop.run(4, (1, 300, RED))
    loop.run(6)
    with caplog.at_level(logging.ERROR):
        loop.rec.close()
    assert loop.links() == [] and "not recognised" in caplog.text
    assert loop.visits.visit_count == 1


def test_slow_worker_never_holds_up_the_loop(tmp_path, monkeypatch, caplog):
    release = threading.Event()

    class Stuck(ByColour):
        def __call__(self, crop):
            release.wait(20)
            return super().__call__(crop)

    monkeypatch.setattr(recognise, "BodyEncoder", Stuck)
    monkeypatch.setattr(recognise, "MAX_WAITING", 2)
    loop = Loop(tmp_path)
    slowest = 0.0
    for track in range(1, 8):
        loop.run(3, (track, 300, RED))
        for _ in range(60):
            t0 = time.perf_counter()
            loop.run(0.1)
            slowest = max(slowest, time.perf_counter() - t0)
    assert slowest < 1 and "too busy" in caplog.text
    release.set()
    loop.rec.close()


def test_errors_stay_inside(tmp_path, monkeypatch, caplog):
    loop = Loop(tmp_path)
    monkeypatch.setattr(recognise, "foot_point", lambda *a: 1 / 0)
    loop.run(1, (1, 300, RED))
    assert caplog.text.count("collecting pictures of people failed") == 1
    loop.rec.close()


@pytest.mark.parametrize("off", [{"enabled": False}, {"test": True}])
def test_switched_off_or_walk_test_stores_nothing(tmp_path, colours, off):
    cfg = PeopleConfig(folder=tmp_path / "people", enabled=off.get("enabled", True))
    loop = Loop(tmp_path, cfg, test=off.get("test", False))
    loop.run(4, (1, 300, RED))
    loop.rec.close()
    assert not cfg.folder.exists()


def test_faces_are_only_used_when_turned_on(tmp_path, colours, monkeypatch):
    made = []

    class Face:
        model = "face"

        def __init__(self, folder):
            made.append(folder)

        def __call__(self, crop):
            return BEN

    monkeypatch.setattr(recognise, "FaceEncoder", Face)
    for faces in (False, True):
        loop = Loop(tmp_path / str(faces), PeopleConfig(folder=tmp_path / str(faces) / "people", faces=faces))
        loop.run(4, (1, 300, RED))
        loop.rec.close()
        with PeopleStore(loop.cfg.folder) as s:
            kinds = [r[0] for r in s._db.execute("SELECT kind FROM vectors ORDER BY kind")]
        assert kinds == (["body", "face"] if faces else ["body"])
    assert len(made) == 1


def test_height_is_stored_when_the_floor_is_calibrated(tmp_path, colours):
    corners = seen([-1.5, 1.5, 1.5, -1.5], [5, 5, 9, 9])
    with TrackStore(tmp_path / "movement", create=True) as tracks:
        view = tracks.add_view("device:0", scene())
        tracks.calibrate(view.id, corners, 3, 4)
        tracks.add(view.id, [VisitPoints(f"v{T0 + timedelta(seconds=0.1):%Y%m%d-%H%M%S}-1", 1, NOON,
                                         [(NOON, 0.5, 0.5, True)])])
    loop = Loop(tmp_path, movement=tmp_path / "movement")
    loop.run(4, (1, 585, RED))
    loop.rec.close()
    assert 0.9 < loop.links()[0].height.metres < 2.3


# -- downloads ---------------------------------------------------------------


def test_download_with_a_wrong_checksum_is_not_used(tmp_path, monkeypatch):
    monkeypatch.undo()  # the real fetch()
    good = features.ModelFile("m.onnx", "https://example.invalid/m", features.hashlib.sha256(b"weights").hexdigest())
    content = [b"tampered"]

    def curl(cmd, **kw):
        Path(cmd[cmd.index("--output") + 1]).write_bytes(content[0])
        return features.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(features.subprocess, "run", curl)
    with pytest.raises(OSError, match="checksum"):
        features.fetch(good, tmp_path)
    assert list(tmp_path.iterdir()) == []
    content[0] = b"weights"
    assert features.fetch(good, tmp_path).read_bytes() == b"weights"


def test_body_model_is_given_rgb():
    given = []

    class Session:
        def run(self, _, inputs):
            given.append(inputs["x"])
            return [np.ones((1, 4), np.float32)]

    encode = features.BodyEncoder.__new__(features.BodyEncoder)  # without loading the model
    encode._session, encode._input = Session(), "x"
    encode(np.full((50, 20, 3), (10, 20, 30), np.uint8))  # blue, green, red
    assert given[0].shape == (1, 3, 256, 128) and given[0][0, :, 0, 0].tolist() == [30, 20, 10]


@pytest.mark.skipif(not (ROOT / "models" / features.BODY.name).exists(), reason="model not downloaded")
def test_real_model_tells_people_apart(monkeypatch):
    from ultralytics.utils import ASSETS

    monkeypatch.undo()
    encode = features.BodyEncoder(ROOT / "models")
    bus = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    a, b = bus[395:905, 45:248], bus[400:880, 220:345]
    darker = np.clip(a * 0.8, 0, 255).astype(np.uint8)
    assert encode(a) @ encode(darker) > matching.BODY_SAME
    assert encode(a) @ encode(b) < matching.BODY_POSSIBLE


# -- command and report ------------------------------------------------------


@pytest.fixture
def site(tmp_path):
    """Today: Anna (person 1) twice, somebody who may be her, and an unclear visit."""
    path = make_user_config(tmp_path / "config.yaml")
    cfg = load_config(path)
    log = EventLog(cfg.events.folder)
    log.emit("run_start", T0, source="device:0")
    thumbs = cfg.recording.folder / "thumbs"
    thumbs.mkdir(parents=True)
    with PeopleStore(cfg.people.folder, create=True) as s, TrackStore(cfg.movement.folder, create=True) as tracks:
        view = tracks.add_view("device:0", scene())
        tracks.calibrate(view.id, [(0.2, 0.6), (0.4, 0.6), (0.4, 0.9), (0.2, 0.9)], 3, 3)
        tracks.saw_view(view.id, NOON, NOON + 9 * HOUR)
        for n, body in enumerate((ANNA, ANNA, like(MAYBE), None), 1):
            start = T0 + timedelta(hours=n)
            visit = f"v{start:%Y%m%d-%H%M%S}-{n}"
            (thumbs / f"{visit}.jpg").write_bytes(b"x")
            s.add(SeenVisit(visit, start.timestamp(), start.timestamp() + 30, Look(body, height=Height(1.74, 0.03)), "m", "",
                            scene()[:300, :100], None if body is not None else UNCLEAR))
            tracks.add(view.id, [VisitPoints(visit, n, start.timestamp(), [
                (start.timestamp() + i * 0.2, 0.2 + i * 0.01, 0.8, True) for i in range(21)])])  # 3 m
            log.emit("visit_end", start + timedelta(seconds=30), visit=visit, track=n,
                     start=start.isoformat(), end=(start + timedelta(seconds=30)).isoformat(), duration_s=30.0,
                     path=["yard"], area_seconds={"yard": 20.0}, alarm=n == 1,
                     thumbnail=str(thumbs / f"{visit}.jpg"), incidents=[])
            if n == 1:
                (tmp_path / "shot.jpg").write_bytes(b"x")
                log.emit("alarm_start", start, visits=[visit], people=1, snapshot=str(tmp_path / "shot.jpg"))
        s.name(1, "Anna")
    return path, cfg


def tool(site, capsys, *args):
    code = people_tool.main(["--config", str(site[0]), *args])
    out = capsys.readouterr()
    return code, out.out + out.err


def test_command_answers_the_owners_questions(site, capsys):
    code, out = tool(site, capsys)
    assert code == 0 and "Anna (person 1): 2 visits (and 1 that may be them)" in out
    assert "about 1.74 m tall" in out
    code, out = tool(site, capsys, "show", "anna")
    assert "Visits: 2, time in view 1m00s, visits with alarm 1, walked 6.0 m" in out and "Areas: yard 40s" in out
    certain, uncertain = out.split("Not certain, not counted above: 1 visit")
    assert "-3 " not in certain and "person 2 (possibly Anna (person 1))" in uncertain
    code, out = tool(site, capsys, "show", "anna", "--date", "2020-01-01")
    assert code == 0 and "Not recognised" in out
    assert tool(site, capsys, "show", "nobody")[0] == 1


def test_command_corrects_mistakes(site, capsys):
    visit = f"v{T0 + timedelta(hours=2):%Y%m%d-%H%M%S}-2"
    assert "now belongs to person 3" in tool(site, capsys, "move", visit, "new")[1]
    assert "is now part of Anna" in tool(site, capsys, "merge", "2", "anna")[1]
    assert "Visits: 2," in tool(site, capsys, "show", "1")[1]
    assert "noted as different" in tool(site, capsys, "different", "3", "1")[1]
    assert tool(site, capsys, "name", "3", "Anna")[0] == 1  # taken
    assert tool(site, capsys, "move", "v20200101-000000-1", "1")[0] == 1


def test_visit_that_was_never_compared_can_be_given_to_somebody(site, capsys):
    start = T0 + timedelta(hours=6)
    EventLog(site[1].events.folder).emit("visit_end", start, visit=f"v{start:%Y%m%d-%H%M%S}-9", start=start.isoformat(),
                                         end=start.isoformat(), duration_s=1.0)
    assert tool(site, capsys, "move", f"v{start:%Y%m%d-%H%M%S}-9", "Anna")[0] == 0
    assert "Visits: 3," in tool(site, capsys, "show", "Anna")[1]


def test_forget_command(site, capsys, monkeypatch):
    path, cfg = site
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert tool(site, capsys, "forget", "Anna")[0] == 1
    assert "Anna" in tool(site, capsys)[1]
    code, out = tool(site, capsys, "forget", "Anna", "--yes")
    assert code == 0 and "shot.jpg" in out and (path.parent / "shot.jpg").exists()  # listed, not deleted
    assert len(list((cfg.recording.folder / "thumbs").iterdir())) == 2
    assert len(list((cfg.people.folder / "pictures").iterdir())) == 1
    with TrackStore(cfg.movement.folder) as tracks:
        assert len(tracks.tracks(T0.date())) == 2
    assert "Anna" not in tool(site, capsys)[1]


def test_forget_includes_a_visit_added_during_the_question(site, capsys, monkeypatch):
    _, cfg = site
    start = T0 + timedelta(hours=8)
    visit = f"v{start:%Y%m%d-%H%M%S}-8"
    thumb = cfg.recording.folder / "thumbs" / f"{visit}.jpg"

    def answer(_):
        thumb.write_bytes(b"x")
        with PeopleStore(cfg.people.folder) as s, TrackStore(cfg.movement.folder) as tracks:
            link = s.add(SeenVisit(visit, start.timestamp(), start.timestamp() + 30, Look(ANNA), "m", "",
                                   scene()[:300, :100]))
            assert link.person.name == "Anna"
            tracks.add(1, [VisitPoints(visit, 8, start.timestamp(), [(start.timestamp(), 0.2, 0.8, True)])])
        EventLog(cfg.events.folder).emit("visit_end", start, visit=visit, start=start.isoformat(),
                                         end=start.isoformat(), duration_s=1.0, thumbnail=str(thumb))
        return "yes"

    monkeypatch.setattr("builtins.input", answer)
    code, out = tool(site, capsys, "forget", "Anna")
    assert code == 0 and "Deleted Anna (person 1), 3 visits" in out and not thumb.exists()
    with TrackStore(cfg.movement.folder) as tracks:
        assert tracks.track(visit) is None and len(tracks.tracks(T0.date())) == 2


def test_forget_looks_again_if_a_visit_arrives_while_deleting(site, capsys, monkeypatch):
    _, cfg = site
    start = T0 + timedelta(hours=8)
    visit = f"v{start:%Y%m%d-%H%M%S}-8"
    forget, calls = PeopleStore.forget, []

    def late(self, *args):
        if not calls:
            with TrackStore(cfg.movement.folder) as tracks:
                tracks.add(1, [VisitPoints(visit, 8, start.timestamp(), [(start.timestamp(), 0.2, 0.8, True)])])
            self.add(SeenVisit(visit, start.timestamp(), start.timestamp(), Look(ANNA), "m"))
        calls.append(args)
        return forget(self, *args)

    monkeypatch.setattr(PeopleStore, "forget", late)
    assert tool(site, capsys, "forget", "Anna", "--yes")[0] == 0 and len(calls) == 2
    with TrackStore(cfg.movement.folder) as tracks:
        assert tracks.track(visit) is None


def test_forget_can_be_repeated_after_a_problem(site, capsys, monkeypatch):
    _, cfg = site
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.05}))
    other = connect(cfg.movement.folder / "tracks.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    code, out = tool(site, capsys, "forget", "Anna", "--yes")
    other.execute("ROLLBACK")
    other.close()
    assert code == 1 and "Run the same command again" in out and "Deleted Anna" not in out
    pictures = cfg.people.folder / "pictures"
    pictures.chmod(0o500)
    try:
        code, out = tool(site, capsys, "forget", "Anna", "--yes")
    finally:
        pictures.chmod(0o700)
    assert code == 1 and "NOT completely deleted" in out and "Deleted Anna" not in out
    assert tool(site, capsys, "forget", "Anna", "--yes")[0] == 0
    assert len(list(pictures.iterdir())) == 1
    with TrackStore(cfg.movement.folder) as tracks:
        assert len(tracks.tracks(T0.date())) == 2


@pytest.mark.parametrize("folder, name", [("people", "people.db"), ("movement", "tracks.db")])
def test_command_says_if_traces_are_left(site, capsys, monkeypatch, folder, name):
    _, cfg = site
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.05}))
    reader = connect(getattr(cfg, folder).folder / name, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM visits").fetchall()
    code, out = tool(site, capsys, "forget", "Anna", "--yes")
    assert code == 1 and "NOT finished yet" in out
    if folder == "people":
        code, out = tool(site, capsys, "delete-faces")
        assert code == 1 and "NOT finished yet" in out
    reader.execute("COMMIT")
    reader.close()


def test_delete_faces_command_says_what_happens_next(site, capsys):
    code, out = tool(site, capsys, "delete-faces")
    assert code == 0 and "until it is restarted" in out and "still on" not in out
    site[0].write_text(site[0].read_text().replace("faces: false", "faces: true"))
    assert "still on in config.yaml" in tool(site, capsys, "delete-faces")[1]


def test_only_confirmed_heights_are_shown(site, capsys):
    with TrackStore(site[1].movement.folder) as tracks:
        tracks._db.execute("DELETE FROM sightings")
    code, out = tool(site, capsys)
    assert code == 0 and "Anna" in out and "m tall" not in out


def test_show_and_report_agree_about_a_visit_past_midnight(site, capsys):
    path, cfg = site
    end = T0.replace(hour=0, minute=2)
    start = end - timedelta(minutes=3)
    visit = f"v{start:%Y%m%d-%H%M%S}-7"
    with PeopleStore(cfg.people.folder) as s, TrackStore(cfg.movement.folder) as tracks:
        s.add(SeenVisit(visit, start.timestamp(), end.timestamp(), Look(BEN), "m"))
        s.move(visit, 1)
        tracks.saw_view(1, start.timestamp(), end.timestamp())
        tracks.add(1, [VisitPoints(visit, 7, start.timestamp(), [
            (start.timestamp() + i * 0.2, 0.2 + i * 0.01, 0.8, True) for i in range(21)])])
    EventLog(cfg.events.folder).emit("visit_end", end, visit=visit, start=start.isoformat(), end=end.isoformat(),
                                     duration_s=180.0, alarm=True)
    assert "Not recognised" in tool(site, capsys, "show", "Anna", "--date", f"{start:%Y-%m-%d}")[1]
    out = tool(site, capsys, "show", "Anna", "--date", f"{end:%Y-%m-%d}")[1]
    assert "Visits: 3, time in view 4m00s, visits with alarm 2, walked 9.0 m" in out
    for day, expected in ((start, None), (end, ["3", "4m00s", "2", "9.0 m"])):
        report.main(["--config", str(path), "--date", f"{day:%Y-%m-%d}"])
        row = next((x for x in capsys.readouterr().out.splitlines() if x.startswith("| Anna")), None)
        cells = [c.strip() for c in row.strip("|").split("|")] if row else None
        assert (cells and [cells[i] for i in (1, 4, 6, 7)]) == expected


def test_forget_with_clips(site, capsys):
    assert tool(site, capsys, "forget", "Anna", "--yes", "--clips")[0] == 0
    assert not (site[0].parent / "shot.jpg").exists()


def test_report_names_people_and_keeps_doubts_apart(site, capsys):
    assert report.main(["--config", str(site[0]), "--date", f"{T0:%Y-%m-%d}"]) == 0
    out = capsys.readouterr().out
    assert "Do not count such a visit" in out
    row = next(line for line in out.splitlines() if line.startswith("| Anna"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "2" and cells[4] == "1m00s" and cells[6] == "1" and cells[7] == "6.0 m" and "-3 at" in cells[8]
    assert "| person 2 (possibly Anna (person 1)) | possible match only" in out
    assert "| unknown (no clear picture) | not compared |" in out
    header = next(line for line in out.splitlines() if line.startswith("| Start | Visit"))
    rows = [line for line in out.splitlines() if "| v20" in line and "yard" in line and line[2:4].isdigit()]
    assert {line.count("|") for line in rows} == {header.count("|")}


def test_report_without_people_is_as_before(site, capsys):
    site[1].people.folder.rename(site[1].people.folder.with_name("gone"))
    report.main(["--config", str(site[0]), "--date", f"{T0:%Y-%m-%d}"])
    out = capsys.readouterr().out
    assert "Person" not in out and "### People" not in out


def test_old_configs_load_with_people_defaults(tmp_path):
    path = make_user_config(tmp_path / "config.yaml")
    path.write_text(path.read_text().split("\npeople:")[0])
    cfg = load_config(path)
    assert cfg.people.enabled and not cfg.people.faces and cfg.people.folder == tmp_path.resolve() / "people"


# -- everything together -----------------------------------------------------


def test_run_on_video_recognises_a_second_visit(tmp_path, colours, monkeypatch):
    """One cut-out person walks by twice, 8 seconds apart."""
    from ultralytics.utils import ASSETS

    from yardwatch.app import run

    bus = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    person = cv2.resize(bus[395:905, 45:248], None, fx=0.8, fy=0.8)
    ph, pw = person.shape[:2]
    video = tmp_path / "walk.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(200):
        img = np.full((H, W, 3), 110, np.uint8)
        for first in (5, 130):
            if first <= i < first + 50:
                x = 200 + (i - first) * 12
                img[200:200 + ph, x:x + pw] = person
        vw.write(img)
    vw.release()
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.source = str(video)
    cfg.model.inference_every_n_frames = 1
    assert run(cfg, show=False, mute=True, stop=threading.Event(), no_record=True, walk_test=True) == 0
    assert not cfg.people.folder.exists()
    time.sleep(1)
    assert run(cfg, show=False, mute=True, stop=threading.Event(), no_record=True) == 0
    with PeopleStore(cfg.people.folder) as s:
        assert [len(s.visits_of(p.id)) for p in s.people()] == [2]


def test_the_siren_stops_before_people_are_closed(tmp_path, monkeypatch):
    """Closing can wait for a slow worker; the siren must not sound on meanwhile."""
    from yardwatch import alarm, app, detector

    closed = []

    class Siren(alarm.LogAlarm):
        def close(self):
            closed.append("siren")

    class Nobody:
        def __init__(self, *args):
            pass

        def detect(self, image):
            return sv.Detections.empty()

    close = PeopleRecorder.close
    monkeypatch.setattr(app, "build_alarm", lambda *args: Siren())
    monkeypatch.setattr(detector, "PersonDetector", Nobody)
    monkeypatch.setattr(PeopleRecorder, "close", lambda self: (closed.append("people"), close(self)))
    video = tmp_path / "empty.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for _ in range(5):
        vw.write(scene())
    vw.release()
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.source = str(video)
    assert app.run(cfg, show=False, mute=True, stop=threading.Event(), no_record=True) == 0
    assert closed == ["siren", "people"]
