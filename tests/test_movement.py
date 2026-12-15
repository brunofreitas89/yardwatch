"""Movement: floor geometry and distances, the track database, recording, the
calibration window and the map command. No camera and no GUI needed."""

import csv
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from yardwatch import calibrate, movement, movement_map, report, tracks
from yardwatch.config import MovementConfig, load_config
from yardwatch.events import EventLog, WallClock
from yardwatch.floor import Distance, FloorPlane, foot_point, total, walked
from yardwatch.movement import MovementRecorder, resolve_view, view_shift
from yardwatch.tracks import TrackStore, VisitPoints
from yardwatch.views import look_at, shift_between
from yardwatch.visits import VisitTracker

from conftest import EXAMPLE, make_user_config

W, H = 1280, 720
DAY = date(2026, 12, 14)
T0 = datetime(2026, 12, 14, 14, 0, 0).astimezone()


def seen(x, y):
    """Where a pinhole camera 3 m up, tilted 20 degrees down, shows floor spots
    x metres to the right and y metres ahead (normalized)."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    tilt, f = np.radians(20), 920
    depth = y * np.cos(tilt) + 3 * np.sin(tilt)
    down = 3 * np.cos(tilt) - y * np.sin(tilt)
    return np.c_[(W / 2 + f * x / depth) / (W - 1), (H / 2 + f * down / depth) / (H - 1)]


RECT = seen([-1.5, 1.5, 1.5, -1.5], [5, 5, 9, 9])  # a 3 x 4 m rectangle on that floor
PLANE = FloorPlane(RECT, 3, 4, W / H)


def jitter(n, pixels, seed=0):
    """Box noise: each error partly carries over to the next check, as it does in practice."""
    e = np.random.default_rng(seed).normal(size=(n, 2)) * pixels * 0.6
    for i in range(1, n):
        e[i] += 0.8 * e[i - 1]
    return e / [W - 1, H - 1]


def metres_of(xy, dt=0.2, visible=None, plane=PLANE):
    t = np.arange(len(xy)) * dt
    return walked(t, xy, np.ones(len(xy), bool) if visible is None else visible, plane)


def scene(seed=1, shape=(H, W)):
    """A textured picture that stands in for a camera view."""
    rng = np.random.default_rng(seed)
    img = np.full((shape[0] + 200, shape[1] + 200, 3), 120, np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, shape[1] + 200), rng.integers(0, shape[0] + 200)
        w, h = rng.integers(8, 90, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), rng.integers(0, 255, 3).tolist(), -1)
    return img


def crop(img, dx=0, dy=0):
    return img[100 + dy:100 + dy + H, 100 + dx:100 + dx + W].copy()


def at_night(img, seed=0, light=0.12):
    """Dark, with less contrast in the shadows, and noisy."""
    noise = np.random.default_rng(seed).normal(0, 5, img.shape)
    return np.clip((img / 255.0) ** 2.2 * light * 255 + noise, 0, 255).astype(np.uint8)


# -- geometry and distance ---------------------------------------------------


def test_plane_gives_metres_and_back():
    metres, _ = PLANE.project(seen([0, -1.5, 1.5], [7, 5, 12]))
    assert metres == pytest.approx(np.array([[1.5, 2], [0, 0], [3, 7]]), abs=1e-4)
    assert PLANE.to_frame(metres) == pytest.approx(seen([0, -1.5, 1.5], [7, 5, 12]), abs=1e-5)


def test_far_spots_horizon_and_sky_are_unknown():
    metres, _ = PLANE.project([*seen([0, 0], [40, 500]), [0.5, 0.05], [0.5, 0.0]])
    assert np.isnan(metres).all()
    # Near the camera's level but measurable in pixels alone: too far from the rectangle.
    small = FloorPlane(seen([-0.5, 0.5, 0.5, -0.5], [5, 5, 6, 6]), 1, 1, W / H)
    assert np.isnan(small.project(seen(0, 9))[0]).all()
    assert not np.isnan(small.project(seen(0, 7.5))[0]).any()


@pytest.mark.parametrize("corners", [
    [(0.2, 0.2), (0.8, 0.8), (0.8, 0.2), (0.2, 0.8)],  # crossed
    [(0.1, 0.5), (0.4, 0.5), (0.6, 0.5), (0.9, 0.5)],  # in a line
    [(0.5, 0.5), (0.5, 0.5), (0.6, 0.6), (0.4, 0.6)],  # two on one spot
])
def test_unusable_rectangles_are_refused(corners):
    with pytest.raises(ValueError):
        FloorPlane(corners, 3, 4, W / H)


@pytest.mark.parametrize("y", [5, 8, 12])
@pytest.mark.parametrize("pixels", [1, 2, 4])
def test_standing_still_for_ten_minutes_is_not_walking(y, pixels):
    xy = np.repeat(seen(0, y), 3000, axis=0) + jitter(3000, pixels)
    t = np.arange(3000) * 0.2
    raw = np.linalg.norm(np.diff(PLANE.project(xy)[0], axis=0), axis=1).sum()
    assert raw > 20  # what adding up every wobble would report
    d = walked(t, xy, np.ones(3000, bool), PLANE)
    assert d.metres < 1 and d.complete


@pytest.mark.parametrize("pixels", [0, 2, 4])
@pytest.mark.parametrize("start, end", [((-2, 7), (4, 7)), ((0, 4.5), (0, 12.5)), ((-2, 5), (2, 11))])
def test_walk_of_known_length(pixels, start, end):
    length = np.hypot(end[0] - start[0], end[1] - start[1])
    s = np.arange(0, length + 1e-9, 1.3 * 0.2) / length  # 1.3 m/s
    s = np.append(s, 1.0)
    xy = seen(start[0] + s * (end[0] - start[0]), start[1] + s * (end[1] - start[1]))
    d = metres_of(xy + jitter(len(xy), pixels))
    assert d.metres == pytest.approx(length, rel=0.12) and d.complete


@pytest.mark.parametrize("leg, low", [(2, 0.85), (3, 0.9), (5, 0.94)])
@pytest.mark.parametrize("pixels", [1, 4])
def test_pacing_up_and_down(leg, low, pixels):
    one = np.linspace(-leg / 2, leg / 2, round(leg / 1.3 * 5))
    x = np.concatenate([one, one[::-1]] * 10)
    d = metres_of(seen(x, 7) + jitter(len(x), pixels))
    assert low * 20 * leg < d.metres < 1.02 * 20 * leg


def test_walking_in_a_circle():
    a = np.arange(0, 6 * np.pi, 1.3 * 0.2 / 2)
    d = metres_of(seen(2 * np.sin(a), 8 + 2 * np.cos(a)) + jitter(len(a), 2))
    assert d.metres == pytest.approx(12 * np.pi, rel=0.1)


def test_walk_stand_walk():
    x = np.concatenate([np.linspace(-2, 0, 11), np.zeros(600), np.linspace(0, 2, 11)])
    d = metres_of(seen(x, 7) + jitter(len(x), 2))
    assert d.metres == pytest.approx(4, abs=0.6)


def test_uncalibrated_is_unknown_and_partial_is_a_minimum():
    d = metres_of(seen(np.linspace(-2, 2, 20), 7), plane=None)
    assert d.metres is None and d.describe() == "unknown"
    away = metres_of(seen(0, np.linspace(5, 45, 150)))  # walks out of measuring range
    assert 9 < away.metres < 18
    assert not away.complete and away.describe().startswith("at least ")
    far = metres_of(seen(0, np.linspace(30, 45, 50)))
    assert far.metres is None and far.describe() == "unknown"


@pytest.mark.parametrize("stand", [60, 600, 3600])
def test_standing_around_does_not_hide_an_unmeasured_walk(stand):
    still, away = np.repeat(seen(0, 6), stand * 5, axis=0), seen(0, np.linspace(6, 60, 208))
    d = metres_of(np.r_[still, away, away[::-1]])  # 108 m, most of it out of range
    assert d.status == "partial" and d.describe().startswith("at least")
    assert metres_of(still).status == "complete"


def test_short_gaps_are_fine_but_a_detour_out_of_sight_is_partial():
    x = np.linspace(-2, 2, 40)
    visible = np.ones(40, bool)
    visible[:3] = visible[-3:] = visible[20:24] = False  # half out of frame walking in and out, a glitch
    assert metres_of(seen(x, 7), visible=visible).status == "complete"
    visible[10:26] = False
    assert metres_of(seen(x, 7), visible=visible).status == "partial"
    t = np.arange(40) * 0.2
    t[20:] += 4  # not detected for 4 s...
    assert walked(t, seen(x * 0, 7), np.ones(40, bool), PLANE).status == "complete"  # ...on one spot
    assert walked(t, seen(x + (x > 0), 7), np.ones(40, bool), PLANE).status == "partial"


def test_jump_to_another_person_is_not_distance():
    xy = np.r_[np.repeat(seen(-2, 6), 50, 0), np.repeat(seen(3, 10), 50, 0)]
    assert metres_of(xy).metres == pytest.approx(0, abs=0.01) and metres_of(xy).partial
    glitch = np.repeat(seen(0, 7), 50, axis=0)
    glitch[25] = seen(3, 11)[0]
    assert metres_of(glitch).metres == pytest.approx(0, abs=0.01) and metres_of(glitch).complete


def test_hidden_feet_do_not_count():
    xy = np.repeat(seen(0, 7), 60, axis=0)
    xy[20:40] = [0.5, 1.0]  # box cut off at the bottom of the frame
    visible = np.ones(60, bool)
    visible[20:40] = False
    d = metres_of(xy, visible=visible)
    assert d.metres == pytest.approx(0, abs=0.01) and d.coverage == pytest.approx(2 / 3)


def test_foot_point_at_the_frame_edges():
    x, y, ok = foot_point([600, 200, 700, 500], (W, H))
    assert (x, y, ok) == (pytest.approx(650 / 1279), pytest.approx(500 / 719), True)
    assert foot_point([600, 200, 700, 719.5], (W, H))[2] is False  # feet below the picture
    assert foot_point([0, 200, 60, 500], (W, H))[2] is False  # half out on the left
    assert foot_point([1200, 200, 1280, 500], (W, H))[2] is False
    assert foot_point([600, 0, 700, 500], (W, H))[2] is True  # head cut off: feet are fine


def test_totals():
    a, b, unknown = Distance(10, 1, 50), Distance(5, 1, 50), Distance(None, 0, 50, "x")
    assert total([a, b]).metres == 15 and total([a, b]).complete
    assert total([a, unknown]).describe() == "at least 10 m"
    assert total([unknown]).metres is None and total([]).metres is None
    # One short partial visit next to a long complete one.
    assert total([Distance(10, 1, 5000), Distance(3, 0.4, 20, partial=True)]).status == "partial"
    doubt = total([a, Distance(5, confirmed=False)])
    assert doubt.status == "unconfirmed" and doubt.describe() == "15 m (unconfirmed)"


# -- database ----------------------------------------------------------------


def walk(visit="v20261214-140000-1", start=T0, n=30, track=1, y=7.0):
    t = start.timestamp()
    xy = seen(np.linspace(-2, 2, n), y)
    return VisitPoints(visit, track, t, [(t + i * 0.2, float(a), float(b), True) for i, (a, b) in enumerate(xy)])


@pytest.fixture
def store(tmp_path):
    with TrackStore(tmp_path / "movement", create=True) as s:
        yield s


def test_store_round_trip_by_day_and_visit(store):
    view = store.add_view("device:0", crop(scene()))
    v = walk()
    store.add(view.id, [VisitPoints(v.visit_id, 1, v.started_at, v.points[:10])])
    store.add(view.id, [VisitPoints(v.visit_id, 1, v.started_at, v.points[10:])])  # next flush, same visit
    store.add(view.id, [walk("next-day", T0 + timedelta(days=1))])
    store.add(view.id, [walk("test", T0)], test=True)
    (track,) = store.tracks(DAY)
    assert track.visit_id == v.visit_id and track.start == T0 and len(track.t) == 30
    assert track.end - track.start == timedelta(seconds=5.8)
    assert track.xy[0] == pytest.approx(v.points[0][1:3], abs=1e-5)
    assert [t.visit_id for t in store.tracks(DAY, DAY + timedelta(days=1))] == [v.visit_id, "next-day"]
    assert {t.visit_id for t in store.tracks(DAY, include_test=True)} == {v.visit_id, "test"}
    assert store.track("nobody") is None


def test_calibration_applies_to_earlier_tracks_of_the_same_view_only(store):
    a, b = store.add_view("device:0", crop(scene())), store.add_view("device:0", crop(scene(2)))
    store.add(a.id, [walk("a")])
    store.add(b.id, [walk("b")])
    assert store.distance("a").metres is None
    store.calibrate(a.id, RECT, 30, 40)  # a mistake, corrected by the next one
    store.calibrate(a.id, RECT, 3, 4)
    assert store.distance("a").metres == pytest.approx(4, abs=0.3)
    assert store.distance("b").metres is None and store.distance("nobody").metres is None
    assert store.total_distance(["a", "b"]).describe().startswith("at least")
    assert store.track("a").metres()[0] == pytest.approx([-0.5, 2], abs=0.01)
    with pytest.raises(ValueError):
        store.calibrate(a.id, RECT[[0, 2, 1, 3]], 3, 4)


def test_retention_removes_tracks_and_unused_views(store):
    now = T0.timestamp()
    old = store.add_view("device:0", crop(scene()), now=now - 50 * 86400)
    current = store.add_view("device:0", crop(scene(2)), now=now - 45 * 86400)
    store.calibrate(old.id, RECT, 3, 4)
    store.add(old.id, [walk("old", T0 - timedelta(days=40))])
    store.add(current.id, [walk("new", T0 - timedelta(days=1))])
    assert store.prune(30, now=now) == 1
    assert [v.id for v in store.views()] == [current.id]
    assert not old.background.exists() and current.background.exists()
    db = sqlite3.connect(store.path)
    assert db.execute("SELECT count(*), count(DISTINCT visit) FROM points").fetchone() == (30, 1)
    assert db.execute("SELECT count(*) FROM calibrations").fetchone() == (0,)
    db.close()


def test_migrations_upgrade_an_existing_database(tmp_path, monkeypatch):
    with TrackStore(tmp_path, create=True) as s:
        s.add(s.add_view("x", crop(scene())).id, [walk()])
        assert s.schema_version == 1
    step = ["CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)",
            "ALTER TABLE visits ADD COLUMN person_id INTEGER REFERENCES people(id)"]
    # A step that fails half way leaves the old version intact.
    monkeypatch.setattr(tracks, "MIGRATIONS", [*tracks.MIGRATIONS, [step[0], "NOT SQL"]])
    with pytest.raises(sqlite3.OperationalError):
        TrackStore(tmp_path)
    monkeypatch.setattr(tracks, "MIGRATIONS", [tracks.MIGRATIONS[0], step])
    with TrackStore(tmp_path) as s:
        assert s.schema_version == 2 and len(s.tracks(DAY)) == 1
    monkeypatch.setattr(tracks, "MIGRATIONS", tracks.MIGRATIONS[:1])
    with pytest.raises(RuntimeError, match="newer yardwatch"):
        TrackStore(tmp_path)


def test_migration_can_rebuild_the_visits_table(tmp_path, monkeypatch):
    with TrackStore(tmp_path, create=True) as s:
        view = s.add_view("x", crop(scene()))
        s.calibrate(view.id, RECT, 3, 4)
        s.add(view.id, [walk()])
    rebuild = ["CREATE TABLE visits_new (id INTEGER PRIMARY KEY, visit_id TEXT NOT NULL UNIQUE, "
               "view_id INTEGER NOT NULL REFERENCES views(id), track_id INTEGER NOT NULL, started_at REAL NOT NULL, "
               "ended_at REAL NOT NULL, test INTEGER NOT NULL, run TEXT NOT NULL, shared_id INTEGER NOT NULL DEFAULT 0, "
               "person TEXT)",
               "INSERT INTO visits_new SELECT *, NULL FROM visits", "DROP TABLE visits",
               "ALTER TABLE visits_new RENAME TO visits"]
    monkeypatch.setattr(tracks, "MIGRATIONS", [*tracks.MIGRATIONS, rebuild])
    with TrackStore(tmp_path) as s:
        (track,) = s.tracks(DAY)
        assert len(track.t) == 30 and track.distance().complete
        s.prune(30, now=(T0 + timedelta(days=90)).timestamp())  # references work again afterwards
        assert s._db.execute("SELECT count(*) FROM points").fetchone() == (0,)
        s.add(view.id, [walk()])
    # A step that loses rows others refer to is refused as a whole.
    monkeypatch.setattr(tracks, "MIGRATIONS", [*tracks.MIGRATIONS, ["DELETE FROM visits"]])
    with pytest.raises(RuntimeError, match="break references"):
        TrackStore(tmp_path)
    monkeypatch.setattr(tracks, "MIGRATIONS", tracks.MIGRATIONS[:-1])
    with TrackStore(tmp_path) as s:
        assert len(s.tracks(DAY)) == 1


def test_two_runs_with_the_same_visit_id_are_not_mixed(store):
    a, b = store.add_view("device:0", crop(scene())), store.add_view("file:x", crop(scene(2)))
    store.calibrate(a.id, RECT, 3, 4)
    assert store.add(a.id, [walk("same", n=20)], run="one") == []
    assert store.add(b.id, [walk("same", n=30, y=9)], test=True, run="two") == ["same"]
    assert store.add(a.id, [walk("same", n=25)], run="one") == []  # the first run carries on
    track = store.track("same")
    assert len(track.t) == 25 and track.view.id == a.id and not track.test and track.shared_id
    d = store.distance("same")
    assert d.status == "unknown" and "two runs" in d.reason


def test_pruning_spares_views_in_use_or_borrowed_from(store):
    now = time.time()
    used = store.add_view("d", crop(scene()), now=now - 9 * 86400)
    night = store.add_view("d", crop(scene(2)), now=now - 9 * 86400, assumed_view=used.id)
    store.add_view("d", crop(scene(3)), now=now)
    store.prune(1, now=now, keep_views=[night.id])
    assert {used.id, night.id} <= {v.id for v in store.views()}
    store.add(night.id, [walk()])


def test_reading_does_not_create_a_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        TrackStore(tmp_path / "movement")
    assert not (tmp_path / "movement").exists()


# -- camera views ------------------------------------------------------------


def test_view_shift_same_moved_and_unsure():
    big = scene()
    here = crop(big)
    darker = cv2.convertScaleAbs(here, alpha=0.6, beta=10)
    person = here.copy()
    cv2.rectangle(person, (500, 200), (700, 700), (30, 30, 30), -1)
    assert view_shift(here, darker) < 0.005 and view_shift(here, person) < 0.005
    assert view_shift(here, crop(big, dx=60)) == pytest.approx(60 / W, abs=0.01)
    assert view_shift(here, np.zeros_like(here)) is None
    assert view_shift(here, crop(scene(9))) is None
    for shift, expected in ((0, 0), (60, 60 / W)):  # a noisy night, against day and against itself
        night = look_at([at_night(crop(big, dx=shift), seed) for seed in range(8)])
        assert shift_between(look_at(here), night) == pytest.approx(expected, abs=0.01)


def test_views_follow_the_camera(store):
    big = scene()
    first, verdict = resolve_view(store, "device:0", crop(big))
    assert verdict == "new"
    assert resolve_view(store, "device:0", crop(big, dx=3)) == (first, "same")
    moved, verdict = resolve_view(store, "device:0", crop(big, dx=70))
    assert verdict == "moved" and moved.id != first.id
    # Nudged back: the first view and its calibration are used again.
    assert resolve_view(store, "device:0", crop(big)) == (first, "same")
    dark, verdict = resolve_view(store, "device:0", np.zeros((H, W, 3), np.uint8))
    assert verdict == "unsure" and dark.assumed_view == first.id and not dark.confirmed
    other, verdict = resolve_view(store, "device:0", crop(scene(9)))  # daylight, somewhere else
    assert verdict == "moved" and other.confirmed and other.plane is None
    assert resolve_view(store, "device:1", crop(big))[1] == "new"


def test_unconfirmed_views_borrow_a_calibration_and_say_so(store):
    day = store.add_view("device:0", crop(scene()))
    store.calibrate(day.id, RECT, 3, 4)
    black = np.zeros((H, W, 3), np.uint8)
    night, _ = resolve_view(store, "device:0", black)
    store.add(night.id, [walk("n")])
    d = store.distance("n")
    assert d.status == "unconfirmed" and not d.complete
    assert d.metres == pytest.approx(4, abs=0.3) and d.describe().endswith("(unconfirmed)")
    merged = store.merge_view(night.id, day.id)
    assert merged.id == day.id and store.distance("n").status == "complete"
    other, _ = resolve_view(store, "device:0", black)
    store.add(other.id, [walk("o")])
    store.separate_view(other.id)  # it had moved after all
    assert store.distance("o").status == "unknown"


def test_night_first_then_different_day_positions_do_not_share_a_view(store):
    black = np.zeros((H, W, 3), np.uint8)
    first, _ = resolve_view(store, "d", black)
    big = scene()
    a, va = resolve_view(store, "d", crop(big))
    b, vb = resolve_view(store, "d", crop(big, dx=80))
    assert (va, vb) == ("unsure", "unsure") and len({first.id, a.id, b.id}) == 3
    assert resolve_view(store, "d", crop(big))[0].id == a.id


# -- recording during a run --------------------------------------------------


@pytest.fixture
def run_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(movement, "FLUSH_SECONDS", 0.05)
    wall = WallClock(live=False, start=T0)
    visits = VisitTracker(EventLog(tmp_path / "events"), wall, thumbs_dir=lambda d: tmp_path / "thumbs")
    cfg = MovementConfig(folder=tmp_path / "movement", retention_days=36500)
    return cfg, wall, visits


def people(*boxes):
    if not boxes:
        return sv.Detections.empty()
    return sv.Detections(xyxy=np.array([b for _, b in boxes], float), class_id=np.zeros(len(boxes), int),
                         confidence=np.full(len(boxes), 0.9), tracker_id=np.array([t for t, _ in boxes]))


def box_at(x_m, y_m):
    x, y = seen(x_m, y_m)[0] * [W - 1, H - 1]
    return [x - 40, y - 200, x + 40, y]


def feed(rec, visits, ts, frame, *boxes):
    d = people(*boxes)
    visits.update(ts, d, [None] * len(d), np.zeros(len(d), bool), None)
    rec.update(ts, d, visits, frame)


def test_confirmed_visits_are_saved_from_the_first_sighting(run_parts):
    cfg, wall, visits = run_parts
    frame = crop(scene())
    rec = MovementRecorder(cfg, "device:0", wall)
    for i in range(40):
        boxes = [(7, box_at(-2 + i * 0.1, 7))]
        if i < 2:
            boxes.append((8, box_at(1, 8)))  # seen twice only: not a visit
        feed(rec, visits, i * 0.1, frame, *boxes)
    feed(rec, visits, 4.0, frame)
    rec.close()
    with TrackStore(cfg.folder) as s:
        (track,) = s.tracks(DAY)
        assert track.visit_id == "v20261214-140000-7" and not track.test
        assert len(track.t) == 20  # every 0.2 s, not every check
        assert track.t[0] == pytest.approx(T0.timestamp(), abs=0.01)
        assert track.view.source == "device:0"
        assert track.view.background.exists()


def test_readable_while_running_and_empty_picture_preferred(run_parts):
    cfg, wall, visits = run_parts
    frame = crop(scene())
    busy = frame.copy()
    busy[200:700, 500:700] = 0
    rec = MovementRecorder(cfg, "device:0", wall, test=True)
    for i in range(20):
        feed(rec, visits, i * 0.1, busy, (1, box_at(0, 7)))
    deadline = time.monotonic() + 5
    while rec._writer.view is None or not (cfg.folder / "views").exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    for i in range(20, 31):  # empty for a second
        feed(rec, visits, i * 0.1, frame)
    for i in range(31, 50):
        feed(rec, visits, i * 0.1, frame, (1, box_at(0, 7)))
    time.sleep(0.3)
    with TrackStore(cfg.folder) as s:  # the recorder is still open
        assert s.tracks(DAY) == []
        (track,) = s.tracks(DAY, include_test=True)
        assert len(track.t) >= 15
        assert np.abs(cv2.imread(str(track.view.background)).astype(int) - frame).mean() < 10
    rec.close()


def wait_for(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def night_world(big):
    """A street lamp pattern that has nothing in common with the day picture."""
    return np.clip(at_night(scene(77), light=0.2).astype(int), 0, 255).astype(np.uint8)


def test_a_run_into_daylight_confirms_the_night_and_teaches_it(run_parts, monkeypatch):
    """Starts in a light the view isn't known in; dawn then shows it's the same place."""
    cfg, wall, visits = run_parts
    monkeypatch.setattr(movement, "VIEW_CHECK_SECONDS", 0.05)
    day, night = crop(scene()), crop(night_world(scene()))
    dawn = np.where(np.arange(W)[None, :, None] < W // 2, night, day)  # both can be recognised in it
    with TrackStore(cfg.folder, create=True) as s:
        view = s.add_view("device:0", day)
        s.calibrate(view.id, RECT, 3, 4)
    rec = MovementRecorder(cfg, "device:0", wall)
    ts = [0.0]

    def go(frame, until):
        def step():
            ts[0] += 0.1
            feed(rec, visits, ts[0], frame, (1, box_at(-2 + min(ts[0] * 0.5, 4), 7)))
            return until()
        wait_for(step)

    go(night, lambda: rec._writer.view is not None and ts[0] > 10)
    time.sleep(0.2)
    with TrackStore(cfg.folder) as s:
        assert s.tracks(DAY)[0].distance().status == "unconfirmed"
    go(dawn, lambda: rec._writer.view.confirmed)
    rec.close()
    with TrackStore(cfg.folder) as s:
        (track,) = s.tracks(DAY)
        assert track.view.id == view.id and track.distance().status == "complete"
        assert [v.id for v in s.views()] == [view.id]
        again, verdict = resolve_view(s, "device:0", night)  # the next night
        assert (again.id, verdict) == (view.id, "same")


def test_camera_moved_during_a_run(run_parts, monkeypatch, caplog):
    cfg, wall, visits = run_parts
    monkeypatch.setattr(movement, "VIEW_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(movement, "VIEW_RECHECK_SECONDS", 0.05)
    big = scene()
    with TrackStore(cfg.folder, create=True) as s:
        view = s.add_view("device:0", crop(big))
        s.calibrate(view.id, RECT, 3, 4)
    rec = MovementRecorder(cfg, "device:0", wall)
    for i in range(30):
        feed(rec, visits, i * 0.1, crop(big), (1, box_at(0, 7)))
    wait_for(lambda: rec._writer.view is not None)
    i = 100

    def step():
        nonlocal i
        i += 1
        feed(rec, visits, i * 0.1, crop(big))
        return rec._writer._last_look_at > T0.timestamp() + 10  # checked again: still in place
    wait_for(step)
    i += 100

    def step():
        nonlocal i
        i += 1
        feed(rec, visits, i * 0.1, crop(big, dx=80), (2, box_at(0, 7)))
        return rec._writer.view.id != view.id
    wait_for(step)
    for j in range(i + 80, i + 90):
        feed(rec, visits, j * 0.1, crop(big, dx=80), (3, box_at(0, 7)))
    rec.close()
    assert "camera moved during this run" in caplog.text
    with TrackStore(cfg.folder) as s:
        status = {t.track_id: t.distance().status for t in s.tracks(DAY)}
        assert status == {1: "complete", 2: "unconfirmed", 3: "unknown"}


def test_shortest_visit_is_saved(run_parts):
    """Confirmed by its last check, which comes too soon to be a regular sample."""
    cfg, wall, visits = run_parts
    rec = MovementRecorder(cfg, "device:0", wall)
    for i in range(30):
        feed(rec, visits, i * 0.095, crop(scene()), *([(1, box_at(0, 7))] if 10 <= i < 13 else []))
    visits.close_all()
    rec.close()
    with TrackStore(cfg.folder) as s:
        (track,) = s.tracks(DAY)
        assert len(track.t) == 2 and track.start.timestamp() == pytest.approx(track.t[0], abs=0.01)


def test_background_is_refreshed_each_run_without_people(run_parts):
    cfg, wall, _ = run_parts
    frame = crop(scene())
    busy = frame.copy()
    busy[200:700, 500:700] = 0

    def run(picture, *boxes):
        visits = VisitTracker(EventLog(cfg.folder.parent / "ev"), wall, thumbs_dir=lambda d: cfg.folder.parent / "th")
        rec = MovementRecorder(cfg, "device:0", wall)
        for i in range(30):
            feed(rec, visits, i * 0.1, picture, *boxes)
        rec.close()
        with TrackStore(cfg.folder) as s:
            return cv2.imread(str(s.views()[-1].background)).astype(int)

    assert np.abs(run(busy, (1, box_at(0, 7))) - busy).mean() < 5
    assert np.abs(run(frame) - frame).mean() < 5
    changed = frame.copy()
    changed[600:, :300] = 255  # a new doormat
    assert np.abs(run(changed) - changed).mean() < 5
    assert np.abs(run(at_night(frame)) - changed).mean() < 5  # a dark one doesn't replace it


def test_memory_is_capped_while_the_database_cannot_open(run_parts, monkeypatch, caplog):
    cfg, *_ = run_parts
    monkeypatch.setattr(movement, "MAX_PENDING_POINTS", 100)
    cfg.folder.mkdir()
    (cfg.folder / tracks.DB_NAME).write_text("not a database" * 100)
    writer = movement._Writer(cfg, "device:0", False)
    for i in range(30):
        writer.add("v", 1, 0.0, [(i * 10 + j, 0.5, 0.5, True) for j in range(10)])
    assert sum(len(v.points) for v in writer._pending.values()) == 100
    writer.close()
    assert "memory is full" in caplog.text


def test_recorder_deletes_old_tracks_but_not_its_own_view(run_parts, monkeypatch):
    cfg, wall, visits = run_parts
    cfg.retention_days = 1
    monkeypatch.setattr(movement, "PRUNE_SECONDS", 0.0)  # at every flush
    now = time.time()
    with TrackStore(cfg.folder, create=True) as s:
        view = s.add_view("device:0", crop(scene()), now=now - 5 * 86400)
        s.add(view.id, [walk("old", datetime.now().astimezone() - timedelta(days=3))])
    wall = WallClock(live=False)  # today
    visits = VisitTracker(EventLog(cfg.folder.parent / "ev"), wall, thumbs_dir=lambda d: cfg.folder.parent / "th")
    rec = MovementRecorder(cfg, "device:0", wall)
    for i in range(20):
        feed(rec, visits, i * 0.1, crop(scene()), (1, box_at(0, 7)))
    wait_for(lambda: rec._writer.view is not None)
    with TrackStore(cfg.folder) as s:
        s.add_view("device:0", crop(scene(3)), now=now + 60)  # e.g. yardwatch-calibrate --new-view
    time.sleep(0.3)
    for i in range(20, 40):
        feed(rec, visits, i * 0.1, crop(scene()), (1, box_at(0, 7)))
    rec.close()
    with TrackStore(cfg.folder) as s:
        assert s.track("old") is None
        (track,) = s.tracks(date.today() - timedelta(days=1), date.today())
        assert track.view.id == view.id and len(track.t) == 20


def test_view_deleted_by_another_program_is_found_again(run_parts):
    cfg, wall, visits = run_parts
    rec = MovementRecorder(cfg, "device:0", wall)
    frame = crop(scene())
    for i in range(20):
        feed(rec, visits, i * 0.1, frame)
    wait_for(lambda: rec._writer.view is not None)
    with TrackStore(cfg.folder) as s:
        s._db.execute("DELETE FROM views")
    for i in range(20, 60):
        feed(rec, visits, i * 0.1, frame, (1, box_at(0, 7)))
        time.sleep(0.01)
    rec.close()
    with TrackStore(cfg.folder) as s:
        assert len(s.tracks(DAY)[0].t) == 20


def test_failures_never_reach_the_loop(run_parts, caplog):
    cfg, wall, visits = run_parts
    cfg.folder.write_text("a file where the folder should be")
    rec = MovementRecorder(cfg, "device:0", wall)
    frame = crop(scene())
    for i in range(20):
        feed(rec, visits, i * 0.1, frame, (1, box_at(0, 7)))
    time.sleep(0.2)
    rec.update(3.0, None, visits, frame)  # nonsense input
    rec.draw(None)
    assert "could not save movement data" in caplog.text and "recording movement failed" in caplog.text
    # Nothing was lost: once the disk works again it is saved.
    cfg.folder.unlink()
    rec.close()
    with TrackStore(cfg.folder) as s:
        assert len(s.tracks(DAY)[0].t) == 10


def test_disabled_writes_nothing(run_parts):
    cfg, wall, visits = run_parts
    cfg.enabled = False
    rec = MovementRecorder(cfg, "device:0", wall)
    feed(rec, visits, 0.0, crop(scene()), (1, box_at(0, 7)))
    rec.draw(np.zeros((H, W, 3), np.uint8))
    rec.close()
    assert not cfg.folder.exists()


def test_trails_show_recent_movement_and_fade(run_parts):
    cfg, wall, visits = run_parts
    frame = np.zeros((H, W, 3), np.uint8)
    rec = MovementRecorder(cfg, "device:0", wall)
    for i in range(30):
        feed(rec, visits, i * 0.1, frame, (3, box_at(-2 + i * 0.1, 7)))
    canvas = frame.copy()
    rec.draw(canvas)
    x, y = (seen(0, 7)[0] * [W - 1, H - 1]).astype(int)
    assert canvas[y - 3:y + 4, x - 3:x + 4].any() and not canvas[: y - 20].any()
    feed(rec, visits, 14.0, frame)
    canvas[:] = 0
    rec.draw(canvas)
    assert not canvas.any() and not rec._trails
    rec.close()


def test_trail_breaks_where_feet_were_cut_off(run_parts):
    cfg, wall, visits = run_parts
    frame = np.zeros((H, W, 3), np.uint8)
    rec = MovementRecorder(cfg, "device:0", wall)
    for i, box in enumerate([[200, 300, 280, 600], [220, 300, 300, 600], [600, 500, 680, 719],
                             [1000, 300, 1080, 600], [1020, 300, 1100, 600]]):
        feed(rec, visits, i * 0.2, frame, (3, box))
    rec.draw(frame)
    assert frame[595:606, 240:260].any() and not frame[:, 300:1000].any()
    rec.close()


def test_kill_loses_at_most_the_last_moments(tmp_path):
    code = f"""
import time, numpy as np, sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_movement import *
movement.FLUSH_SECONDS = 0.1
wall = WallClock(live=False, start=T0)
visits = VisitTracker(EventLog(Path({str(tmp_path)!r}) / "events"), wall, thumbs_dir=lambda d: None)
rec = MovementRecorder(MovementConfig(folder=Path({str(tmp_path)!r}) / "m", retention_days=36500), "device:0", wall)
frame = crop(scene())
for i in range(100):
    feed(rec, visits, i * 0.2, frame, (1, box_at(0, 7)))
time.sleep(1.5)
print("ready", flush=True)
time.sleep(60)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
    finally:
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
    with TrackStore(tmp_path / "m") as s:
        assert len(s.tracks(DAY)[0].t) == 100


# -- calibration window ------------------------------------------------------


@pytest.fixture
def window(monkeypatch):
    """Scripted clicks and keys: one step per poll of the window."""
    steps, mouse, shown = [], {}, []
    for name in ("namedWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, cb: mouse.__setitem__("cb", cb))

    def wait_key(_ms):
        if _ms == 1:  # the window closing
            return -1
        step = steps.pop(0)
        if isinstance(step, tuple):
            mouse["cb"](cv2.EVENT_LBUTTONDOWN, *step, 0, None)
            return -1
        return ord(step)

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    return steps, shown


@pytest.fixture
def site(tmp_path):
    """A config whose source is a short video of the scene."""
    cfg_path = make_user_config(tmp_path / "config.yaml")
    video = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for _ in range(5):
        vw.write(crop(scene()))
    vw.release()
    cfg_path.write_text(cfg_path.read_text().replace("source: 0", f"source: {video}", 1))
    return cfg_path


CLICKS = [tuple(int(round(c)) for c in p * [W - 1, H - 1]) for p in RECT]


def test_calibrate_by_clicking(site, window, capsys):
    steps, shown = window
    args = ["--config", str(site), "--width", "4", "--length", "3"]
    # A wrong corner is undone; S before the fourth corner does nothing; X swaps the sides.
    steps += [CLICKS[0], (10, 10), "u", CLICKS[1], "s", CLICKS[2], CLICKS[3], "x", "s"]
    assert calibrate.main(args) == 0
    folder = load_config(site).movement.folder
    with TrackStore(folder) as s:
        (view,) = s.views()
        assert (view.plane.width_m, view.plane.length_m) == (3, 4)
        assert view.plane.corners == pytest.approx(RECT, abs=0.001)
    grid = (shown[-1] == calibrate.GRID_COLOR).all(axis=2)
    assert grid.any() and not grid[: int(H * 0.1)].any()  # on the floor, not in the sky

    steps[:] = ["q"]
    assert calibrate.main(args) == 0
    with TrackStore(folder) as s:
        assert len(s.views()) == 1
    steps[:] = [*CLICKS, "s"]
    assert calibrate.main([*args, "--new-view"]) == 0  # the camera moved
    with TrackStore(folder) as s:
        assert [v.plane.width_m for v in s.views()] == [4, 3]
    calibrate.main(["--config", str(site), "--list"])
    assert "4 x 3 m" in capsys.readouterr().out


def test_owner_confirms_that_the_camera_did_not_move(site, window, capsys):
    cfg = load_config(site)
    with TrackStore(cfg.movement.folder, create=True) as s:
        view = s.add_view(f"file:{cfg.source}", np.zeros((H, W, 3), np.uint8))
        s.calibrate(view.id, RECT, 3, 4)
        unsure, verdict = resolve_view(s, f"file:{cfg.source}", crop(scene()))
        assert verdict == "unsure"
        s.add(unsure.id, [walk("u")])
        assert s.distance("u").status == "unconfirmed"
    assert calibrate.main(["--config", str(site), "--list"]) == 0
    assert "unconfirmed: is it view 1?" in capsys.readouterr().out
    assert calibrate.main(["--config", str(site), "--not-moved"]) == 0
    with TrackStore(cfg.movement.folder) as s:
        assert s.distance("u").status == "complete" and len(s.views()) == 1


def test_crossed_corners_cannot_be_saved(site, window):
    steps, _ = window
    steps += [CLICKS[0], CLICKS[2], CLICKS[1], CLICKS[3], "s", "q"]
    assert calibrate.main(["--config", str(site), "--width", "3", "--length", "4"]) == 0
    assert not load_config(site).movement.folder.exists()


# -- maps, exports and the report --------------------------------------------


@pytest.fixture
def recorded(site):
    """Two walks and a walk test on DAY, calibrated."""
    with TrackStore(load_config(site).movement.folder, create=True) as s:
        view = s.add_view("device:0", crop(scene()))
        s.add(view.id, [walk("v1"), walk("v2", T0 + timedelta(minutes=5), track=2, y=9)])
        s.add(view.id, [walk("t1", y=5.5)], test=True)
        s.calibrate(view.id, RECT, 3, 4)
    return site


def test_map_command_writes_pictures_and_exports(recorded, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["--config", str(recorded), "--date", "2026-12-14", "--out", str(out)]
    assert movement_map.main([*args, "--export", "csv"]) == 0
    printed = capsys.readouterr().out
    assert "2 visits" in printed and "distance walked: 8.0 m" in printed
    background = crop(scene())
    for kind in ("paths", "heatmap"):
        img = cv2.imread(str(out / f"{kind}-2026-12-14-view1.png"))
        assert img.shape == background.shape
        x, y = (seen(0, 7)[0] * [W - 1, H - 1]).astype(int)
        assert np.abs(img[y, x].astype(int) - background[y, x]).max() > 20
    rows = list(csv.DictReader((out / "tracks-2026-12-14.csv").open()))
    assert len(rows) == 60 and {r["visit"] for r in rows} == {"v1", "v2"}
    assert float(rows[0]["x_m"]) == pytest.approx(-0.5, abs=0.01)

    assert movement_map.main([*args, "--days", "3", "--include-tests", "--export", "json"]) == 0
    data = json.loads((out / "tracks-2026-12-12_to_2026-12-14.json").read_text())
    assert {v["visit"]: v["test"] for v in data} == {"v1": False, "v2": False, "t1": True}
    assert data[0]["distance_m"] == pytest.approx(4, abs=0.3) and len(data[0]["points"]) == 30


def test_heat_is_time_spent():
    store_view = tracks.View(1, "x", (W, H), 0.0, None, None)

    def track(x, y, seconds):
        n = int(seconds * 5) + 1
        return tracks.Track("v", 1, store_view, T0, T0, False, np.arange(n) * 0.2,
                            np.tile([x, y], (n, 1)), np.ones(n, bool))
    heat = movement_map.heat([track(0.25, 0.5, 60), track(0.75, 0.5, 20)], (W, H))
    assert heat.sum() == pytest.approx(80, rel=0.02)
    assert heat[:, : W // 2].sum() == pytest.approx(3 * heat[:, W // 2:].sum(), rel=0.03)


def test_map_without_data(site, capsys):
    assert movement_map.main(["--config", str(site)]) == 0
    assert "No movement recorded yet" in capsys.readouterr().out


def test_map_with_a_broken_database_gives_a_clear_message(recorded, capsys):
    (load_config(recorded).movement.folder / tracks.DB_NAME).write_text("not a database" * 100)
    assert movement_map.main(["--config", str(recorded)]) == 1
    assert "can't read" in capsys.readouterr().err
    assert calibrate.main(["--config", str(recorded), "--list"]) == 1


def test_report_shows_distance_only_when_known(recorded, capsys):
    events = EventLog(load_config(recorded).events.folder)
    for visit in ("v1", "gone"):
        events.emit("visit_end", T0, visit=visit, start=T0.isoformat(), end=T0.isoformat(), duration_s=6.0)
    args = ["--config", str(recorded), "--date", "2026-12-14", "--no-legend"]
    assert report.main(args) == 0
    out = capsys.readouterr().out
    assert "| Walked |" in out and "in total" in out
    assert next(line for line in out.splitlines() if "| v1 |" in line).endswith(" m |")
    assert next(line for line in out.splitlines() if "| gone |" in line).endswith("| unknown |")

    (load_config(recorded).movement.folder / tracks.DB_NAME).write_text("not a database" * 100)
    assert report.main(args) == 0  # a broken database doesn't break the report
    captured = capsys.readouterr()
    assert "Walked" not in captured.out and "| v1 |" in captured.out and "Distances left out" in captured.err


def test_old_configs_load_with_movement_defaults(tmp_path):
    path = make_user_config(tmp_path / "config.yaml")
    text = path.read_text()
    path.write_text(text[: text.index("\nmovement:")])
    cfg = load_config(path)
    assert cfg.movement.enabled and cfg.movement.folder == (tmp_path / "movement").resolve()
    assert "movement/" in (EXAMPLE.parent / ".gitignore").read_text().splitlines()


# -- the whole program on a video --------------------------------------------


def test_run_on_video_records_a_walk_of_known_length(tmp_path, monkeypatch):
    """A cut-out person slides 600 px across the scene; the calibration makes that
    6 m, and the preview shows the trail."""
    from ultralytics.utils import ASSETS

    from yardwatch.app import run

    bus = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    person = cv2.resize(bus[395:905, 45:248], None, fx=0.8, fy=0.8)
    ph, pw = person.shape[:2]
    background = cv2.GaussianBlur(crop(scene()), (0, 0), 3)
    video = tmp_path / "walk.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(80):
        img = background.copy()
        if 10 <= i < 71:
            x = 200 + (i - 10) * 10
            img[200:200 + ph, x:x + pw] = person
        vw.write(img)
    vw.release()

    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.source = str(video)
    cfg.model.inference_every_n_frames = 1
    with TrackStore(cfg.movement.folder, create=True) as s:
        view = s.add_view(f"file:{video}", background)
        square = [(0.2, 0.6), (0.2 + 300 / 1279, 0.6), (0.2 + 300 / 1279, 0.6 + 300 / 719), (0.2, 0.6 + 300 / 719)]
        s.calibrate(view.id, square, 3, 3)  # seen from straight above: 100 px = 1 m
    shown = []
    for name in ("namedWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img))
    assert run(cfg, show=True, mute=True, stop=threading.Event(), no_record=True) == 0
    with TrackStore(cfg.movement.folder) as s:
        found = s.tracks(date.today())
        assert found and all(t.view.id == view.id for t in found)  # recognised as the same view
        longest = max(found, key=lambda t: len(t.t))
        assert longest.distance().metres == pytest.approx(6, abs=0.6)
        assert longest.t[-1] - longest.t[0] > 5  # up to the end: closing flushes the rest
    trail = sv.ColorPalette.DEFAULT.by_idx(longest.track_id).as_bgr()
    feet = 200 + ph
    behind = shown[65][feet - 15:feet + 10, 400:700]  # the person is at about 830 px by now
    assert (behind == trail).all(axis=2).any(axis=0).mean() > 0.8

    # The same as a walk test: recorded, but kept apart from real movement.
    time.sleep(1)  # visit IDs are per second
    assert run(cfg, show=False, mute=True, stop=threading.Event(), no_record=True, walk_test=True) == 0
    with TrackStore(cfg.movement.folder) as s:
        everything = s.tracks(date.today(), include_test=True)
        assert len(s.tracks(date.today())) == len(found) and len(everything) > len(found)
