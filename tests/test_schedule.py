"""The weekly schedule, clock changes, and how it mixes with manual choices."""

import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from yardwatch import app, arming, check
from yardwatch.arming import MANUAL, SCHEDULE, Arming, Choice, write_choice
from yardwatch.config import ArmingConfig, load_config, save_area
from yardwatch.events import read_events
from yardwatch.schedule import Schedule

from conftest import make_user_config
from test_arming import FakeDetector, SpyAlarm, live  # noqa: F401 (fixture)

NY = ZoneInfo("America/New_York")  # clocks: 2026-03-08 02:00->03:00, 2026-11-01 02:00->01:00
NIGHT = {"from": "23:00", "to": "06:00"}


def sched(*ranges, tz=NY):
    return Schedule(ArmingConfig(schedule=list(ranges)).schedule, tz)


def at(text, fold=0, tz=NY):
    return datetime.fromisoformat(text).replace(tzinfo=tz, fold=fold)


def look(s, text, fold=0):
    armed, change = s.at(at(text, fold).timestamp())
    return armed, datetime.fromtimestamp(change, NY).strftime("%a %H:%M") if change else None


# 2026-12-15 is a Tuesday.
@pytest.mark.parametrize("when,expected", [
    ("2026-12-15T22:59:59", (False, "Tue 23:00")),
    ("2026-12-15T23:00", (True, "Wed 06:00")),
    ("2026-12-16T00:00", (True, "Wed 06:00")),
    ("2026-12-16T05:59:59", (True, "Wed 06:00")),
    ("2026-12-16T06:00", (False, "Wed 23:00")),
])
def test_range_across_midnight(when, expected):
    assert look(sched(NIGHT), when) == expected


def test_weekday_is_the_day_the_range_starts():
    s = sched({**NIGHT, "days": ["Fri"]}, {"from": "9:00", "to": "17:00", "days": ["sat", "sun"]})
    assert look(s, "2026-12-18T03:00") == (False, "Fri 23:00")  # Friday's early hours
    assert look(s, "2026-12-19T03:00") == (True, "Sat 06:00")
    assert look(s, "2026-12-19T06:00") == (False, "Sat 09:00")
    assert look(s, "2026-12-20T17:00") == (False, "Fri 23:00")


def test_touching_and_overlapping_ranges_join():
    s = sched({"from": "22:00", "to": "24:00"}, {"from": "00:00", "to": "06:00"}, {"from": "05:00", "to": "07:00"})
    assert look(s, "2026-12-15T23:30") == (True, "Wed 07:00")


def test_always_and_weekly_edges():
    assert look(sched({"from": "00:00", "to": "24:00"}), "2026-12-15T12:00") == (True, None)
    monday = sched({"from": "00:00", "to": "24:00", "days": ["mon"]})
    assert look(monday, "2026-12-15T00:00") == (False, "Mon 00:00")


@pytest.mark.parametrize("bad", [
    {"from": "25:00", "to": "06:00"}, {"from": "24:00", "to": "06:00"}, {"from": "23", "to": "06:00"},
    {"from": "06:00", "to": "6:00"}, {"from": "23:00"}, {**NIGHT, "days": []}, {**NIGHT, "days": ["someday"]},
    {"from": 1380, "to": "06:00"},
])
def test_bad_ranges_are_refused(bad):
    with pytest.raises(ValueError):
        sched(bad)


def test_clocks_forward_and_back():
    night = sched(NIGHT)
    for start, hours in (("2026-03-07T23:00", 6), ("2026-10-31T23:00", 8), ("2026-12-15T23:00", 7)):
        t = at(start).timestamp()
        assert night.at(t) == (True, t + hours * 3600)
    # 01:30 happens twice: end at the second one, start at the first one.
    ends = sched({"from": "22:00", "to": "01:30"})
    assert [look(ends, "2026-11-01T01:15", f)[0] for f in (0, 1)] == [True, True]
    assert [look(ends, "2026-11-01T01:30", f)[0] for f in (0, 1)] == [True, False]
    starts = sched({"from": "01:30", "to": "05:00"})
    assert [look(starts, "2026-11-01T01:15", f)[0] for f in (0, 1)] == [False, True]
    # 02:30 doesn't happen: armed by the time the clock reads 03:00, not an hour late.
    skipped = sched({"from": "02:30", "to": "05:00"})
    assert look(skipped, "2026-03-08T03:00")[0] is True
    # A range wholly inside the skipped hour isn't lost.
    assert look(sched({"from": "02:10", "to": "02:50"}), "2026-03-08T03:05")[0] is True


def test_matches_a_minute_by_minute_reading_of_the_clock():
    s = sched(NIGHT, {"from": "12:15", "to": "13:45", "days": ["wed", "thu"]})
    t0 = at("2026-12-14T00:00")
    flips, last = [], None
    for m in range(0, 7 * 1440, 5):
        t = t0 + timedelta(minutes=m)
        hm = t.strftime("%H:%M")
        want = hm >= "23:00" or hm < "06:00" or (t.weekday() in (2, 3) and "12:15" <= hm < "13:45")
        armed, change = s.at(t.timestamp())
        assert armed == want, t
        if last is not None and armed != last[0]:
            assert last[1] == t.timestamp()  # it happened when it was announced
            flips.append(t)
        last = armed, change
    assert len(flips) == 18


# -- manual choice and schedule together --------------------------------------------

def show(a, text):
    s = a.at(at(text))
    return s.armed, s.cause, datetime.fromtimestamp(s.until, NY).strftime("%a %H:%M") if s.until else None


def test_manual_choice_holds_until_the_next_scheduled_change():
    a = Arming(schedule=sched(NIGHT))
    assert show(a, "2026-12-15T22:00") == (False, SCHEDULE, "Tue 23:00")
    a.choose(True, at("2026-12-15T22:00"), "preview")
    assert show(a, "2026-12-15T22:30") == (True, MANUAL, "Wed 06:00")
    assert show(a, "2026-12-15T23:00") == (True, SCHEDULE, "Wed 06:00")
    a.choose(False, at("2026-12-16T01:00"), "preview")
    # 06:00 would disarm anyway, so the siren is really off until 23:00.
    assert show(a, "2026-12-16T01:00") == (False, MANUAL, "Wed 23:00")
    assert show(a, "2026-12-16T06:00") == (False, SCHEDULE, "Wed 23:00")
    assert show(a, "2026-12-16T23:00") == (True, SCHEDULE, "Thu 06:00")


def test_expired_choice_stays_expired_after_restart_and_schedule_changes(tmp_path):
    f = tmp_path / "arming.json"
    week_ago = time.time() - 7 * 86400
    local = sched(NIGHT, tz=None)
    write_choice(f, Choice(False, week_ago, "command", local.at(week_ago)[1]))
    now = datetime.now().astimezone()
    assert Arming(f, local).at(now).cause == SCHEDULE
    assert Arming(f).at(now).armed  # schedule removed: doesn't come back
    # Disarmed back when there was no schedule; one was added since.
    write_choice(f, Choice(False, week_ago, "command"))
    assert not Arming(f).at(now).armed
    assert Arming(f, local).at(now).cause == SCHEDULE


def test_damaged_file_beats_a_disarmed_schedule(tmp_path):
    f = tmp_path / "arming.json"
    f.write_text("{")
    assert Arming(f, sched(NIGHT)).at(at("2026-12-15T12:00")).armed


# -- config, commands, main loop -------------------------------------------------------

def with_schedule(path: Path, *lines: str) -> Path:
    make_user_config(path)
    text = path.read_text()
    assert "  schedule: []\n" in text
    path.write_text(text.replace("  schedule: []\n", "  schedule:\n" + "".join(f"    - {x}\n" for x in lines)))
    return path


def test_config_round_trip_and_default(tmp_path):
    assert load_config(make_user_config(tmp_path / "plain.yaml")).arming.schedule == []
    path = with_schedule(tmp_path / "config.yaml", "{from: 23:00, to: 06:00}", "{from: 9:00, to: 17:00, days: [mon]}")
    save_area(path, "porch", [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)])
    got = load_config(path).arming.schedule
    assert [(r.from_, r.to, len(r.days)) for r in got] == [("23:00", "06:00", 7), ("9:00", "17:00", 1)]


def test_status_and_check_show_next_change(tmp_path, capsys):
    path = with_schedule(tmp_path / "config.yaml", "{from: 00:00, to: 24:00, days: [mon, wed, fri, sun]}")
    assert arming.main(["--config", str(path)]) == 0
    assert "Next change: " in capsys.readouterr().out
    result = check.check_armed(load_config(path))
    assert result.status == check.PASS and "next change" in result.detail
    arming.main(["disarm", "--config", str(path)])
    assert "DISARMED until" in capsys.readouterr().out


def make_video(path, seconds):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
    for _ in range(seconds * 10):
        vw.write(np.zeros((200, 320, 3), np.uint8))
    vw.release()


def run_video(tmp_path, monkeypatch, start):
    path = with_schedule(tmp_path / "config.yaml", "{from: 23:00, to: 06:00}")
    cfg = load_config(path)
    cfg.source = str(tmp_path / "v.mp4")
    cfg.model.inference_every_n_frames = 1
    make_video(tmp_path / "v.mp4", 20)
    alarm = SpyAlarm()
    monkeypatch.setattr("yardwatch.detector.PersonDetector", FakeDetector)
    monkeypatch.setattr(app, "build_alarm", lambda *a: alarm)
    assert app.run(cfg, show=False, mute=True, stop=threading.Event(), no_record=True, video_start=start) == 0
    days = sorted(p.stem for p in cfg.events.folder.glob("*.jsonl"))
    return [e for d in days for e in read_events(cfg.events.folder, d)]


def test_schedule_follows_video_time(tmp_path, monkeypatch):
    events = run_video(tmp_path, monkeypatch, datetime(2026, 12, 15, 22, 59, 50))
    assert events[0]["armed"] is False and events[0]["cause"] == "schedule"
    change = next(e for e in events if e["type"] == "arm_state")
    assert change["ts"][11:19] == "23:00:00" and (change["armed"], change["cause"]) == (True, "schedule")
    # Already standing there: alarm after the normal 5 checks, not before.
    assert next(e for e in events if e["type"] == "alarm_start")["ts"][11:19] == "23:00:00"


def test_schedule_end_stops_the_siren(tmp_path, monkeypatch):
    events = run_video(tmp_path, monkeypatch, datetime(2026, 12, 16, 5, 59, 50))
    end = next(e for e in events if e["type"] == "alarm_end")
    assert end["ts"][11:19] == "06:00:00" and end["reason"] == "disarmed"


def test_each_day_starts_with_the_state(tmp_path, monkeypatch):
    events = run_video(tmp_path, monkeypatch, datetime(2026, 12, 15, 23, 59, 50))
    first = next(e for e in events if e["ts"].startswith("2026-12-16"))
    assert first["type"] == "arm_state" and first["armed"] and first["carried_over"]


def test_video_without_start_time_ignores_the_schedule(tmp_path, monkeypatch):
    events = run_video(tmp_path, monkeypatch, None)
    assert events[0]["armed"] is True and any(e["type"] == "alarm_start" for e in events)


def test_video_start_needs_a_file(tmp_path):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    with pytest.raises(ValueError, match="video file"):
        app.run(cfg, show=False, mute=True, stop=threading.Event(), video_start=datetime(2026, 1, 1))


def test_live_camera_follows_the_schedule(live):  # noqa: F811
    cfg, alarm, go = live
    later = [datetime.now() + timedelta(hours=h) for h in (2, 3)]
    cfg.arming.schedule = ArmingConfig(
        schedule=[{"from": f"{later[0]:%H:%M}", "to": f"{later[1]:%H:%M}"}]).schedule
    events = go(20, {})
    assert events[0]["armed"] is False and events[0]["cause"] == SCHEDULE
    assert "trigger" not in alarm.calls


def test_schedule_taking_over_from_a_manual_choice_is_logged(live):  # noqa: F811
    cfg, alarm, go = live
    cfg.arming.schedule = ArmingConfig(schedule=[{"from": "00:00", "to": "24:00"}]).schedule
    now = time.time()
    write_choice(cfg.arming.state_file, Choice(True, now, "command", until=now + 1.5))
    events = go(120, {})
    assert (events[0]["cause"], events[0]["by"]) == (MANUAL, "command")
    changes = [e for e in events if e["type"] == "arm_state"]
    assert [(e["armed"], e["cause"], e["cause_only"]) for e in changes] == [(True, SCHEDULE, True)]
    assert alarm.calls.count("trigger") == 1 and alarm.sounding is False  # went on until shutdown
    assert [e["type"] for e in events].count("alarm_start") == 1
