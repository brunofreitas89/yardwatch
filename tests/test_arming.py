"""Arm / disarm: the state file, the main loop, the preview key, the report."""

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from yardwatch import app, arming, check
from yardwatch.alarm import Alarm
from yardwatch.arming import Arming, Choice, read_choice, write_choice
from yardwatch.config import load_config
from yardwatch.events import read_events
from yardwatch.report import render_day
from yardwatch.source import Frame
from yardwatch.state import State, TriggerStateMachine

from conftest import make_user_config


def now():
    return datetime.now().astimezone()


# -- state file --------------------------------------------------------------------

def test_armed_when_nobody_has_chosen(tmp_path):
    state = Arming(tmp_path / "none.json").at(now())
    assert state.armed and state.cause == arming.DEFAULT


def test_choice_survives_a_restart(tmp_path):
    f = tmp_path / "state" / "arming.json"
    Arming(f).choose(False, now(), "preview")
    state = Arming(f).at(now())
    assert not state.armed and (state.cause, state.by) == (arming.MANUAL, "preview")


@pytest.mark.parametrize("content", [
    b"", b"{", b"null", b"[]", b"{}", b"\xff\xfe\x00", b"armed: false",
    b'{"armed": "false", "set_at": "2026-01-01T00:00:00+00:00"}',
    b'{"armed": 0, "set_at": "2026-01-01T00:00:00+00:00"}',
    b'{"armed": false}',
    b'{"armed": false, "set_at": 12}',
    b'{"armed": false, "set_at": "soon"}',
    b'{"armed": false, "set_at": "2026-01-01T00:00:00"}',
    b'{"armed": false, "set_at": "9998-01-01T00:00:00+00:00"}',
])
def test_damaged_file_means_armed_and_says_so(tmp_path, caplog, content):
    f = tmp_path / "arming.json"
    write_choice(f, Choice(False, time.time(), "command"))
    a = Arming(f)
    assert not a.at(now()).armed
    f.write_bytes(content)
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            a.reload()
    state = a.at(now())
    assert state.armed and state.cause == arming.UNREADABLE
    assert len(caplog.records) == 1  # said once, not four times a second
    a.choose(False, now(), "preview")  # a new choice repairs it
    assert not a.at(now()).armed and read_choice(f).armed is False


def test_unreadable_path_means_armed(tmp_path):
    (tmp_path / "arming.json").mkdir()
    assert Arming(tmp_path / "arming.json").at(now()).cause == arming.UNREADABLE


def test_failed_save_still_applies_now(tmp_path, monkeypatch):
    f = tmp_path / "arming.json"
    write_choice(f, Choice(True, time.time(), "command"))
    a = Arming(f)

    def full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(arming, "write_choice", full)
    a.choose(False, now(), "preview")
    a.reload()
    assert not a.at(now()).armed


def test_internal_error_means_armed(tmp_path, monkeypatch):
    a = Arming()
    a.choose(False, now(), "preview")
    monkeypatch.setattr(a, "_evaluate", lambda _: 1 / 0)
    assert a.at(now()).armed


def test_watcher_silences_without_frames(tmp_path):
    f = tmp_path / "arming.json"
    a = Arming(f)
    silenced = threading.Event()
    a.watch(silenced.set)
    try:
        time.sleep(0.3)
        assert not silenced.is_set()
        write_choice(f, Choice(False, time.time(), "command"))
        assert silenced.wait(2)
    finally:
        a.close()


def test_command(tmp_path, capsys):
    cfg_path = make_user_config(tmp_path / "config.yaml")
    args = ["--config", str(cfg_path)]
    assert arming.main(args) == 0
    assert "ARMED (default)" in capsys.readouterr().out
    assert arming.main(["disarm", *args]) == 0
    assert "DISARMED (manual, command)" in capsys.readouterr().out
    cfg = load_config(cfg_path)
    assert check.check_armed(cfg).status == check.WARN
    assert arming.main(["arm", *args]) == 0
    assert check.check_armed(cfg).status == check.PASS
    cfg.arming.state_file.write_text("{")
    assert check.check_armed(cfg).status == check.WARN


# -- state machine -----------------------------------------------------------------

def test_reset_ends_alarm_and_needs_full_debounce_again():
    t = [0.0]
    m = TriggerStateMachine(3, 10, 60, clock=lambda: t[0])
    for _ in range(3):
        step = m.update(True)
    assert step.triggered
    t[0] = 4.0
    assert m.reset().previous is State.ALARMING
    assert m.state is State.IDLE and m.alarm_elapsed == 4.0
    assert [m.update(True).triggered for _ in range(3)] == [False, False, True]


# -- the main loop -------------------------------------------------------------------

class SpyAlarm(Alarm):
    def __init__(self):
        self.calls = []
        self.sounding = False

    def trigger(self, event):
        self.calls.append("trigger")
        self.sounding = True

    def extend(self, seconds):
        self.sounding = True

    def stop(self):
        self.calls.append("stop")
        self.sounding = False


class FakeDetector:
    """One person standing in the yard, always."""

    def __init__(self, *_):
        pass

    def detect(self, _image):
        return sv.Detections(
            xyxy=np.array([[140, 60, 180, 160]], np.float32), confidence=np.array([0.9], np.float32),
            class_id=np.array([0]), tracker_id=np.array([1]),
        )


class FakeCamera:
    """Live source at 50 fps; `script` maps a frame number to something to do."""

    is_live = True

    def __init__(self, frames, script):
        self.n, self.script = frames, script

    def frames(self, stop, idle=None):
        for i in range(self.n):
            if i in self.script:
                self.script[i]()
            time.sleep(0.02)
            yield Frame(i, np.zeros((200, 320, 3), np.uint8), time.monotonic())

    def close(self):
        pass


@pytest.fixture
def live(tmp_path, monkeypatch):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.model.inference_every_n_frames = 1
    alarm = SpyAlarm()
    monkeypatch.setattr("yardwatch.detector.PersonDetector", FakeDetector)
    monkeypatch.setattr(app, "build_alarm", lambda *a: alarm)

    def go(frames, script, **kw):
        monkeypatch.setattr(app, "open_source", lambda *a, **k: FakeCamera(frames, script))
        kw = {"show": False, "mute": True, "no_record": True, **kw}
        assert app.run(cfg, stop=threading.Event(), **kw) in (0, 1)
        days = sorted(p.stem for p in cfg.events.folder.glob("*.jsonl"))
        return [e for d in days for e in read_events(cfg.events.folder, d)]

    return cfg, alarm, go


def test_disarm_silences_then_arm_alarms_again(live):
    cfg, alarm, go = live
    f = cfg.arming.state_file
    seen = {}
    events = go(120, {
        30: lambda: (seen.update(before=alarm.sounding), write_choice(f, Choice(False, time.time(), "command"))),
        60: lambda: (seen.update(off=alarm.sounding), write_choice(f, Choice(True, time.time(), "command"))),
        119: lambda: seen.update(again=alarm.sounding),
    })
    assert seen == {"before": True, "off": False, "again": True}
    kinds = [e["type"] for e in events if e["type"] in ("alarm_start", "alarm_end", "arm_state")]
    assert kinds == ["alarm_start", "arm_state", "alarm_end", "arm_state", "alarm_start"]
    changes = [(e["armed"], e["cause"], e["by"]) for e in events if e["type"] == "arm_state"]
    assert changes == [(False, "manual", "command"), (True, "manual", "command")]
    visit = next(e for e in events if e["type"] == "visit_end")
    assert visit["alarm"] is True and visit["alarm_area_while_disarmed"] is True


def stall_until_silent(alarm, seen, seconds=3):
    """No frames arrive for a while; notes how long the siren went on sounding."""
    t0 = time.monotonic()
    while alarm.sounding and time.monotonic() - t0 < seconds:
        time.sleep(0.02)
    seen["silent"] = not alarm.sounding


def test_disarm_silences_while_the_camera_is_stalled(live):
    cfg, alarm, go = live
    seen = {}

    def stall():
        seen["before"] = alarm.sounding
        write_choice(cfg.arming.state_file, Choice(False, time.time(), "command"))
        stall_until_silent(alarm, seen)

    go(21, {20: stall})
    assert seen == {"before": True, "silent": True}


@pytest.mark.parametrize("method", ["trigger", "extend"])
def test_siren_that_starts_just_after_a_disarm_is_stopped(live, monkeypatch, method):
    """The loop has decided to sound the siren; the disarm (and the watcher's
    first look at it) lands before the sound starts, and then the camera stalls."""
    cfg, alarm, go = live
    original, seen = getattr(alarm, method), {}
    late = threading.Event()

    def slow(arg):
        if not late.is_set():
            write_choice(cfg.arming.state_file, Choice(False, time.time(), "command"))
            time.sleep(3 * arming.POLL_SECONDS)
            original(arg)
            late.set()
            seen["started"] = alarm.sounding
            stall_until_silent(alarm, seen)
        else:
            original(arg)

    monkeypatch.setattr(alarm, method, slow)
    go(15, {})
    assert seen == {"started": True, "silent": True}


def test_disarmed_run_still_logs_visits_and_report_explains(live, tmp_path):
    cfg, alarm, go = live
    write_choice(cfg.arming.state_file, Choice(False, time.time(), "command"))
    events = go(30, {})
    assert "trigger" not in alarm.calls
    end = next(e for e in events if e["type"] == "visit_end")
    assert end["alarm"] is False and end["alarm_area_while_disarmed"] is True
    text = render_day(events, datetime.now().date(), tmp_path)
    assert "- Disarmed (no siren): " in text and "(manual, command)" in text
    assert "In an alarm area while disarmed: **1** visits" in text and "| no (disarmed) |" in text


def test_walk_test_alarms_even_when_disarmed(live):
    cfg, alarm, go = live
    write_choice(cfg.arming.state_file, Choice(False, time.time(), "command"))
    before = cfg.arming.state_file.read_text()
    seen = {}
    # Long enough for a watcher to have silenced it, if one were running.
    go(40, {39: lambda: (time.sleep(3 * arming.POLL_SECONDS), seen.update(on=alarm.sounding))}, walk_test=True)
    assert "trigger" in alarm.calls and seen == {"on": True}
    assert cfg.arming.state_file.read_text() == before


def test_damaged_file_does_not_stop_the_alarm(live):
    cfg, alarm, go = live
    cfg.arming.state_file.parent.mkdir(parents=True)
    cfg.arming.state_file.write_text("{ oops")
    events = go(20, {})
    assert "trigger" in alarm.calls
    assert events[0]["armed"] is True and events[0]["cause"] == arming.UNREADABLE


def test_preview_key_toggles_and_a_held_key_counts_once(live, monkeypatch):
    cfg, alarm, go = live
    keys = [-1] * 20 + [ord("a")] * 5 + [-1] * 100
    shown = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda _, img: shown.append(img))
    monkeypatch.setattr(cv2, "waitKey", lambda _: keys.pop(0))
    seen = {}
    events = go(50, {20: lambda: seen.update(on=alarm.sounding), 23: lambda: seen.update(off=alarm.sounding)},
                show=True)
    assert seen == {"on": True, "off": False}
    assert [(e["armed"], e["by"]) for e in events if e["type"] == "arm_state"] == [(False, "preview")]
    assert read_choice(cfg.arming.state_file).armed is False
    # The strip under the status bar goes from green to amber.
    assert tuple(shown[10][40, 2]) == (40, 110, 30) and tuple(shown[-1][40, 2]) == (0, 190, 255)


def test_video_file_ignores_the_real_systems_state(tmp_path):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    write_choice(cfg.arming.state_file, Choice(False, time.time(), "command"))
    a = app.build_arming(cfg, live=False, walk_test=False)
    assert a.at(now()).armed
    a.choose(False, now(), "preview")
    assert not a.at(now()).armed
    a.choose(True, now(), "preview")
    assert read_choice(cfg.arming.state_file).armed is False  # untouched


# -- report --------------------------------------------------------------------------

def test_report_periods_across_crash_midnight_and_old_logs():
    day = datetime(2026, 12, 15)
    ev = lambda h, type_, **k: {"ts": (day + timedelta(hours=h)).isoformat(), "type": type_, **k}
    text = render_day([
        ev(0, "arm_state", armed=True, cause="manual", by="command", carried_over=True),
        ev(6, "arm_state", armed=False, cause="manual", by="preview"),
        ev(7, "run_stop"),
        ev(8, "run_start"),  # written by an older version
        ev(9, "run_start", armed=True, cause="default"),  # the 08:00 run crashed
    ], day.date(), Path("."))
    assert ("- Armed: 00:00:00–06:00:00 (manual, command), 08:00:00–end of log (default), "
            "09:00:00–end of log (default)") in text
    assert "- Disarmed (no siren): 06:00:00–07:00:00 (manual, preview)" in text


def test_report_when_the_siren_sounded_and_it_was_also_disarmed():
    visit = lambda id_, alarm: {
        "ts": "2026-12-15T10:00:00", "type": "visit_end", "visit": id_, "start": "2026-12-15T09:59:00",
        "alarm": alarm, "alarm_area_while_disarmed": True}
    text = render_day([visit("vA", True), visit("vB", False)], datetime(2026, 12, 15).date(), Path("."))
    assert "while disarmed: **1** visits, so no siren was due at that time (vB)" in text
    assert "the siren sounded for them, but only while armed (vA)" in text


def test_report_cause_change_is_not_a_second_arming():
    ev = lambda hm, **k: {"ts": f"2026-12-15T{hm}:00", "type": "arm_state", **k}
    text = render_day([
        ev("00:00", armed=False, cause="schedule", carried_over=True),
        ev("15:00", armed=True, cause="manual", by="preview"),
        ev("23:00", armed=True, cause="schedule", cause_only=True),
    ], datetime(2026, 12, 15).date(), Path("."))
    assert "- Armed: 15:00:00–end of log (manual, preview; schedule from 23:00:00)\n" in text
