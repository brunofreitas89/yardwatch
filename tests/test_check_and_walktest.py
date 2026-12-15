"""Config bootstrap, yardwatch-check steps and the walk test (no camera/mic needed)."""

import functools
import json
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from yardwatch import check
from yardwatch.app import print_walk_test
from yardwatch.config import ensure_config, load_config, missing_settings, save_area
from yardwatch.events import EventLog, read_events
from yardwatch.recorder import ffmpeg_available, prune_recordings
from yardwatch.source import parse_source

from conftest import EXAMPLE, make_user_config


# -- config survives git pull ------------------------------------------------------

def test_first_run_copies_example(tmp_path, capsys):
    shutil.copy(EXAMPLE, tmp_path / "config.example.yaml")
    cfg_path = tmp_path / "config.yaml"
    cfg = load_config(cfg_path)  # creates it
    assert cfg_path.exists() and cfg.areas == []
    assert "Created" in capsys.readouterr().err
    # Drawing into the fresh copy works (flow-style `areas: []` becomes a list).
    save_area(cfg_path, "yard", [(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)], alarm=True)
    assert [a.name for a in load_config(cfg_path).areas] == ["yard"]
    # Never overwritten afterwards.
    assert ensure_config(cfg_path) is False
    assert [a.name for a in load_config(cfg_path).areas] == ["yard"]


def test_gitignore_keeps_user_config_untracked():
    root = EXAMPLE.parent
    assert "config.yaml" in (root / ".gitignore").read_text().splitlines()


def test_missing_settings_lists_new_stock_keys(tmp_path):
    shutil.copy(EXAMPLE, tmp_path / "config.example.yaml")
    cfg_path = make_user_config(tmp_path / "config.yaml")
    assert missing_settings(cfg_path) == []
    text = cfg_path.read_text().replace("  fps: 30\n", "").replace("events:\n", "old_events:\n", 1)
    text = text.replace("old_events:", "# removed\nzz_unused:")  # whole section gone
    cfg_path.write_text(text)
    missing = missing_settings(cfg_path)
    assert "recording.fps" in missing and "events" in missing


# -- yardwatch-check -------------------------------------------------------------

def test_volume_parsing():
    err = "[Parsed_volumedetect_0] mean_volume: -35.2 dB\n[Parsed_volumedetect_0] max_volume: -4.0 dB\n"
    assert check._volume(err) == (-35.2, -4.0)
    assert check._volume("max_volume: -inf dB")[1] == float("-inf")
    assert check._volume("nothing") == (None, None)


def test_audio_device_listing(monkeypatch):
    out = """[AVFoundation indev @ 0x1] AVFoundation video devices:
[AVFoundation indev @ 0x1] [0] HD Pro Webcam C920
[AVFoundation indev @ 0x1] [1] Capture screen 0
[AVFoundation indev @ 0x1] AVFoundation audio devices:
[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone
[AVFoundation indev @ 0x1] [1] HD Pro Webcam C920
"""
    monkeypatch.setattr(check, "_ffmpeg", lambda *a, **k: type("P", (), {"stderr": out})())
    assert check.audio_devices() == ["MacBook Pro Microphone", "HD Pro Webcam C920"]


def test_check_config_states(tmp_path):
    shutil.copy(EXAMPLE, tmp_path / "config.example.yaml")
    fresh = tmp_path / "config.yaml"
    assert check.check_config(fresh, load_config(fresh)).status == check.FAIL  # no alarm area
    make_user_config(fresh)
    assert check.check_config(fresh, load_config(fresh)).status == check.PASS
    fresh.write_text(fresh.read_text().replace("  fps: 30\n", ""))
    r = check.check_config(fresh, load_config(fresh))
    assert r.status == check.WARN and "recording.fps" in r.hint


def test_microphone_skipped_for_files(tmp_path):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    r = check.check_microphone(parse_source("clip.mp4"), cfg)
    assert r.status == check.SKIP


def test_alarm_skip_and_missing_sound(tmp_path):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    assert check.check_alarm(cfg, "skip").status in (check.SKIP, check.FAIL)
    cfg.alarm.sound_file = tmp_path / "nope.wav"
    assert check.check_alarm(cfg, "skip").status == check.FAIL


def test_report_exit_code():
    r = check.Report(2)
    r.done("a", check.Result(check.PASS, "ok"))
    r.done("b", check.Result(check.WARN, "meh"))
    assert r.summary() == 0
    r.done("c", check.Result(check.FAIL, "bad"))
    assert r.summary() == 1


class _FakeLiveSource:
    """Feeds synthetic frames to on_frame like the camera reader thread does."""

    def __init__(self, spec, cfg, on_frame=None):
        self.on_frame = on_frame
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        i = 0
        while not self._stop.is_set():
            img = np.full((240, 320, 3), (i * 7) % 255, np.uint8)
            self.on_frame(img)
            i += 1
            time.sleep(1 / 30)

    def close(self):
        self._stop.set()


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_check_recording_makes_clip_with_sound(tmp_path, monkeypatch):
    import yardwatch.recorder as recorder_mod
    import yardwatch.source as source_mod

    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.recording.fps = 15
    monkeypatch.setattr(source_mod, "LiveSource", _FakeLiveSource)
    tone = ["-readrate", "1", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    monkeypatch.setattr(recorder_mod, "SegmentRecorder",
                        functools.partial(recorder_mod.SegmentRecorder, audio_input=tone))
    r = check.check_recording(parse_source(0), cfg, tmp_path / "tests", seconds=3)
    assert r.status == check.PASS, r
    assert "video and sound" in r.detail
    assert list((tmp_path / "tests").glob("check-*.mp4"))
    assert not (tmp_path / "tests" / ".buffer-check").exists()


# -- walk test ---------------------------------------------------------------------

def test_eventlog_test_tag_and_report_filter(tmp_path):
    log = EventLog(tmp_path, extra={"test": True}, keep=True)
    now = datetime(2026, 12, 15, 10, 0, 0)
    log.emit("alarm_start", now, people=1)
    assert log.records == [{"ts": "2026-12-15T10:00:00", "type": "alarm_start", "people": 1, "test": True}]
    EventLog(tmp_path).emit("alarm_start", now, people=2)
    events = read_events(tmp_path, "2026-12-15")
    assert [e.get("test", False) for e in events] == [True, False]


def test_report_skips_test_events(tmp_path, capsys):
    from yardwatch import report

    cfg_path = make_user_config(tmp_path / "config.yaml")
    folder = load_config(cfg_path).events.folder
    day = datetime.now().replace(microsecond=0)
    EventLog(folder, extra={"test": True}).emit("alarm_start", day, people=1, visits=[])
    report.main(["--config", str(cfg_path), "--no-legend"])
    assert "No events" in capsys.readouterr().out


def _walk_records(alarm: bool):
    recs = [
        {"ts": "2026-12-15T10:00:00", "type": "visit_start", "visit": "v1", "track": 4, "area": "street"},
        {"ts": "2026-12-15T10:00:02", "type": "area_enter", "visit": "v1", "area": "yard"},
    ]
    if alarm:
        recs += [
            {"ts": "2026-12-15T10:00:03", "type": "alarm_start", "people": 1, "snapshot": "s.jpg"},
            {"ts": "2026-12-15T10:00:15", "type": "alarm_end", "duration_s": 12.0},
            {"ts": "2026-12-15T10:00:25", "type": "clip_saved", "clip": "recordings/tests/x.mp4", "duration_s": 30},
        ]
    return recs


def test_walk_test_summary(tmp_path, capsys):
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    assert print_walk_test(_walk_records(alarm=True), cfg) == 0
    out = capsys.readouterr().out
    assert "#4 entered yard (alarm area)" in out and "PASS" in out and "clip saved" in out
    assert print_walk_test(_walk_records(alarm=False), cfg) == 1
    assert "NO ALARM" in capsys.readouterr().out
    assert print_walk_test([], cfg) == 1
    assert "nobody was detected" in capsys.readouterr().out


def test_walk_test_end_to_end_on_video(tmp_path):
    """Full pipeline on a video with a person: chirp alarm muted, test-tagged
    events, clip under recordings/tests, run stops by itself after the alarm."""
    import cv2
    from ultralytics.utils import ASSETS

    from yardwatch.app import run

    bus = cv2.imread(str(Path(ASSETS) / "bus.jpg"))  # people standing on the pavement
    h, w = bus.shape[:2]
    video = tmp_path / "walk.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    blank = np.full_like(bus, 90)
    for i in range(200):  # 20 s: 2 s empty, 6 s people, then empty
        vw.write(bus if 20 <= i < 80 else blank)
    vw.release()

    cfg_path = make_user_config(tmp_path / "config.yaml")
    cfg = load_config(cfg_path)
    cfg.source = str(video)
    cfg.alarm.duration_seconds = 2
    cfg.alarm.max_duration_seconds = 0
    cfg.recording.post_roll_seconds = 2
    stop = threading.Event()
    assert run(cfg, show=False, mute=True, stop=stop, walk_test=True) == 0

    day = datetime.now().strftime("%Y-%m-%d")
    events = read_events(cfg.events.folder, day)
    assert events and all(e.get("test") is True for e in events)
    assert any(e["type"] == "alarm_start" for e in events)
    # Stopped by itself well before the end of the 20 s video.
    stop_ev = [e for e in events if e["type"] == "run_stop"][0]
    assert list((cfg.recording.folder / "tests").rglob("*.mp4"))
    assert not [p for p in cfg.recording.folder.glob("20*") if p.is_dir()]  # nothing in real folders
    assert list((cfg.snapshots.folder / "tests").glob("*.jpg"))
    assert stop_ev["triggers"] == 1


def test_retention_also_cleans_test_clips(tmp_path):
    old = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    d = tmp_path / "tests" / old
    d.mkdir(parents=True)
    (d / "x.mp4").write_bytes(b"0")
    assert prune_recordings(tmp_path, retention_days=14, max_total_gb=20) == 1
    assert not d.exists()
