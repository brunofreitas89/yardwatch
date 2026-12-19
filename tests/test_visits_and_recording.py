import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from yardwatch.config import RecordingConfig
from yardwatch.events import EventLog, WallClock, read_events
from yardwatch.recorder import ClipManager, SegmentRecorder, prune_recordings
from yardwatch.report import render_day
from yardwatch.visits import VisitTracker

T0 = datetime(2026, 12, 14, 14, 0, 0).astimezone()


def det(*tracks):
    """tracks: (track_id, xyxy) pairs."""
    if not tracks:
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=np.array([b for _, b in tracks], dtype=np.float32),
        class_id=np.zeros(len(tracks), dtype=int),
        confidence=np.full(len(tracks), 0.8, dtype=np.float32),
        tracker_id=np.array([t for t, _ in tracks]),
    )


@pytest.fixture
def setup(tmp_path):
    events = EventLog(tmp_path / "events")
    wall = WallClock(live=False, start=T0)
    tracker = VisitTracker(
        events, wall, thumbs_dir=lambda d: tmp_path / "thumbs",
        visit_end_seconds=5, min_visit_checks=3, area_debounce_checks=2,
    )
    frame = np.zeros((500, 1000, 3), np.uint8)
    return tracker, events, tmp_path, frame


def feed(tracker, frame, ts, tracks_with_areas):
    """tracks_with_areas: list of (track, area, in_alarm)."""
    d = det(*[(t, [100, 100, 160, 300]) for t, _, _ in tracks_with_areas])
    labels = [a for _, a, _ in tracks_with_areas]
    alarm = np.array([x for _, _, x in tracks_with_areas], dtype=bool)
    tracker.update(ts, d, labels, alarm, frame)


def events_of(tmp_path):
    return read_events(tmp_path / "events", "2026-12-14")


def test_short_blip_is_not_a_visit(setup):
    tracker, _, tmp_path, frame = setup
    feed(tracker, frame, 0.0, [(1, None, False)])
    feed(tracker, frame, 0.1, [(1, None, False)])
    tracker.update(10.0, sv.Detections.empty(), [], np.zeros(0, bool))
    assert events_of(tmp_path) == []
    assert not tracker.anyone_present


def test_visit_path_area_times_and_events(setup):
    tracker, _, tmp_path, frame = setup
    t = 0.0
    seq = [("street", False)] * 5 + [("yard", True)] * 10 + [("porch", True)] * 5 + [("yard", True)] * 3
    for area, alarm in seq:
        feed(tracker, frame, t, [(7, area, alarm)])
        t += 1.0
    assert tracker.anyone_present
    tracker.update(t + 10, sv.Detections.empty(), [], np.zeros(0, bool))
    ev = events_of(tmp_path)
    types = [e["type"] for e in ev]
    assert types[0] == "visit_start" and types[-1] == "visit_end"
    start = ev[0]
    assert start["area"] == "street" and start["ts"].startswith("2026-12-14T14:00:00")
    end = ev[-1]
    assert end["path"] == ["street", "yard", "porch", "yard"]
    assert end["duration_s"] == 22.0
    # Area changes are committed after 2 checks, so 1 s of each new area is
    # still counted to the previous one.
    assert end["area_seconds"] == {"street": 6.0, "yard": 11.0, "porch": 5.0}
    assert end["alarm_area_s"] == 17.0
    assert Path(end["thumbnail"]).exists()
    enters = [e["area"] for e in ev if e["type"] == "area_enter"]
    assert enters == ["yard", "porch", "yard"]


def test_area_flicker_is_debounced(setup):
    tracker, _, tmp_path, frame = setup
    areas = ["yard", "yard", "yard", "porch", "yard", "porch", "yard", "yard"]
    for i, a in enumerate(areas):
        feed(tracker, frame, i * 0.1, [(3, a, False)])
    tracker.close_all()
    end = events_of(tmp_path)[-1]
    assert end["path"] == ["yard"]
    assert not any(e["type"] == "area_enter" for e in events_of(tmp_path))


def test_two_people_get_separate_visits(setup):
    tracker, _, tmp_path, frame = setup
    for i in range(4):
        feed(tracker, frame, i * 0.1, [(1, "yard", True), (2, None, False)])
    assert len(tracker.active()) == 2
    ids = tracker.visit_ids(det((1, [0, 0, 1, 1]), (2, [0, 0, 1, 1])), np.array([True, False]))
    assert len(ids) == 1 and ids[0].endswith("-1")
    tracker.mark_alarmed(ids)
    tracker.close_all()
    ends = {e["track"]: e for e in events_of(tmp_path) if e["type"] == "visit_end"}
    assert ends[1]["alarm"] is True and ends[2]["alarm"] is False


def test_visit_ends_after_timeout_and_returning_track_is_new_visit(setup):
    tracker, _, tmp_path, frame = setup
    for i in range(3):
        feed(tracker, frame, float(i), [(5, "yard", False)])
    tracker.update(4.9, sv.Detections.empty(), [], np.zeros(0, bool))
    assert tracker.anyone_present  # 2.9 s gap < 5 s
    tracker.update(7.0, sv.Detections.empty(), [], np.zeros(0, bool))
    assert not tracker.anyone_present
    for i in range(3):
        feed(tracker, frame, 20.0 + i, [(5, "yard", False)])
    tracker.close_all()
    ends = [e for e in events_of(tmp_path) if e["type"] == "visit_end"]
    assert len(ends) == 2 and ends[0]["visit"] != ends[1]["visit"]


# -- clip manager --------------------------------------------------------------


class FakeRecorder:
    live = True

    def __init__(self):
        self.clips = []
        self.pruned = []
        self.closed_flag = False

    def feed(self, image):
        pass

    def covers(self, end):
        return True

    @property
    def closed(self):
        return self.closed_flag

    def clip(self, start, end, out):
        self.clips.append((start, end, out))
        return [out]

    def span(self, path):
        return None

    def prune(self, keep_from):
        self.pruned.append(keep_from)

    def close(self):
        self.closed_flag = True


def make_manager(tmp_path, **kw):
    cfg = RecordingConfig(pre_roll_seconds=5, post_roll_seconds=10, max_clip_seconds=600, **kw)
    rec = FakeRecorder()
    events = EventLog(tmp_path / "events")
    cm = ClipManager(rec, cfg, WallClock(live=False, start=T0), events, tmp_path / "rec")
    return cm, rec


def test_clip_covers_pre_and_post_roll(tmp_path):
    cm, rec = make_manager(tmp_path)
    for t in range(0, 100):
        ts = t * 0.5
        cm.update(ts, 20 <= ts < 30, ["v1"] if 20 <= ts < 30 else [])
    cm.close(50.0)
    assert len(rec.clips) == 1
    start, end, out = rec.clips[0]
    assert start == 15.0 and end == pytest.approx(39.5)
    ev = [e for e in read_events(tmp_path / "events", "2026-12-14") if e["type"] == "clip_saved"]
    assert ev[0]["visits"] == ["v1"] and ev[0]["clip"] == str(out)


def test_person_returning_within_post_roll_is_same_clip(tmp_path):
    cm, rec = make_manager(tmp_path)
    present = lambda ts: 10 <= ts < 15 or 20 <= ts < 25  # 5 s gap < 10 s post-roll
    for t in range(0, 200):
        cm.update(t * 0.25, present(t * 0.25), ["v"] if present(t * 0.25) else [])
    cm.close(50.0)
    assert len(rec.clips) == 1


def test_long_incident_is_split(tmp_path):
    cm, rec = make_manager(tmp_path)
    cm.cfg.max_clip_seconds = 60
    for t in range(0, 150):
        cm.update(float(t), True, ["v"])
    cm.close(150.0)
    assert len(rec.clips) == 3
    assert rec.clips[0][1] == rec.clips[1][0]  # parts are contiguous


def test_prune_keeps_footage_of_open_incident(tmp_path):
    cm, rec = make_manager(tmp_path, buffer_seconds=60)
    cm.update(100.0, True, ["v"])  # incident start = 95
    cm.update(300.0, True, ["v"])
    assert rec.pruned[-1] <= 95.0
    cm.close(300.0)


# -- retention -----------------------------------------------------------------


def test_retention_by_age_and_size(tmp_path):
    now = datetime(2026, 12, 30, 12, 0)
    for days_ago in (0, 1, 20):
        d = tmp_path / f"{now - timedelta(days=days_ago):%Y-%m-%d}"
        d.mkdir()
        for i in range(3):
            f = d / f"clip{i}.mp4"
            f.write_bytes(b"x" * 1024)
            mtime = (now - timedelta(days=days_ago, minutes=10 - i)).timestamp()
            os.utime(f, (mtime, mtime))
    (tmp_path / ".buffer").mkdir()
    (tmp_path / ".buffer" / "seg.ts").write_bytes(b"x" * 4096)
    deleted = prune_recordings(tmp_path, retention_days=14, max_total_gb=4 * 1024 / 1024**3, now=now)
    remaining = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.mp4"))
    # 20-day-old folder gone (3 files); then the 2 oldest of the remaining 6 to fit 4 KiB.
    assert deleted == 5
    assert remaining == ["2026-12-29/clip2.mp4", "2026-12-30/clip0.mp4", "2026-12-30/clip1.mp4", "2026-12-30/clip2.mp4"]
    assert (tmp_path / ".buffer" / "seg.ts").exists()


# -- report --------------------------------------------------------------------


def test_report_renders_visits_alarms_and_clips(tmp_path):
    base = tmp_path
    events = [
        {"ts": "2026-12-14T14:00:00+01:00", "type": "run_start"},
        {"ts": "2026-12-14T14:02:00+01:00", "type": "visit_start", "visit": "v1"},
        {"ts": "2026-12-14T14:02:05+01:00", "type": "alarm_start", "visits": ["v1"],
         "snapshot": str(base / "snapshots/a.jpg")},
        {"ts": "2026-12-14T14:02:30+01:00", "type": "alarm_end", "duration_s": 25.0},
        {"ts": "2026-12-14T14:02:40+01:00", "type": "visit_end", "visit": "v1",
         "start": "2026-12-14T14:02:00+01:00", "end": "2026-12-14T14:02:40+01:00", "duration_s": 40.0,
         "path": ["street", "yard"], "area_seconds": {"street": 5.0, "yard": 35.0}, "alarm": True,
         "thumbnail": str(base / "recordings/2026-12-14/thumbs/v1.jpg"), "incidents": ["i1"]},
        {"ts": "2026-12-14T14:02:50+01:00", "type": "clip_saved", "incident": "i1",
         "clip": str(base / "recordings/2026-12-14/i1.mp4"), "duration_s": 55.0, "visits": ["v1"]},
        {"ts": "2026-12-14T18:00:00+01:00", "type": "run_stop"},
    ]
    md = render_day(events, datetime(2026, 12, 14).date(), base)
    assert "Visits: **1** (1 involved in an alarm)" in md
    assert "Alarms: **1**, total siren time 25s" in md
    assert "Monitoring: 14:00:00–18:00:00" in md
    assert "| 14:02:00 | v1 | 40s | street → yard | street 5s, yard 35s | yes | recordings/2026-12-14/i1.mp4 |" in md
    assert "snapshots/a.jpg" in md


def test_report_empty_day():
    assert "No events" in render_day([], datetime(2026, 12, 14).date(), Path("."))


# -- live recorder end to end (needs ffmpeg; synthetic tone instead of a microphone)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_segment_recorder_records_clip_with_audio(tmp_path):
    cfg = RecordingConfig(pre_roll_seconds=1, post_roll_seconds=1, segment_seconds=1, buffer_seconds=10, fps=15)
    rec = SegmentRecorder(
        cfg, tmp_path / ".buffer",
        audio_input=["-readrate", "1", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"],
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < 4.5:
        rec.feed(np.zeros((120, 160, 3), np.uint8))
        time.sleep(1 / 15)
    out = tmp_path / "clip.mp4"
    rec.close()
    paths = rec.clip(t0 + 1.0, t0 + 3.0, out)
    assert paths == [out]
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    )
    kinds = sorted(s["codec_type"] for s in json.loads(probe.stdout)["streams"])
    assert kinds == ["audio", "video"]


def test_seen_at_only_reports_current_sightings(setup):
    tracker, _, _, frame = setup
    for i in range(3):
        feed(tracker, frame, float(i), [(4, "yard", False)])
    assert [v.track_id for v in tracker.seen_at(2.0)] == [4]
    tracker.update(3.0, sv.Detections.empty(), [], np.zeros(0, bool))
    assert tracker.seen_at(3.0) == [] and tracker.anyone_present


@pytest.mark.parametrize("returncode, expected", [(0, ["-thread_queue_size", "512"]), (234, [])])
def test_input_queue_option_only_when_ffmpeg_accepts_it(monkeypatch, returncode, expected):
    # Regression: ffmpeg 9 exits with 234 if the option precedes an input.
    from yardwatch import recorder

    monkeypatch.setattr(recorder.subprocess, "run",
                        lambda *a, **k: recorder.subprocess.CompletedProcess(a, returncode))
    recorder._input_queue_supported.cache_clear()
    try:
        assert recorder._input_queue(512) == expected
    finally:
        recorder._input_queue_supported.cache_clear()
