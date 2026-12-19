"""Cameras on the network: reconnecting, recording, outages, and hiding passwords."""

import json
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from yardwatch import app, recorder, source
from yardwatch.alarm import Alarm
from yardwatch.config import CaptureConfig, RecordingConfig, load_config
from yardwatch.events import EventLog, WallClock, read_events
from yardwatch.outage import CAMERA, SIREN, Outage
from yardwatch.recorder import SegmentRecorder
from yardwatch.report import outages, render_day
from yardwatch.source import Frame, LiveSource, LiveView, explain_stream, parse_source, redact_text

from conftest import make_user_config
from test_pi import wait_for

DAY = datetime(2026, 12, 15)


# -- passwords ---------------------------------------------------------------------


@pytest.mark.parametrize("text, shown", [
    ("rtsp://me:hunter2@pi:8554/cam", "rtsp://***@pi:8554/cam"),
    ("rtsp://me:hun@ter2@pi/cam", "rtsp://***@pi/cam"),
    ("Error opening input 'rtsp://me:hunter2@pi/cam': 401", "Error opening input 'rtsp://***@pi/cam': 401"),
    ("http://pi/cam.mjpg?user=me&password=hunter2&x=1", "http://pi/cam.mjpg?user=me&password=***&x=1"),
    ("rtsp://pi/cam", "rtsp://pi/cam"),
    ("mail me@home about it", "mail me@home about it"),
])
def test_redact(text, shown):
    assert redact_text(text) == shown


# -- reading frames ------------------------------------------------------------------


class FakeCapture:
    """`script`: what successive reads do; a number is a pause in seconds."""

    def __init__(self, script, opened=True):
        self.script, self.opened = list(script), opened

    def isOpened(self):  # noqa: N802
        return self.opened

    def read(self):
        time.sleep(0.01)
        item = self.script.pop(0) if self.script else False
        if item is False:
            return False, None
        if isinstance(item, tuple):  # (wait, value): a picture after a wait
            time.sleep(item[0])
            item = item[1]
        return True, np.full((4, 4, 3), item, np.uint8)

    def release(self):
        pass

    def get(self, _):
        return 0


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setattr(source, "explain_stream", lambda *a, **k: "explained")
    made = []

    def make(*captures, cls=LiveSource, **cfg):
        left = list(captures)
        monkeypatch.setattr(source, "open_capture",
                            lambda *a: left.pop(0) if left else FakeCapture([], opened=False))
        cfg = {"reconnect_initial_backoff_seconds": 0.05, "reconnect_max_backoff_seconds": 0.1, **cfg}
        s = cls(parse_source("rtsp://me:hunter2@pi/cam"), CaptureConfig(**cfg))
        made.append(s)
        return s

    yield make
    for s in made:
        (s.release if isinstance(s, LiveView) else s.close)()


def read_for(s, seconds, idle=0.02):
    stop, seen = threading.Event(), []
    end = time.monotonic() + seconds
    for frame in s.frames(stop, idle=idle):
        seen.append(None if frame is None else int(frame.image[0, 0, 0]))
        if time.monotonic() > end:
            stop.set()
    return seen


def test_tells_the_loop_when_no_frames_come_and_reconnects(stream, caplog):
    s = stream(FakeCapture([1] * 5), FakeCapture([], opened=False), FakeCapture([2] * 200))
    seen = read_for(s, 1.0)
    assert 1 in seen and 2 in seen
    assert None in seen[seen.index(1):seen.index(2)]
    assert "hunter2" not in caplog.text and caplog.text.count("explained") == 1


def test_an_old_picture_after_a_stall_does_not_count_as_the_camera_being_back(stream):
    s = stream(FakeCapture([1, 1, (0.6, 99)]), FakeCapture([2] * 200), read_timeout_seconds=0.5)
    seen = read_for(s, 1.2)
    assert 2 in seen and 99 not in seen


def test_a_slow_read_of_a_local_camera_is_not_a_stall(monkeypatch):
    captures = [FakeCapture([1, (0.6, 2)] + [3] * 200)]
    monkeypatch.setattr(source, "open_capture", lambda *a: captures.pop(0))
    s = LiveSource(parse_source(0), CaptureConfig(read_timeout_seconds=0.5))
    try:
        assert 3 in read_for(s, 1.2)
    finally:
        s.close()


def test_live_view_gives_the_newest_frame_after_a_pause(stream):
    view = stream(FakeCapture(range(1, 250)), cls=LiveView)
    assert view.isOpened()
    time.sleep(0.5)  # somebody is drawing
    view.read()
    ok, image = view.read()
    assert ok and image[0, 0, 0] > 15


def test_live_view_of_a_missing_camera_gives_up(stream):
    assert not stream(cls=LiveView, open_timeout_seconds=0.3).isOpened()


def test_explains_what_is_wrong(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert "nothing is listening" in explain_stream(f"rtsp://me:hunter2@127.0.0.1:{port}/cam")
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        for error, words in (("401 Unauthorized", "refuses the user name"), ("404 Not Found", "no video at '/cam'"),
                             ("bad rtsp://me:hunter2@x/cam", "***@x")):
            monkeypatch.setattr(source.subprocess, "run",
                                lambda *a, **k: subprocess.CompletedProcess(a, 1, "", error))
            text = explain_stream(f"rtsp://me:hunter2@127.0.0.1:{port}/cam")
            assert words in text and "hunter2" not in text
    assert "not a valid" in explain_stream("rtsp://me:hunter2@pi:nonsense/cam")


# -- recording -----------------------------------------------------------------------


class Stream:
    """A live MPEG-TS stream over TCP from a real ffmpeg: picture and tone."""

    def __init__(self, keyframe_every=1):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url, self.keyframe_every = f"tcp://127.0.0.1:{self.port}", keyframe_every
        self.start()

    def start(self):
        self.proc = subprocess.Popen([
            "ffmpeg", "-v", "error", "-nostdin", "-re", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=20",
            "-re", "-f", "lavfi", "-i", "sine=sample_rate=48000", "-c:v", "mpeg2video", "-g",
            str(20 * self.keyframe_every), "-sc_threshold", "1000000000", "-c:a", "aac", "-f", "mpegts",
            f"{self.url}?listen=1"], stderr=subprocess.DEVNULL)

    def end(self):
        self.proc.send_signal(signal.SIGCONT)
        self.proc.kill()
        self.proc.wait()


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def pull(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "STALL_SECONDS", 1.5)
    monkeypatch.setattr(recorder, "MAX_BACKOFF_SECONDS", 1.0)
    made = []

    def make(keyframe_every=1, **cfg):
        s = Stream(keyframe_every)
        cfg = RecordingConfig(**{"segment_seconds": 1, "buffer_seconds": 30, **cfg})
        r = SegmentRecorder(cfg, tmp_path / ".buffer", mode="pull", url=s.url)
        made.append((s, r))
        return s, r

    yield make
    for s, r in made:
        s.end()
        r.close()


def probe(path, what):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", what, "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@needs_ffmpeg
def test_stream_clip_keeps_the_whole_pre_roll(pull, tmp_path):
    s, r = pull(keyframe_every=3)  # a piece can only start on a keyframe
    assert r.down_since is not None  # until something is written
    assert wait_for(lambda: len(r.segments()) >= 3, 20)
    assert r.down_since is None
    pieces = r.segments()
    path = r.clip(pieces[0].start, pieces[0].end, tmp_path / "first.mp4")[0]
    first, last = r.span(path)  # really as long as it says, though connecting took a while
    assert last - first == pytest.approx(float(probe(path, "format=duration")["format"]["duration"]), abs=0.2)
    start, end = pieces[1].start + 1.5, pieces[2].end - 0.5
    paths = r.clip(start, end, tmp_path / "clip.mp4")
    first, last = r.span(paths[0])
    assert first <= start and last == pytest.approx(end, abs=0.01)
    info = probe(paths[0], "stream=codec_type:format=duration")
    assert sorted(x["codec_type"] for x in info["streams"]) == ["audio", "video"]
    # Not cut short: the piece before `start` is in it from its keyframe on.
    assert float(info["format"]["duration"]) >= end - start


@needs_ffmpeg
@pytest.mark.parametrize("offset, shown, frames", [(0, 0, 80), (0.5, 0, 80), (2.0, 2, 40), (2.7, 2, 40)])
def test_clip_starts_on_the_keyframe_before_even_with_frames_out_of_order(tmp_path, offset, shown, frames):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=20", "-t", "4", "-c:v",
                    "mpeg2video", "-bf", "2", "-g", "20", "-sc_threshold", "1000000000", str(tmp_path / "a.ts")],
                   check=True)
    r = SegmentRecorder(RecordingConfig(), tmp_path / "buffer")
    try:
        start, cut = recorder._keyframe_before(tmp_path / "a.ts", offset)
        assert start == pytest.approx(shown, abs=0.06) and cut <= start
        piece = recorder.Segment(tmp_path / "a.ts", 100.0, 104.0, 1)
        assert r._concat([piece], 100.0 + offset, 104.2, tmp_path / "clip.mp4")
    finally:
        r.close()
    info = probe(tmp_path / "clip.mp4", "stream=nb_frames")
    assert int(info["streams"][0]["nb_frames"]) == pytest.approx(frames, abs=4)


@needs_ffmpeg
def test_stream_without_sound_if_audio_is_off(pull, tmp_path):
    _, r = pull(audio=False)
    assert wait_for(lambda: len(r.segments()) >= 2, 15)
    a = r.segments()
    path = r.clip(a[0].start, a[-1].end, tmp_path / "clip.mp4")[0]
    assert [x["codec_type"] for x in probe(path, "stream=codec_type")["streams"]] == ["video"]


@needs_ffmpeg
def test_recording_recovers_from_a_stalled_stream_and_a_lost_one(pull):
    s, r = pull()
    assert wait_for(lambda: len(r.segments()) >= 2, 15)
    for lose in (lambda: s.proc.send_signal(signal.SIGSTOP), lambda: s.proc.kill()):
        before = max(p.session for p in r.segments())
        lose()  # the first one stays connected and silent: nothing reports an error
        assert wait_for(lambda: r.down_since is not None, 10)
        s.end()
        s.start()
        assert wait_for(lambda: r.down_since is None and max(p.session for p in r.segments()) > before, 20)


@pytest.fixture
def fake_ffmpeg(tmp_path, monkeypatch):
    """A recorder whose ffmpeg is `command`, or that can't be started while it is an error."""
    real, made = subprocess.Popen, []

    def make(command):
        def popen(_cmd, *a, **k):
            if isinstance(command[0], OSError):
                raise command[0]
            return real(command[0], *a, **k)

        monkeypatch.setattr(recorder.subprocess, "Popen", popen)
        made.append(SegmentRecorder(RecordingConfig(), tmp_path / ".buffer", mode="pull", url="rtsp://me:hunter2@pi/x"))
        return made[-1]

    yield make
    for r in made:
        for s in r._sessions:
            s.proc.kill()
        r.close()


def test_recording_survives_a_full_disk(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(recorder, "MAX_BACKOFF_SECONDS", 0.2)
    command = [OSError(28, "No space left on device")]
    r = fake_ffmpeg(command)
    time.sleep(0.3)
    assert r._thread.is_alive() and r.down_since is not None
    command[0] = [sys.executable, "-c", "open('seg_000000.ts', 'w').write('x'); import time; time.sleep(30)"]
    assert wait_for(lambda: r.down_since is None, 5)


@pytest.mark.parametrize("current, sessions", [(980058, 2), (3400000, 1)])
def test_connects_again_when_the_streams_clock_jumps_back(fake_ffmpeg, current, sessions):
    line = (f"[vost#0:0/copy @ 0x1] Non-monotonic DTS; previous: 3410381, current: {current}; changing to 3410382. "
            "This may result in incorrect timestamps in the output file.")
    r = fake_ffmpeg([[sys.executable, "-c", "import signal, sys, time; open('seg_000000.ts', 'w').write('x');"
                      "signal.signal(signal.SIGINT, signal.SIG_DFL);"  # like ffmpeg, also in a background job
                      f"print({line!r}, file=sys.stderr, flush=True); time.sleep(30)"]])
    if sessions > 1:
        assert wait_for(lambda: r._session_counter >= sessions, 8)  # long before STALL_SECONDS
    else:
        time.sleep(3)
        assert r._session_counter == 1


def test_ending_a_stalled_recording_does_not_hold_up_the_loop(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(recorder, "START_SECONDS", 0.5)
    r = fake_ffmpeg([[sys.executable, "-c",
                      "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(30)"]])
    worst, end = 0.0, time.monotonic() + 2.5
    while time.monotonic() < end:
        started = time.monotonic()
        r.prune(0)  # what the detection loop calls every 2 s
        worst = max(worst, time.monotonic() - started)
        time.sleep(0.05)
    assert worst < 0.5


# -- telling the owner ---------------------------------------------------------------


def test_outage_is_reported_once_after_a_grace_time_and_when_it_ends(tmp_path):
    log = EventLog(tmp_path)
    wall = WallClock(live=False, start=DAY.replace(hour=23, minute=59))
    o = Outage(CAMERA, log, wall, grace=5)
    o.update(10, 8)
    o.update(11, None)  # a hiccup: nobody needs to know
    assert o.text == "" and not list(tmp_path.glob("*"))
    for t in range(20, 120):
        o.update(float(t), 18.0, "why")
    assert o.text == "CAMERA LOST: not watching since 23:59:18 (why)"
    o.update(120, None)
    assert o.text == ""
    first, second = (read_events(tmp_path, f"2026-12-{d}") for d in (15, 16))
    assert [e["type"] for e in first] == ["outage_start"] and "carried_over" not in first[0]
    assert [e["type"] for e in second] == ["outage_start", "outage_end"] and second[0]["carried_over"]
    assert second[1]["duration_s"] == 102


def ev(hm, type_, **k):
    return {"ts": f"2026-12-15T{hm}:00", "type": type_, **k}


def test_report_shows_outages():
    events = [
        ev("08:00", "run_start"),
        ev("09:01", "outage_start", what="camera", start="2026-12-15T09:00:00"),
        ev("09:30", "outage_end", what="camera", start="2026-12-15T09:00:00"),
        ev("10:00", "siren_fallback", reason="pi doesn't answer"),
        ev("11:00", "outage_start", what="siren", start="2026-12-15T11:00:00"),
        ev("12:00", "run_start"),  # the first run crashed
        ev("13:00", "outage_start", what="recording", start="2026-12-15T13:00:00"),
        ev("14:00", "run_stop"),
    ]
    text = render_day(events, DAY.date(), Path("."))
    assert "- **Camera offline** (nothing detected): 09:00:00–09:30:00" in text
    assert "Remote siren down: 11:00:00–crash" in text
    assert "- **Not recording**: 13:00:00–14:00:00" in text
    assert "10:00:00 (pi doesn't answer)" in text
    still = [ev("00:00", "outage_start", what="camera", start="2026-12-14T20:00:00", carried_over=True)]
    assert outages(still) == [("camera", "00:00:00–end of log")]


class NoFrames:
    """A camera that delivers some pictures, then goes quiet, then comes back."""

    is_live = True

    def __init__(self, pattern):
        self.pattern = pattern

    def frames(self, stop, idle=None):
        for i, there in enumerate(self.pattern):
            time.sleep(0.02)
            yield Frame(i, np.zeros((200, 320, 3), np.uint8), time.monotonic()) if there else None

    def close(self):
        pass


class Siren(Alarm):
    problem = ""

    def trigger(self, event): ...
    def extend(self, seconds): ...
    def stop(self): ...


@pytest.fixture
def run(tmp_path, monkeypatch):
    from test_arming import FakeDetector

    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    siren, shown = Siren(), []
    monkeypatch.setattr("yardwatch.detector.PersonDetector", FakeDetector)
    monkeypatch.setattr("yardwatch.outage.GRACE_SECONDS", {"camera": 0.2, "recording": 0.2, "siren": 0.2})
    monkeypatch.setattr(app, "build_alarm", lambda *a: siren)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda _, img: shown.append(img.copy()))

    def go(pattern, keys=None):
        keys = keys or {}
        monkeypatch.setattr(cv2, "waitKey", lambda _: keys.get(len(shown), -1))
        monkeypatch.setattr(app, "open_source", lambda *a, **k: NoFrames(pattern))
        app.run(cfg, show=True, mute=True, no_record=True, stop=threading.Event())
        events = [e for p in sorted(cfg.events.folder.glob("*.jsonl")) for e in read_events(cfg.events.folder, p.stem)]
        return events, shown

    return go, siren


def test_lost_camera_shows_in_preview_and_events(run):
    go, _ = run
    events, shown = go([1] * 10 + [0] * 30 + [1] * 5)
    assert [(e["type"], e["what"]) for e in events if "outage" in e["type"]] == [
        ("outage_start", CAMERA), ("outage_end", CAMERA)]
    red = lambda img: int(((img[..., 2] > 150) & (img[..., 1] < 60) & (img[..., 0] < 60)).sum())
    assert red(shown[38]) > red(shown[5]) + 500 and red(shown[44]) < red(shown[38])


def test_preview_keys_work_before_the_first_frame(run):
    go, _ = run
    events, shown = go([0] * 50, keys={5: ord("a"), 20: ord("q")})
    assert [e["armed"] for e in events if e["type"] == "arm_state"] == [False]
    assert len(shown) == 20


def test_siren_trouble_is_an_outage(run):
    go, siren = run
    siren.problem = "pi doesn't answer"
    events, _ = go([1] * 30)
    found = [e for e in events if e["type"] == "outage_start"]
    assert [(e["what"], e["reason"]) for e in found] == [(SIREN, "pi doesn't answer")]
