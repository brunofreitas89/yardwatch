"""The scripts for the Raspberry Pi (pi/). No hardware: canned tool output, a fake
/sys, and a "speaker" that swallows sound."""

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PI = Path(__file__).resolve().parents[1] / "pi"


def load(name):
    spec = importlib.util.spec_from_file_location(f"pi_{name}", PI / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


camera, siren = load("camera"), load("siren")


def wait_for(condition, seconds=3.0):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(condition())


# -- webcam ------------------------------------------------------------------------

C920 = """\
	[0]: 'YUYV' (YUYV 4:2:2)
		Size: Discrete 1280x720
			Interval: Discrete 0.100s (10.000 fps)
	[1]: 'H264' (H.264, compressed)
		Size: Discrete 1280x720
			Interval: Discrete 0.033s (30.000 fps)
	[2]: 'MJPG' (Motion-JPEG, compressed)
		Size: Discrete 640x480
			Interval: Discrete 0.033s (30.000 fps)
		Size: Discrete 1280x720
			Interval: Discrete 0.042s (24.000 fps)
			Interval: Discrete 0.033s (30.000 fps)
"""


def test_formats_and_choice():
    formats = camera.parse_formats(C920)
    assert formats["MJPG"] == {"640x480": 30.0, "1280x720": 30.0} and "1280x720" in formats["H264"]
    assert camera.choose(formats, "1280x720", 30) == ("MJPG", "1280x720", 30)  # not YUYV: only 10 fps
    assert camera.choose(formats, "1920x1080", 15) == ("MJPG", "1280x720", 15)  # the nearest there is
    assert camera.choose({"YUYV": {"640x480": 30.0}}, "1280x720", 30) == ("YUYV", "640x480", 30)
    assert camera.choose({}, "1280x720", 30) is None


@pytest.mark.parametrize("flags, gap", [
    (["K__", "___", "___"] * 20, 0.1),
    (["K__"] + ["___"] * 99, 10.0),  # one keyframe in 10 s: clips could not start
    (["___"] * 10, None),
])
def test_keyframe_gap(flags, gap):
    assert camera.longest_gap(flags, 10 if len(flags) == 100 else 30) == gap


def fake_sys(tmp_path, entries):
    for name, device in entries.items():
        link = tmp_path / "class" / name / "device"
        link.parent.mkdir(parents=True)
        (tmp_path / "devices" / device).mkdir(parents=True, exist_ok=True)
        link.symlink_to(tmp_path / "devices" / device)
    return tmp_path


def test_takes_the_webcams_own_microphone(tmp_path):
    root = fake_sys(tmp_path, {
        "video4linux/video0": "usb1/1-2/1-2:1.0", "sound/card1": "usb1/1-1/1-1:1.0", "sound/card2": "usb1/1-2/1-2:1.2"})
    cards = "card 1: Headset [USB Headset], device 0: x\ncard 2: C920 [HD Pro Webcam C920], device 0: x\n"
    assert camera.find_mic(Path("/dev/video0"), cards, root) == "plughw:CARD=C920,DEV=0"
    assert camera.find_mic(Path("/dev/video9"), cards, root) == ""  # can't tell which: don't guess
    assert camera.find_mic(Path("/dev/video9"), cards.splitlines()[1] + "\n", root) == "plughw:CARD=C920,DEV=0"


def test_ffmpeg_command():
    conf = {"CAMERA": "/dev/cam", "VIDEO": "encode", "MIC": "plughw:CARD=C920", "URL": "rtsp://127.0.0.1:8554/cam"}
    cmd = " ".join(camera.ffmpeg_command(conf, with_mic=True))
    assert "-c:v libx264" in cmd and "-force_key_frames" in cmd and "-c:a aac" in cmd and "-isync 0" in cmd
    cmd = " ".join(camera.ffmpeg_command({**conf, "VIDEO": "copy"}, with_mic=False))
    assert "-input_format h264" in cmd and "-c:v copy" in cmd and "alsa" not in cmd


def publish(tmp_path, monkeypatch, script, mic=""):
    """Run publish() with a stand-in for ffmpeg; returns (exit code, seconds)."""
    monkeypatch.setattr(camera, "STALL_SECONDS", 0.5)
    monkeypatch.setattr(camera, "START_SECONDS", 3.0)
    monkeypatch.setattr(camera.signal, "signal", lambda *_: None)
    (tmp_path / "cam").touch()
    started = time.monotonic()
    code = camera.publish({"CAMERA": str(tmp_path / "cam"), "MIC": mic, "URL": "x"},
                          lambda *_: [sys.executable, "-uc", script])
    return code, time.monotonic() - started


def test_publish_notices_a_webcam_that_stops_sending(tmp_path, monkeypatch, capfd):
    frozen = "import time\nfor i in range(1, 4): print(f'frame={i}', flush=True)\n" \
             "while True: print('frame=3', flush=True); time.sleep(.05)"
    code, took = publish(tmp_path, monkeypatch, frozen)
    assert code == 1 and took < 2.5 and "stopped sending pictures" in capfd.readouterr().err


def test_publish_passes_on_that_ffmpeg_ended(tmp_path, monkeypatch):
    assert publish(tmp_path, monkeypatch, "raise SystemExit(7)")[0] == 7


def test_publish_starts_again_when_the_microphone_comes_back(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(camera, "MIC_CHECK_SECONDS", 0.3)
    answers = iter([False, False, True])
    monkeypatch.setattr(camera, "mic_present", lambda mic: next(answers))
    going = "import time\ni=0\nwhile True: i+=1; print(f'frame={i}', flush=True); time.sleep(.05)"
    code, _ = publish(tmp_path, monkeypatch, going, mic="plughw:CARD=C920")
    err = capfd.readouterr().err
    assert code == 1 and "without sound" in err and "plugged in" in err


def test_publish_goes_on_without_a_microphone_that_does_not_work(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(camera, "mic_present", lambda mic: True)
    monkeypatch.setattr(camera, "MIC_CHECK_SECONDS", 0.2)
    monkeypatch.setattr(camera, "MIC_RETRY_SECONDS", 1.0)
    monkeypatch.setattr(camera.signal, "signal", lambda *_: None)
    (tmp_path / "cam").touch()
    tried = []

    def command(_conf, with_mic):
        tried.append(with_mic)
        going = "import time\ni=0\nwhile True: i+=1; print(f'frame={i}', flush=True); time.sleep(.05)"
        return [sys.executable, "-uc", "raise SystemExit('Device or resource busy')" if with_mic else going]

    started = time.monotonic()
    assert camera.publish({"CAMERA": str(tmp_path / "cam"), "MIC": "plughw:CARD=C920", "URL": "x"}, command) == 1
    assert tried == [True, False] and time.monotonic() - started > 1.0  # then MediaMTX starts it afresh
    assert "trying the microphone again" in capfd.readouterr().err


def test_publish_without_webcam(tmp_path, capsys):
    assert camera.publish({"CAMERA": str(tmp_path / "gone"), "URL": "x"}) == 1
    assert "not connected" in capsys.readouterr().err


# -- speaker -----------------------------------------------------------------------


def test_finds_speakers_best_first(tmp_path):
    root = fake_sys(tmp_path, {"sound/card0": "platform/hdmi0", "sound/card1": "platform/hdmi1",
                               "sound/card2": "usb1/1-1/1-1:1.0"})
    for port, status in (("A-1", "disconnected"), ("A-2", "connected")):
        (root / f"class/drm/card1-HDMI-{port}").mkdir(parents=True)
        (root / f"class/drm/card1-HDMI-{port}/status").write_text(status + "\n")
    aplay = ("card 0: vc4hdmi0 [vc4-hdmi-0], device 0: x\ncard 1: vc4hdmi1 [vc4-hdmi-1], device 0: x\n"
             "card 2: Device [USB Audio Device], device 0: x\n")
    found = siren.find_speakers(aplay, root)
    assert [(kind, name) for kind, name, _ in found] == [
        ("USB", "sysdefault:CARD=Device"), ("HDMI", "sysdefault:CARD=vc4hdmi1")]  # no screen on HDMI 1
    assert siren.find_speakers("", root) == []


def test_speaker_unplugged(tmp_path):
    (tmp_path / "Device").mkdir()
    assert siren.speaker_problem("sysdefault:CARD=Device", tmp_path) == ""
    assert "not connected" in siren.speaker_problem("sysdefault:CARD=Gone", tmp_path)
    assert siren.speaker_problem("") and siren.speaker_problem("bluealsa", tmp_path) == ""


SWALLOW = [sys.executable, "-c", "import sys\nwhile sys.stdin.buffer.raw.read(65536): pass"]


@pytest.fixture
def player():
    made = []

    def make(command=SWALLOW):
        sounds = siren.load_tones(PI.parent / "sounds" / "alarm.wav")
        p = siren.Player("fake", sounds, command, turn_up=lambda speaker: None)
        made.append(p)
        return p

    yield make
    for p in made:
        p.off()


def test_siren_ends_by_itself_unless_renewed(player):
    p = player()
    p.on("siren", 0.6, 0.5, 60, "a")
    assert wait_for(lambda: p.sounding)
    for _ in range(4):
        time.sleep(0.3)
        p.on("siren", 0.6, 0.5, 60, "a")
    assert p.sounding  # 1.2 s in
    assert wait_for(lambda: not p.sounding, 1.5)


def test_off_is_prompt_and_only_for_its_own_alarm(player):
    p = player()
    p.on("siren", 30, 1, 0, "a")
    assert wait_for(lambda: p.sounding)
    p.off("another")
    time.sleep(0.2)
    assert p.sounding
    started = time.monotonic()
    p.off("a")
    assert wait_for(lambda: not p.sounding) and time.monotonic() - started < 0.5


def test_longest_duration_holds_however_often_it_is_renewed(player):
    p = player()
    started = time.monotonic()
    while time.monotonic() - started < 2:
        p.on("siren", 5, 1, 1.0, "a")
        time.sleep(0.05)
        if time.monotonic() - started > 1.5:
            assert not p.sounding
    p.on("siren", 5, 1, 1.0, "b")  # a new alarm has its own time
    assert wait_for(lambda: p.sounding)


def test_a_late_or_repeated_on_cannot_bring_an_alarm_back(player):
    p = player()
    p.on("siren", 5, 1, 60, "a")
    assert wait_for(lambda: p.sounding)
    p.off("a")
    p.on("siren", 5, 1, 60, "a")
    p.off("b")  # the OFF overtook its ON
    p.on("siren", 5, 1, 60, "b")
    time.sleep(0.5)
    assert not p.sounding
    p.on("siren", 5, 1, 60, "c")
    assert wait_for(lambda: p.sounding)


def test_two_senders_cannot_reset_each_others_limit(player):
    p = player()
    started = time.monotonic()
    while time.monotonic() - started < 1.8:
        for id_ in "ab":
            p.on("siren", 5, 1, 1.0, id_)
            time.sleep(0.1)
    assert not p.sounding


def test_a_player_that_cannot_be_killed_is_not_taken_for_sound(player, monkeypatch):
    p = player()
    p.on("siren", 0.5, 1, 60, "a")
    assert wait_for(lambda: p._proc is not None)
    proc, wait = p._proc, p._proc.wait

    def stuck(timeout=None):
        time.sleep(30 if timeout is None else timeout)
        raise subprocess.TimeoutExpired("aplay", timeout)

    monkeypatch.setattr(proc, "wait", stuck)
    assert wait_for(lambda: not p.sounding and "stuck" in p.problem, 3)
    p.on("siren", 5, 1, 60, "b")  # and the next alarm is tried all the same
    assert wait_for(lambda: p.sounding and p._proc is not proc)
    wait()


def test_turns_up_the_speaker_but_not_its_microphone(monkeypatch):
    mixer = ("Simple mixer control 'Speaker',0\n  Capabilities: pvolume pswitch pswitch-joined\n"
             "Simple mixer control 'Line Out',0\n  Capabilities: volume\n"
             "Simple mixer control 'Mic',0\n  Capabilities: pvolume cvolume pswitch cswitch\n"
             "Simple mixer control 'Auto Gain Control',0\n  Capabilities: cswitch\n")
    calls = []
    monkeypatch.setattr(siren.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd) or SimpleNamespace(stdout=mixer))
    siren.full_volume("sysdefault:CARD=Device")
    assert [c[5:] for c in calls[1:]] == [
        ["'Speaker',0", "playback", "100%", "unmute"], ["'Line Out',0", "playback", "100%"]]


def test_player_reports_a_speaker_that_does_not_work(player):
    broken = [sys.executable, "-c", "import sys; sys.exit('aplay: no such device')"]
    p = player(broken)
    p.on("siren", 2, 1, 60, "a")
    assert wait_for(lambda: "no such device" in p.problem) and not p.sounding
    p.off()
    p.command = SWALLOW  # plugged in again
    p.probe()
    assert p.problem == "" and not p.sounding


def test_player_notices_a_speaker_that_takes_nothing(player, monkeypatch):
    monkeypatch.setattr(siren, "STUCK_SECONDS", 0.3)
    p = player([sys.executable, "-c", "import time; time.sleep(30)"])
    p.on("siren", 20, 1, 60, "a")
    assert wait_for(lambda: "doesn't take" in p.problem, 4)


def test_chirp_plays_once(player):
    p = player()
    p.on("chirp", 1, 1, 60, "a")
    assert wait_for(lambda: p.sounding)
    assert wait_for(lambda: not p.sounding, 1.0)
    time.sleep(0.4)
    assert not p.sounding


@pytest.mark.parametrize("payload, on, duration, volume", [
    (b'{"state": "ON", "duration": 5, "volume_level": 0.5, "tone": "siren"}', True, 5, 0.5),
    (b'{"state": "ON"}', True, siren.DEFAULT_DURATION, 1.0),
    (b"ON", True, siren.DEFAULT_DURATION, 1.0),
    (b'"OFF"', False, siren.DEFAULT_DURATION, 1.0),
    (b'{"state": "ON", "duration": "x", "volume_level": 7}', True, siren.DEFAULT_DURATION, 1.0),
    (b'{"state": "ON", "duration": NaN, "volume_level": true}', True, siren.DEFAULT_DURATION, 1.0),
])
def test_commands(payload, on, duration, volume):
    c = siren.parse_command(payload)
    assert (c["on"], c["duration"], c["volume"]) == (on, duration, volume)


@pytest.mark.parametrize("payload", [b"", b"\xff\xfe", b"[1]", b'{"state": "maybe"}', b'{"state": ["ON"]}', b"null"])
def test_nonsense_is_not_a_command(payload):
    assert siren.parse_command(payload) is None


def test_a_stored_message_never_starts_the_siren(player):
    p = player()
    client = SimpleNamespace(will_set=lambda *a, **k: None)
    service = siren.Service(client, p)
    on = json.dumps({"state": "ON"}).encode()
    service.on_message(None, None, SimpleNamespace(retain=True, payload=on))
    time.sleep(0.3)
    assert not p.sounding
    service.on_message(None, None, SimpleNamespace(retain=False, payload=on))
    assert wait_for(lambda: p.sounding)


# -- installer ---------------------------------------------------------------------


def test_installer_is_valid_and_turns_on_only_what_is_needed():
    script = (PI / "install.sh").read_text()
    if shutil.which("bash"):
        assert subprocess.run(["bash", "-n", str(PI / "install.sh")]).returncode == 0
    for protocol in ("rtmp", "hls", "webrtc", "srt", "moq", "api", "metrics", "pprof", "playback"):
        assert f"\n{protocol}: false\n" in script
    assert "allow_anonymous false" in script and script.count("User=$") == 3
    # systemd drops a DeviceAllow= whose driver isn't loaded yet when the service starts.
    for driver in ("videodev", "snd"):
        assert script.count(f"modprobe@{driver}.service") == {"videodev": 2, "snd": 4}[driver]
