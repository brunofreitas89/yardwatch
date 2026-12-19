"""Readiness check: `uv run yardwatch-check [--permissions]`.

Runs every part of yardwatch once, the way a real run would, and prints
PASS / WARN / FAIL for each:

    1 config and areas      5 person detection (sample photo)
    2 camera                6 recording (5s test clip with sound)
    3 microphone            7 alarm sound
    4 ffmpeg                8 disk, folders, Mac sleep
    9 armed or disarmed

With a remote siren (alarm.play_on), its connection is checked too.

--permissions runs only the camera and microphone steps. Their first use makes
macOS ask for Camera and Microphone access for your terminal app, so you can
grant both before the real run.

Exit code: 0 if nothing failed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import AppConfig, load_config, missing_settings
from .source import SourceSpec, explain_stream, open_capture, parse_source

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
COLORS = {PASS: "32", WARN: "33", FAIL: "31", SKIP: "90"}
PERMISSION_HINT = (
    "System Settings > Privacy & Security > {what}: turn on your terminal app, "
    "then quit and reopen the terminal app"
)
SILENT_DB = -60.0  # max_volume below this: no real sound reached the mic


@dataclass
class Result:
    status: str
    detail: str
    hint: str = ""


class Report:
    def __init__(self, total: int) -> None:
        self.total = total
        self.n = 0
        self.results: list[tuple[str, Result]] = []
        self.color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    def tag(self, status: str) -> str:
        return f"\033[{COLORS[status]}m{status}\033[0m" if self.color else status

    def start(self, name: str) -> None:
        self.n += 1
        print(f"\n[{self.n}/{self.total}] {name}", flush=True)

    def done(self, name: str, r: Result) -> Result:
        self.results.append((name, r))
        print(f"  {self.tag(r.status)}  {r.detail}")
        if r.hint:
            for line in r.hint.splitlines():
                print(f"        {line}")
        return r

    def summary(self) -> int:
        print("\nSummary")
        for name, r in self.results:
            print(f"  {self.tag(r.status):<{13 if self.color else 4}}  {name}")
        failed = [n for n, r in self.results if r.status == FAIL]
        warned = [n for n, r in self.results if r.status == WARN]
        if failed:
            print(f"\nNot ready: fix {', '.join(failed)} and run the check again.")
        elif warned:
            print("\nReady, with warnings above.")
        else:
            print("\nReady to watch. Run `uv run yardwatch --show --walk-test` to test your yard end to end.")
        return 1 if failed else 0


def _ask(prompt: str, choices: str, default: str) -> str:
    """Single-letter prompt. Non-interactive runs get the default."""
    if not sys.stdin.isatty():
        return default
    while True:
        try:
            answer = input(f"  {prompt} ").strip().lower()[:1]
        except EOFError:
            return default
        if not answer:
            return default
        if answer in choices:
            return answer


def _ffmpeg(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", *args],
                          capture_output=True, text=True, timeout=timeout)


def _volume(stderr: str) -> tuple[float | None, float | None]:
    """(mean_volume, max_volume) in dB from ffmpeg's volumedetect output."""
    mean = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", stderr)
    peak = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", stderr)

    def f(m):
        if not m:
            return None
        return float("-inf") if m.group(1) == "-inf" else float(m.group(1))

    return f(mean), f(peak)


def audio_devices() -> list[str]:
    """macOS audio input names as AVFoundation lists them."""
    try:
        out = _ffmpeg(["-f", "avfoundation", "-list_devices", "true", "-i", ""], timeout=15).stderr
    except (OSError, subprocess.TimeoutExpired):
        return []
    names, in_audio = [], False
    for line in out.splitlines():
        if "audio devices" in line.lower():
            in_audio = True
        elif "video devices" in line.lower():
            in_audio = False
        elif in_audio:
            m = re.search(r"\[\d+\]\s+(.+)$", line)
            if m:
                names.append(m.group(1).strip())
    return names


# -- steps -----------------------------------------------------------------------


def check_config(config_path: Path, cfg: AppConfig) -> Result:
    alarm_areas = [a.name for a in cfg.areas if a.alarm]
    logged = [a.name for a in cfg.areas if not a.alarm]
    missing = missing_settings(config_path)
    desc = f"{config_path.name} is valid; source {parse_source(cfg.source).describe()}"
    if not alarm_areas:
        return Result(FAIL, desc + "; no alarm area",
                      "Draw one with `uv run yardwatch-zone` (or press E in `uv run yardwatch --show`)")
    desc += f"; alarm areas: {', '.join(alarm_areas)}"
    if logged:
        desc += f"; logged areas: {', '.join(logged)}"
    if missing:
        return Result(WARN, desc, f"Not in your {config_path.name} (running on defaults): "
                      f"{', '.join(missing)}\nCopy them from config.example.yaml if you want to change them.")
    return Result(PASS, desc)


def too_dark(frame) -> str:
    """Warning text if people are likely to be missed in this light, else ""."""
    from .nightvision import TOO_DARK, brightness

    level = brightness(frame)
    if level >= TOO_DARK:
        return ""
    return f"too dark for reliable person detection (brightness {level:.0f} of 255)"


DARK_HINT = ("People may be missed in this light. Night vision only brightens the picture; what fixes it is\n"
             "more light on the yard, or an infrared camera (see Night vision in the README)")


def check_camera(spec: SourceSpec, cfg: AppConfig) -> Result:
    if spec.kind == "file":
        cap = open_capture(spec, cfg.capture)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok and (dark := too_dark(frame)):
            return Result(WARN, f"video file opens: {spec.describe()}, but it starts {dark}", DARK_HINT)
        return Result(PASS, f"video file opens: {spec.describe()}") if ok else \
            Result(FAIL, f"cannot read video file {spec.describe()}")
    cap = open_capture(spec, cfg.capture)
    try:
        if not cap.isOpened():
            hint = PERMISSION_HINT.format(what="Camera") if spec.kind == "device" else \
                explain_stream(str(spec.target), cfg.capture.rtsp_transport)
            return Result(FAIL, f"cannot open {spec.describe()}", hint)
        frame = None
        for _ in range(60):  # let exposure settle; first frames are often black
            ok, img = cap.read()
            if ok and img is not None:
                frame = img
        if frame is None:
            return Result(FAIL, f"{spec.describe()} opened but sent no frames",
                          PERMISSION_HINT.format(what="Camera") if spec.kind == "device"
                          else explain_stream(str(spec.target), cfg.capture.rtsp_transport))
        t0, n = time.monotonic(), 0
        while time.monotonic() - t0 < 2:
            if cap.read()[0]:
                n += 1
        fps = n / (time.monotonic() - t0)
        h, w = frame.shape[:2]
        brightness = float(frame.mean())
        detail = f"{spec.describe()}: {w}x{h} at {fps:.0f} fps"
        if brightness < 8:
            return Result(WARN, detail + ", but the picture is black",
                          "Lens covered, too dark, or camera access was just granted (run again)")
        if dark := too_dark(frame):
            return Result(WARN, f"{detail}, but the picture is {dark}", DARK_HINT)
        if fps < 10:
            return Result(WARN, detail, "Low frame rate; check lighting (cameras slow down in the dark) "
                          "or the camera connection")
        return Result(PASS, detail)
    finally:
        cap.release()


def check_microphone(spec: SourceSpec, cfg: AppConfig, seconds: float = 3.0) -> Result:
    rec = cfg.recording
    if not (rec.enabled and rec.audio):
        return Result(SKIP, "audio recording is off (recording.audio: false)")
    if spec.kind != "device":
        return Result(SKIP, "RTSP/file sources use the camera's own audio, not the Mac's microphone")
    if not shutil.which("ffmpeg"):
        return Result(FAIL, "ffmpeg not found", "brew install ffmpeg")
    print(f"  Recording {seconds:.0f}s from '{rec.audio_device}'. Clap or talk now...", flush=True)
    try:
        p = _ffmpeg(["-f", "avfoundation", "-i", f":{rec.audio_device}", "-t", str(seconds),
                     "-af", "volumedetect", "-f", "null", "-"], timeout=seconds + 30)
    except subprocess.TimeoutExpired:
        return Result(FAIL, "the microphone didn't respond",
                      "If macOS is showing a Microphone prompt, click Allow and run again")
    mean, peak = _volume(p.stderr)
    if p.returncode != 0 or peak is None:
        devices = audio_devices()
        tail = (p.stderr.strip().splitlines() or ["(no output)"])[-1]
        hint = PERMISSION_HINT.format(what="Microphone")
        if devices and rec.audio_device not in devices:
            hint = (f"No input called '{rec.audio_device}'. Inputs on this Mac: {', '.join(devices)}\n"
                    "Set recording.audio_device in config.yaml to one of them")
        return Result(FAIL, f"could not record from '{rec.audio_device}': {tail}", hint)
    if peak < SILENT_DB:
        return Result(WARN, f"'{rec.audio_device}' recorded only silence (peak {peak:.0f} dB)",
                      "macOS records silence when Microphone access is off: "
                      + PERMISSION_HINT.format(what="Microphone")
                      + "\nIf it just asked you, click Allow and run again")
    return Result(PASS, f"'{rec.audio_device}' hears sound (peak {peak:.0f} dB, average {mean:.0f} dB)")


def check_ffmpeg() -> Result:
    if not shutil.which("ffmpeg"):
        return Result(FAIL, "ffmpeg not found (needed for clips)", "brew install ffmpeg")
    if not shutil.which("ffprobe"):
        return Result(WARN, "ffmpeg found but ffprobe is missing", "brew reinstall ffmpeg")
    version = _ffmpeg(["-version"], timeout=15).stdout.split("\n", 1)[0].split(" Copyright")[0]
    encoders = _ffmpeg(["-encoders"], timeout=15).stdout
    if "h264_videotoolbox" not in encoders:
        return Result(FAIL, f"{version}: no h264_videotoolbox (Mac hardware encoder)",
                      "Install Homebrew's ffmpeg: brew install ffmpeg")
    return Result(PASS, f"{version}, with the Mac hardware encoder")


def check_detection(cfg: AppConfig) -> Result:
    import cv2
    from ultralytics.utils import ASSETS

    from .detector import PersonDetector

    print("  Loading the model and testing it on a sample photo...", flush=True)
    sample = Path(ASSETS) / "bus.jpg"
    image = cv2.imread(str(sample))
    if image is None:
        return Result(WARN, f"sample photo missing ({sample}); detection not tested")
    try:
        det = PersonDetector(cfg.model.path, cfg.model.confidence, cfg.model.imgsz, cfg.model.device)
    except Exception as e:
        return Result(FAIL, f"model failed to load: {e}",
                      "The model downloads on first use: check the internet connection")
    found = len(det.detect(image))
    runs = 10
    t0 = time.perf_counter()
    for _ in range(runs):
        det.detect(image)
    ms = 1000 * (time.perf_counter() - t0) / runs
    detail = f"found {found} people in the sample photo; {ms:.0f} ms per check on {det.device.upper()}"
    if found < 3:
        return Result(FAIL, detail, "Expected 4 people. Check model.confidence in config.yaml")
    if det.device == "cpu":
        return Result(WARN, detail, "Running on the CPU (slower, warmer). Apple MPS wasn't available")
    return Result(PASS, detail)


def check_recording(spec: SourceSpec, cfg: AppConfig, out_dir: Path, seconds: float = 5.0) -> Result:
    from .recorder import SegmentRecorder, ffmpeg_available
    from .source import LiveSource

    if not cfg.recording.enabled:
        return Result(SKIP, "recording is off (recording.enabled: false)")
    if not ffmpeg_available():
        return Result(FAIL, "ffmpeg not found", "brew install ffmpeg")
    if spec.kind == "file":
        return Result(SKIP, "video-file sources are cut from the file itself; nothing to test")

    rec_cfg = cfg.recording.model_copy(update={"segment_seconds": 2.0})
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"check-{datetime.now():%Y%m%d-%H%M%S}.mp4"
    buffer_dir = out_dir / ".buffer-check"
    if spec.kind == "device":
        recorder = SegmentRecorder(rec_cfg, buffer_dir, mode="pipe")
        source = LiveSource(spec, cfg.capture, on_frame=recorder.feed)
    else:
        recorder = SegmentRecorder(rec_cfg, buffer_dir, mode="pull", url=str(spec.target),
                                   rtsp_transport=cfg.capture.rtsp_transport)
        source = None
    if cfg.recording.audio and spec.kind == "device":
        print(f"  Recording a {seconds:.0f}s clip. Wave at the camera and say something...", flush=True)
    else:
        print(f"  Recording a {seconds:.0f}s clip...", flush=True)
    try:
        if spec.kind == "device":
            time.sleep(1.5)  # camera and ffmpeg start-up
        else:  # connecting takes as long as it takes
            connected_by = time.monotonic() + 30
            while not recorder.segments() and time.monotonic() < connected_by:
                time.sleep(0.1)
        t0 = time.monotonic()
        time.sleep(seconds)
        t1 = time.monotonic()
        deadline = t1 + 15
        while not recorder.covers(t1) and time.monotonic() < deadline:
            time.sleep(0.25)
        paths = recorder.clip(t0, t1, out)
    finally:
        if source is not None:
            source.close()
        recorder.close()
        shutil.rmtree(buffer_dir, ignore_errors=True)
    if not paths:
        return Result(FAIL, "no clip was produced",
                      "Run with logging.level: DEBUG in config.yaml and check logs/ for ffmpeg errors")

    clip = paths[0]
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name:format=duration",
         "-of", "default=nw=1", str(clip)], capture_output=True, text=True)
    info = probe.stdout
    has_video = "codec_type=video" in info
    has_audio = "codec_type=audio" in info
    dur = re.search(r"duration=([\d.]+)", info)
    duration = float(dur.group(1)) if dur else 0.0
    shown = os.path.relpath(clip)
    detail = f"{duration:.1f}s clip saved: {shown}"
    if not has_video or duration < seconds * 0.6:
        return Result(FAIL, f"clip is broken or too short ({duration:.1f}s, video={has_video}): {shown}")
    if spec.kind == "stream" and (gap := _keyframe_gap(clip)) > 5:
        return Result(WARN, f"{detail}, but the camera sends a keyframe only every {gap:.0f}s",
                      "Clips can only start on one, so they may start that much too early.\n"
                      "Set the camera's keyframe (or I-frame, GOP) interval to 1 or 2 seconds")
    if cfg.recording.audio:
        if not has_audio:
            hint = PERMISSION_HINT.format(what="Microphone") if spec.kind == "device" else \
                ("This camera stream has no sound. For a webcam shared by pi/install.sh: is its microphone\n"
                 "listed when you run the installer again? Other cameras: turn its audio on, as AAC")
            return Result(WARN, detail + " (video only, no sound)", hint)
        _, peak = _volume(_ffmpeg(["-i", str(clip), "-map", "0:a", "-af", "volumedetect",
                                   "-f", "null", "-"], timeout=30).stderr)
        if peak is not None and peak < SILENT_DB:
            return Result(WARN, detail + " (sound track is silent)",
                          PERMISSION_HINT.format(what="Microphone"))
        detail += " (video and sound)"
    return Result(PASS, detail + ". Open it to check the picture and sound.")


def _keyframe_gap(clip: Path) -> float:
    """Longest time between keyframes in a clip, in seconds."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                          "-of", "csv=p=0", str(clip)], capture_output=True, text=True, timeout=30).stdout
    rows = [line.split(",") for line in out.splitlines()]
    times = sorted(float(r[0]) for r in rows if len(r) > 1 and r[0] != "N/A")
    keys = sorted(float(r[0]) for r in rows if len(r) > 1 and r[0] != "N/A" and "K" in r[1])
    return max((b - a for a, b in zip(keys, [*keys[1:], times[-1]])), default=0.0) if times else 0.0


def check_remote_siren(cfg: AppConfig) -> Result:
    from .remote_siren import RemoteSiren

    remote = cfg.alarm.remote
    siren = RemoteSiren(remote, 1.0)
    try:
        problem = siren.wait_ready(8)
    finally:
        siren.close()
    if not problem:
        return Result(PASS, f"the siren on {remote.host} is ready")
    then = "Until it's back, this Mac sounds instead" if cfg.alarm.play_on == "remote" else "Only this Mac will sound"
    return Result(FAIL, f"the remote siren is down: {problem}",
                  f"{then}. Is it switched on, on this network, and is its address in alarm.remote.host right?\n"
                  "On a Mac, also check System Settings > Privacy & Security > Local Network for your terminal app.\n"
                  "On the Raspberry Pi: sudo ./install.sh status")


def check_alarm(cfg: AppConfig, mode: str) -> Result:
    from .alarm import AfplayAlarm, AlarmEvent, CompositeAlarm

    sound = cfg.alarm.sound_file
    if not sound.exists():
        return Result(FAIL, f"alarm sound not found: {sound}", "See sounds/README.md")
    if not shutil.which("afplay"):
        return Result(FAIL, "afplay not found (macOS only)")
    if mode == "ask":
        print("  The siren will play for 2 seconds.")
        choice = _ask("[q]uiet, [l]oud (real alarm volume), or [s]kip? [q]", "qls", "q")
        mode = {"q": "quiet", "l": "loud", "s": "skip"}[choice]
    if mode == "skip":
        return Result(SKIP, f"not played; sound file is {sound.name}")
    loud = mode == "loud"
    local, remote = cfg.alarm.play_on != "remote", cfg.alarm.play_on != "local"
    alarm = CompositeAlarm([])
    if local:
        alarm.alarms.append(AfplayAlarm(
            sound, duration_seconds=2.0,
            volume=cfg.alarm.volume if loud else min(cfg.alarm.volume, 1.0) * 0.1,
            force_system_volume=cfg.alarm.force_system_volume if loud else False,
        ))
    if remote:
        from .remote_siren import RemoteSiren

        siren = RemoteSiren(cfg.alarm.remote, 2.0, 5.0, volume=cfg.alarm.remote.volume * (1 if loud else 0.1))
        alarm.alarms.append(siren)
        siren.wait_ready(8)
    alarm.trigger(AlarmEvent(datetime.now(), 0, None))
    time.sleep(2.3)
    confirmed = not remote or siren.confirmed
    alarm.close()
    level = "at alarm volume" + (" (Mac volume raised to 100%)" if loud and local and cfg.alarm.force_system_volume
                                 else "") if loud else "quietly"
    if remote:
        level += f" on {cfg.alarm.remote.host}" + (" and this Mac" if local else "")
    played = sound.name if local else "the siren"
    if not confirmed:
        return Result(FAIL, f"the siren on {cfg.alarm.remote.host} didn't play", "See the Remote siren step")
    heard = _ask("Did you hear it? [Y/n]", "yn", "y")
    if heard == "n":
        return Result(FAIL, f"played {played} {level}, but you didn't hear it",
                      "Check the Mac's output device (Sound settings), and alarm.volume in config.yaml" if not remote
                      else "On the Raspberry Pi, try: sudo ./install.sh test-speaker 0.3")
    if not loud:
        return Result(PASS, f"played {played} {level}",
                      "Run `uv run yardwatch-check --alarm loud` once to hear the real volume")
    return Result(PASS, f"played {played} {level}")


def check_readiness(cfg: AppConfig) -> Result:
    problems, notes = [], []
    for folder in (cfg.recording.folder, cfg.events.folder, cfg.snapshots.folder, cfg.logging.folder,
                   cfg.movement.folder):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=folder):
                pass
        except OSError as e:
            problems.append(f"can't write to {folder}: {e.strerror}")
    free_gb = shutil.disk_usage(cfg.recording.folder if cfg.recording.folder.exists() else Path.cwd()).free / 1024**3
    notes.append(f"{free_gb:.0f} GB free")
    if free_gb < min(cfg.recording.max_total_gb, 5):
        problems.append(f"only {free_gb:.1f} GB free disk space")

    sleep_hint = ""
    try:
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"^\s*sleep\s+(\d+)", pm, re.MULTILINE)
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
        if m and int(m.group(1)) > 0:
            sleep_hint = (f"The Mac sleeps after {m.group(1)} min idle, which stops watching. "
                          "Run it as: caffeinate -i uv run yardwatch")
        if "Battery Power" in batt:
            sleep_hint += ("\n" if sleep_hint else "") + "On battery: plug in the charger for overnight watching"
    except (OSError, subprocess.TimeoutExpired):
        pass

    detail = "folders writable; " + ", ".join(notes)
    if problems:
        return Result(FAIL, "; ".join(problems))
    if sleep_hint:
        return Result(WARN, detail, sleep_hint)
    return Result(PASS, detail)


def check_armed(cfg: AppConfig) -> Result:
    from .arming import MANUAL, UNREADABLE, Arming
    from .schedule import Schedule

    state = Arming(cfg.arming.state_file, Schedule(cfg.arming.schedule)).at(datetime.now())
    if state.cause == UNREADABLE:
        return Result(WARN, f"{state.describe()}: {cfg.arming.state_file}",
                      "Run `uv run yardwatch-alarm arm` (or disarm) to replace it")
    detail = state.describe()
    if state.until:
        detail += (f"; next change {datetime.fromtimestamp(state.until):%a %d %b %H:%M}, "
                   f"{'disarmed' if state.armed else 'armed'} by the schedule")
    elif cfg.arming.schedule:
        detail += "; the schedule has no upcoming change"
    else:
        detail += "; no schedule"
    if state.cause == MANUAL and not state.armed:
        return Result(WARN, detail + ". The siren won't sound",
                      "Switch it on with `uv run yardwatch-alarm arm`")
    return Result(PASS, detail)


# -- main ------------------------------------------------------------------------


def run_checks(config_path: Path, cfg: AppConfig, permissions_only: bool, alarm_mode: str) -> int:
    spec = parse_source(cfg.source)

    def guarded(report: Report, name: str, fn, *args) -> Result:
        report.start(name)
        try:
            return report.done(name, fn(*args))
        except Exception as e:  # a crash in one step shouldn't hide the others
            return report.done(name, Result(FAIL, f"{type(e).__name__}: {e}"))

    if permissions_only:
        print("Asking macOS for camera and microphone access. If a dialog appears, click Allow.")
        report = Report(2)
        guarded(report, "Camera", check_camera, spec, cfg)
        guarded(report, "Microphone", check_microphone, spec, cfg)
        code = report.summary()
        print("Next: `uv run yardwatch-check` for the full test.")
        return code

    remote = cfg.alarm.play_on != "local"
    report = Report(10 if remote else 9)
    guarded(report, "Config and areas", lambda: check_config(config_path, cfg))
    guarded(report, "Camera", check_camera, spec, cfg)
    guarded(report, "Microphone", check_microphone, spec, cfg)
    guarded(report, "ffmpeg", check_ffmpeg)
    guarded(report, "Person detection", check_detection, cfg)
    guarded(report, "Recording", check_recording, spec, cfg, cfg.recording.folder / "tests")
    if remote:
        guarded(report, "Remote siren", check_remote_siren, cfg)
    guarded(report, "Alarm sound", check_alarm, cfg, alarm_mode)
    guarded(report, "Disk, folders, sleep", check_readiness, cfg)
    guarded(report, "Armed", check_armed, cfg)
    return report.summary()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yardwatch-check", description="Check everything is ready to watch")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--source", help="override source: device index, rtsp:// URL, or video file")
    p.add_argument("--permissions", action="store_true",
                   help="only trigger/check the camera and microphone permissions")
    p.add_argument("--alarm", choices=["ask", "quiet", "loud", "skip"], default="ask",
                   help="how to play the alarm test (default: ask)")
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.source is not None:
            cfg.source = args.source
            cfg = cfg.resolve_paths(Path.cwd())
    except Exception as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2
    os.environ.setdefault("YOLO_VERBOSE", "False")
    try:
        return run_checks(args.config, cfg, args.permissions, args.alarm)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
