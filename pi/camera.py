#!/usr/bin/env python3
"""Reads the webcam and hands it to MediaMTX, which shares it on the network.

Runs on the Raspberry Pi (or another Linux computer). Needs only Debian's
python3, ffmpeg, v4l-utils and alsa-utils.

    camera.py detect     find the webcam and its microphone; prints settings
    camera.py publish    what MediaMTX runs (runOnInit), and starts again when it ends

`publish` wraps the ffmpeg command from MediaMTX's documentation, because ffmpeg
alone doesn't notice everything: if the webcam is still there but has stopped
sending pictures, or its microphone has gone or come back, this ends ffmpeg, and
MediaMTX starts it afresh.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CONF = Path("/etc/yardwatch-camera/camera.conf")
STALL_SECONDS = 10.0
START_SECONDS = 20.0
MIC_CHECK_SECONDS = 10.0
MIC_RETRY_SECONDS = 1800.0  # a microphone that is there but does not work
# Clips start on a keyframe and are cut on them, so they can't be far apart.
MAX_KEYFRAME_GAP_SECONDS = 2.0


def read_conf(path: Path) -> dict[str, str]:
    """KEY=value lines."""
    conf = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.lstrip().startswith("#"):
            conf[key.strip()] = value.strip()
    return conf


# -- publish -----------------------------------------------------------------------


def mic_present(mic: str, proc: Path = Path("/proc/asound")) -> bool:
    m = re.search(r"CARD=([^,]+)", mic)
    return bool(mic) and (m is None or (proc / m[1]).exists())


def ffmpeg_command(conf: dict[str, str], with_mic: bool) -> list[str]:
    copy = conf.get("VIDEO") == "copy"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-nostats", "-progress", "pipe:1",
           # Both inputs are stamped with the time of day, so that picture and sound
           # can be lined up (-isync) although one starts later than the other.
           "-thread_queue_size", "64", "-f", "v4l2", "-ts", "abs",
           "-input_format", "h264" if copy else conf.get("INPUT_FORMAT", "mjpeg"),
           "-video_size", conf.get("SIZE", "1280x720"), "-framerate", conf.get("FPS", "30"),
           "-i", conf["CAMERA"]]
    if with_mic:
        cmd += ["-thread_queue_size", "1024", "-isync", "0", "-f", "alsa", "-i", conf["MIC"]]
    cmd += ["-map", "0:v:0"]
    if copy:
        cmd += ["-c:v", "copy"]
    else:
        # The Pi 5 has no hardware encoder. superfast + zerolatency needs little CPU,
        # and has no B-frames, which would add delay. A keyframe every second, by time
        # and not by count: webcams send fewer frames in the dark.
        rate = conf.get("BITRATE", "4M")
        cmd += ["-c:v", "libx264", "-preset", "superfast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
                "-b:v", rate, "-maxrate", rate, "-bufsize", rate,
                "-g", "300", "-force_key_frames", "expr:gte(t,n_forced*1)"]
    if with_mic:
        cmd += ["-map", "1:a:0", "-af", "aresample=async=1000", "-c:a", "aac", "-b:a", "128k", "-ar", "48000"]
    # MediaMTX goes by when packets arrive. By default ffmpeg saves up sound before
    # sending it, which made it 0.2 to 0.3 s late; with muxdelay 0 it was 0.03 s.
    return cmd + ["-muxdelay", "0", "-f", "rtsp", "-rtsp_transport", "tcp", conf["URL"]]


def publish(conf: dict[str, str], command=ffmpeg_command) -> int:
    """Run ffmpeg until it ends or the webcam stalls. MediaMTX starts us again after 5 s.
    If no picture comes while the microphone is in use, try without it: a microphone
    that is busy or broken must not cost the picture."""
    if not Path(conf["CAMERA"]).exists():
        print(f"webcam not connected: {conf['CAMERA']}", file=sys.stderr)
        return 1
    mic = conf.get("MIC", "")
    with_mic = mic_present(mic)
    if mic and not with_mic:
        print(f"microphone not connected: {mic}; sharing without sound", file=sys.stderr)
    code, pictures, stopped = _run(conf, command, mic, with_mic)
    if with_mic and not pictures and not stopped and Path(conf["CAMERA"]).exists():
        print(f"no picture with the microphone {mic}; trying without sound", file=sys.stderr)
        code, _, _ = _run(conf, command, mic, False, broken_mic=True)
    return code


def _run(conf: dict[str, str], command, mic: str, with_mic: bool, broken_mic: bool = False) -> tuple[int, bool, bool]:
    """(exit code, whether there were any pictures, whether we were told to stop)"""
    stopped = False
    present = with_mic or broken_mic
    proc = subprocess.Popen(command(conf, with_mic), stdout=subprocess.PIPE, text=True)

    def stop(*_args) -> None:
        nonlocal stopped
        stopped = True
        proc.terminate()

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, stop)

    moved = [0, time.monotonic(), False]  # frames so far, when that last changed, ever

    def follow() -> None:
        for line in proc.stdout:
            key, _, value = line.strip().partition("=")
            if key == "frame" and value.strip().isdigit() and int(value) != moved[0]:
                moved[:] = [int(value), time.monotonic(), True]

    follower = threading.Thread(target=follow, daemon=True)
    follower.start()
    next_mic_check = time.monotonic() + MIC_CHECK_SECONDS
    retry_mic = time.monotonic() + MIC_RETRY_SECONDS
    while proc.poll() is None:
        time.sleep(0.2)
        now = time.monotonic()
        reason = ""
        if now - moved[1] > (STALL_SECONDS if moved[2] else START_SECONDS):
            reason = "the webcam stopped sending pictures"
        elif mic and now >= next_mic_check:
            next_mic_check = now + MIC_CHECK_SECONDS
            now_present = mic_present(mic)
            if now_present != present and (with_mic or now_present):
                reason = f"the microphone was {'unplugged' if with_mic else 'plugged in'}"
            elif broken_mic and now_present and now >= retry_mic:
                reason = "trying the microphone again"
            present = now_present
        if reason:
            print(f"{reason}; starting again", file=sys.stderr)
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 1, moved[2], stopped
    follower.join(timeout=2)  # the last it said
    return proc.returncode, moved[2], stopped


# -- detect ------------------------------------------------------------------------


def parse_formats(text: str) -> dict[str, dict[str, float]]:
    """{"MJPG": {"1280x720": 30.0, ...}, ...} from `v4l2-ctl --list-formats-ext`."""
    formats: dict[str, dict[str, float]] = {}
    sizes: dict[str, float] = {}
    size = None
    for line in text.splitlines():
        if m := re.search(r"\[\d+\]: '(\w+)\s*'", line):
            sizes = formats.setdefault(m[1], {})
            size = None
        elif m := re.search(r"Size: Discrete (\d+x\d+)", line):
            size = m[1]
            sizes.setdefault(size, 0.0)
        elif size and (m := re.search(r"\(([\d.]+) fps\)", line)):
            sizes[size] = max(sizes[size], float(m[1]))
    return formats


def choose(formats: dict[str, dict[str, float]], size: str, fps: int) -> tuple[str, str, int] | None:
    """(format, size, frames per second) to ask the webcam for: the wanted size, or
    the nearest, in a format that manages the frame rate. Never H264, which is
    looked at apart from this."""
    def pixels(s: str) -> int:
        w, h = s.split("x")
        return int(w) * int(h)

    options = [(f, s, min(fps, int(rate) or fps)) for f in ("MJPG", "YUYV") for s, rate in formats.get(f, {}).items()]
    if not options:
        return None
    # Uncompressed video is often only offered at a few frames per second.
    usable = [o for o in options if o[2] >= min(fps, 15)] or options
    return min(usable, key=lambda o: (abs(pixels(o[1]) - pixels(size)), o[1] != size, -o[2], o[0] != "MJPG"))


def keyframe_gap(camera: str, size: str, fps: int, seconds: int = 8) -> float | None:
    """Longest time between keyframes in the webcam's own H.264, or None if it
    doesn't work. Some C920s have it with a keyframe only every few seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "test.h264"
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "v4l2", "-input_format", "h264", "-video_size",
                            size, "-framerate", str(fps), "-i", camera, "-t", str(seconds), "-c", "copy", str(out)],
                           capture_output=True, timeout=seconds + 15)
            flags = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=flags",
                                    "-of", "csv=p=0", str(out)], capture_output=True, text=True, timeout=30).stdout.split()
        except (OSError, subprocess.SubprocessError):
            return None
    return longest_gap(flags, fps) if len(flags) >= fps * seconds * 0.4 else None


def longest_gap(flags: list[str], fps: int) -> float | None:
    keys = [i for i, f in enumerate(flags) if "K" in f]
    if not keys:
        return None
    return max(b - a for a, b in zip(keys, [*keys[1:], len(flags)])) / fps


def usb_device(path: Path) -> str:
    """The USB device a /sys class entry belongs to, e.g. ".../usb1/1-1"."""
    real = os.path.realpath(path / "device")
    return os.path.dirname(real) if "/usb" in real else ""


def find_camera(dev: Path = Path("/dev")) -> list[Path]:
    """USB webcams, by a name that stays the same when they're plugged in again."""
    return sorted((dev / "v4l/by-id").glob("usb-*-video-index0"))


def find_mic(camera: Path, arecord: str, sys_root: Path = Path("/sys")) -> str:
    """ALSA name of the webcam's own microphone, else of the only one there is."""
    cards = {m[1]: m[2] for m in re.finditer(r"^card (\d+): (\S+) \[", arecord, re.MULTILINE)}
    video = usb_device(sys_root / "class/video4linux" / Path(os.path.realpath(camera)).name)
    for number, card in cards.items():
        if video and usb_device(sys_root / "class/sound" / f"card{number}") == video:
            return f"plughw:CARD={card},DEV=0"
    return f"plughw:CARD={next(iter(cards.values()))},DEV=0" if len(cards) == 1 else ""


def detect(camera: str, mic: str, size: str, fps: int) -> int:
    def note(text: str) -> None:
        print(f"  {text}", file=sys.stderr)

    if not camera:
        found = find_camera()
        if not found:
            note("No USB webcam found. Is it plugged in? (`v4l2-ctl --list-devices` lists what there is)")
            return 1
        camera = str(found[0])
        if len(found) > 1:
            note("Several webcams; taking the first. Choose with --camera:")
            for f in found:
                note(f"  {f}")
    env = {**os.environ, "LC_ALL": "C"}
    listing = subprocess.run(["v4l2-ctl", "-d", camera, "--list-formats-ext"], capture_output=True, text=True, env=env)
    formats = parse_formats(listing.stdout)
    chosen = choose(formats, size, fps)
    if chosen is None:
        note(f"{camera} offers no format that can be used (is another program using it?)")
        return 1
    fmt, size, fps = chosen
    video = "encode"
    if size in formats.get("H264", {}):
        note("The webcam makes H.264 itself; looking at 8 seconds of it...")
        gap = keyframe_gap(camera, size, fps)
        if gap is not None and gap <= MAX_KEYFRAME_GAP_SECONDS:
            video = "copy"
            note(f"Good: a keyframe at least every {gap:.1f}s. Using it as it is.")
        else:
            note("Not usable for clips (" + ("no picture" if gap is None else f"only a keyframe every {gap:.0f}s")
                 + "). Encoding on this computer instead.")
    if mic == "auto":
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, env=env).stdout
        mic = find_mic(Path(camera), out)
        if not mic:
            note("No microphone found for this webcam: sharing without sound. Choose one with --mic.")
    elif mic == "none":
        mic = ""
    for key, value in {"CAMERA": camera, "VIDEO": video, "INPUT_FORMAT": {"MJPG": "mjpeg", "YUYV": "yuyv422"}[fmt],
                       "SIZE": size, "FPS": fps, "MIC": mic}.items():
        print(f"{key}={value}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The webcam of a yardwatch camera computer")
    p.add_argument("action", choices=["detect", "publish"])
    p.add_argument("--conf", type=Path, default=CONF)
    p.add_argument("--camera", default="")
    p.add_argument("--mic", default="auto", help="ALSA name, auto or none")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args(argv)
    if args.action == "detect":
        return detect(args.camera, args.mic, args.size, args.fps)
    return publish(read_conf(args.conf))


if __name__ == "__main__":
    sys.exit(main())
