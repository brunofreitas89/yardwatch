#!/usr/bin/env python3
"""The siren of a yardwatch camera computer: plays a sound when told to over MQTT.

Runs on the Raspberry Pi (or another Linux computer) as yardwatch-siren.service.
Needs only Debian's python3, python3-paho-mqtt and alsa-utils.

    siren.py serve                        what the service runs
    siren.py test [--volume 0.05]         play a chirp and 2 s of siren, quietly
    siren.py detect                       print the best speaker, or why there is none

Messages are the JSON of Home Assistant's MQTT siren, on yardwatch/siren/set:
    {"state": "ON", "tone": "siren" or "chirp", "duration": 5, "volume_level": 1.0}
    {"state": "OFF"}
yardwatch adds "id" (one per alarm) and "max_duration" (seconds; 0 = no limit).
The answers, on yardwatch/siren/state, say whether it is really playing.

It can't get stuck on: an ON lasts `duration` seconds and no longer. yardwatch
renews it every second while the alarm lasts, so if yardwatch, its computer or the
network stops, the siren does too.
"""

from __future__ import annotations

import argparse
import array
import json
import logging
import math
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

log = logging.getLogger("siren")

CONF = Path("/etc/yardwatch-camera/siren.conf")
TOPIC = "yardwatch/siren"
TONES = ("siren", "chirp")
DEFAULT_DURATION = 10.0  # for an ON without one
LONGEST_DURATION = 60.0  # of a single ON, whatever it asks for
DEFAULT_MAX = 300.0  # of one alarm, for an ON without max_duration
IDLE_REPORT_SECONDS = 5.0
PROBE_SECONDS = 30.0  # how often a speaker that failed is tried again
ON_REPORT_SECONDS = 1.0
CHUNK_SECONDS = 0.05
STUCK_SECONDS = 2.0  # the speaker takes no sound for this long: it isn't working
REMEMBERED_ALARMS = 100
OVER = -1.0
# Playback controls that let you hear an input. Turned up, they would send the
# microphone of a USB sound card to its speaker, and keep doing so after the alarm.
INPUT_CONTROL = re.compile(r"\bmic|capture|\binput|\baux\b|\bcd\b|sidetone|loopback|^line$|\bline in\b", re.IGNORECASE)


def read_conf(path: Path) -> dict[str, str]:
    """KEY=value lines."""
    conf = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.lstrip().startswith("#"):
            conf[key.strip()] = value.strip()
    return conf


# -- sound -----------------------------------------------------------------------


class Tone:
    def __init__(self, samples: array.array, rate: int, channels: int = 1) -> None:
        self.samples, self.rate, self.channels = samples, rate, channels
        self._at: dict[float, bytes] = {}

    @classmethod
    def from_wav(cls, path: Path) -> Tone:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2 or not w.getnframes():
                raise ValueError(f"{path}: needs to be a 16-bit WAV with sound in it")
            return cls(array.array("h", w.readframes(w.getnframes())), w.getframerate(), w.getnchannels())

    @classmethod
    def chirp(cls, rate: int = 44100) -> Tone:
        """Two short notes, up, that fade out: can't be taken for the siren."""
        samples = array.array("h")
        for pitch in (1319, 1760):
            for i in range(int(rate * 0.2)):
                fade = min(1.0, i / 200) * math.exp(-i / rate * 14)
                samples.append(int(20000 * fade * math.sin(2 * math.pi * pitch * i / rate)))
        return cls(samples, rate)

    def at_volume(self, volume: float) -> bytes:
        volume = round(volume, 2)
        if volume not in self._at:  # about a third of a second on a Pi, so only once
            loud = self.samples if volume == 1 else array.array("h", (int(s * volume) for s in self.samples))
            self._at = {volume: loud.tobytes()}
        return self._at[volume]


def card_of(speaker: str) -> str:
    m = re.search(r"CARD=([^,]+)", speaker)
    return m.group(1) if m else ""


def speaker_problem(speaker: str, proc: Path = Path("/proc/asound")) -> str:
    if not speaker:
        return "no speaker is set up"
    card = card_of(speaker)
    if card and not (proc / card).exists():
        return f"the speaker ({card}) is not connected"
    return ""


def full_volume(speaker: str) -> None:
    """Unmute the speaker and turn its own volume control up; `volume_level` is
    applied to the sound itself. Otherwise a speaker that starts at 20% stays there."""
    card = card_of(speaker)
    if not card:
        return
    try:
        out = subprocess.run(["amixer", "-c", card, "scontents"], capture_output=True, text=True, timeout=3).stdout
        for block in out.split("Simple mixer control ")[1:]:
            name = re.match(r"'([^']*)',(\d+)", block)
            caps = re.search(r"Capabilities:(.*)", block)
            if not name or not caps or not re.search(r"\b(pvolume|pswitch|volume|pvolume-joined|pswitch-joined)\b", caps[1]):
                continue
            if INPUT_CONTROL.search(name[1]):
                continue
            args = ["100%"] if re.search(r"\bp?volume\b", caps[1]) else []
            args += ["unmute"] if "pswitch" in caps[1] else []
            subprocess.run(["amixer", "-q", "-c", card, "sset", f"'{name[1]}',{name[2]}", "playback", *args],
                           capture_output=True, timeout=3)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("could not turn the speaker up: %s", e)


class Player:
    """Plays a tone until a deadline. All timing is here, independent of the network."""

    def __init__(self, speaker: str, tones: dict[str, Tone], command: list[str] | None = None,
                 changed=lambda: None, turn_up=full_volume) -> None:
        self.speaker = speaker
        self.tones = tones
        self.command = command  # tests play into something else
        self.changed = changed  # called when `sounding` or `problem` changes
        self.turn_up = turn_up
        self.sounding = False
        self.problem = ""
        self.id = None
        self.tone = "siren"
        self._volume = 1.0
        self._until = 0.0  # end of the last ON
        self._cap = 0.0  # end of the alarm, whatever is asked; 0 = none
        self._capped = False
        # When each alarm has to end (0: no limit), or OVER. So a late or repeated ON
        # can't bring an alarm back, and two senders can't reset each other's limit.
        self._ends: dict[str, float] = {}
        self._cond = threading.Condition()
        self._proc: subprocess.Popen | None = None
        threading.Thread(target=self._run, name="player", daemon=True).start()

    def on(self, tone: str, duration: float, volume: float, max_duration: float, id_: object) -> None:
        with self._cond:
            now = time.monotonic()
            cap = now + max_duration if max_duration else 0.0
            if id_ is not None:
                if id_ not in self._ends:
                    self._remember(id_, cap)
                cap = self._ends[id_]
                if cap and now >= cap:
                    return  # this alarm was ended, or has had its time
                self._cap, self._capped = cap, False
            elif self.id is not None or not (now < self._until or self._capped):
                self._cap, self._capped = cap, False
            if self._capped:
                return
            self.id, self.tone, self._volume = id_, tone, volume
            self._until = now + min(duration, LONGEST_DURATION)
            self._cond.notify_all()

    def off(self, id_: object = None) -> None:
        """With an id, only that alarm: yardwatch-check must not end a real one."""
        with self._cond:
            if id_ is not None:
                self._remember(id_, OVER)
                if id_ != self.id:
                    return
            self._until = 0.0
            self._capped = False
            self.id = None
            if self._proc is not None:
                self._proc.kill()  # at once, whatever is still in the speaker's buffer
            self._cond.notify_all()

    def _remember(self, id_: str, end: float) -> None:
        self._ends.pop(id_, None)
        self._ends[id_] = end
        while len(self._ends) > REMEMBERED_ALARMS:
            del self._ends[next(iter(self._ends))]

    def _wanted(self) -> bool:
        with self._cond:
            now = time.monotonic()
            if self._cap and now >= self._cap and now < self._until:
                log.warning("stopped: this alarm reached its longest duration")
                self._until, self._capped = 0.0, True
            return now < self._until

    def probe(self) -> None:
        """Find out whether the speaker works by playing a moment of silence."""
        problem = speaker_problem(self.speaker) if self.command is None else ""
        if not problem:
            silence = bytes(4410 * 2 * 2)
            try:
                p = subprocess.run(self.command or self._aplay(44100, 2), input=silence,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=5)
                if p.returncode:
                    lines = p.stderr.decode(errors="replace").strip().splitlines()
                    problem = lines[-1] if lines else f"the player stopped ({p.returncode})"
            except subprocess.TimeoutExpired:
                problem = "the speaker doesn't take any sound"
            except OSError as e:
                problem = f"{type(e).__name__}: {e}"
        if not self._wanted():  # else a real alarm is finding out for itself
            self._set(False, problem)

    def _aplay(self, rate: int, channels: int) -> list[str]:
        return ["aplay", "-q", "-D", self.speaker, "-t", "raw", "-f", "S16_LE", "-r", str(rate),
                "-c", str(channels), "--buffer-time=200000", "-"]

    def _set(self, sounding: bool, problem: str | None = None) -> None:
        problem = self.problem if problem is None else problem
        if (sounding, problem) != (self.sounding, self.problem):
            if problem and problem != self.problem:
                log.error("cannot play: %s", problem)
            self.sounding, self.problem = sounding, problem
            self.changed()

    def _run(self) -> None:
        while True:
            with self._cond:
                if not time.monotonic() < self._until:
                    self._cond.wait(timeout=30)
            if not self._wanted():
                continue
            try:
                self._play()
            except Exception as e:  # must live on for the next alarm
                self._set(False, f"{type(e).__name__}: {e}")
            if self._wanted():
                time.sleep(0.3)  # don't spin on a broken speaker

    def _play(self) -> None:
        if self.command is None and (problem := speaker_problem(self.speaker)):
            self._set(False, problem)
            return
        with self._cond:
            name, volume = self.tone, self._volume
        tone = self.tones[name]
        data = tone.at_volume(volume)
        self.turn_up(self.speaker)
        command = self.command or self._aplay(tone.rate, tone.channels)
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with self._cond:
            self._proc = proc
        log.info("%s on (volume %.0f%%)", name, 100 * volume)
        started = took_sound = time.monotonic()
        chunk = int(tone.rate * CHUNK_SECONDS) * 2 * tone.channels
        sent, position = 0, 0
        error = ""
        try:
            fd = proc.stdin.fileno()
            os.set_blocking(fd, False)
            while self._wanted() and (self.tone, self._volume) == (name, volume):
                now = time.monotonic()
                if proc.poll() is not None:
                    error = proc.stderr.read().decode(errors="replace").strip().splitlines()
                    error = error[-1] if error else f"the player stopped ({proc.returncode})"
                    break
                if now - took_sound > STUCK_SECONDS:
                    error = "the speaker doesn't take any sound"
                    break
                if now - started > 0.15:  # it fails within milliseconds if it can't open the speaker
                    self._set(True, "")
                # Stay a little ahead of real time, so that nothing old is left to play.
                ahead = sent / (tone.rate * 2 * tone.channels) - (now - started)
                if name == "chirp" and position >= len(data):
                    if ahead <= 0:
                        with self._cond:
                            self._until = 0.0  # one chirp, not a row of them
                            if self.id is not None:
                                self._remember(self.id, OVER)
                    time.sleep(0.02)
                    continue
                if ahead > 0.3:
                    took_sound = now
                    time.sleep(0.02)
                    continue
                if position >= len(data):
                    position = 0
                if select.select([], [fd], [], 0.05)[1]:
                    try:
                        n = os.write(fd, data[position:position + chunk])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        time.sleep(0.02)  # it has stopped: see why above
                        continue
                    sent += n
                    position += n
                    took_sound = now
        finally:
            if name == "chirp" and not error and proc.poll() is None:
                try:  # let the speaker's buffer play out
                    proc.stdin.close()
                    proc.wait(timeout=0.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:  # stuck in the sound driver
                # Waiting on would leave `sounding` true, and yardwatch thinking that
                # the next alarm is heard.
                error = "the player is stuck: unplug the speaker and plug it in again"
            with self._cond:
                self._proc = None
            for pipe in (proc.stdin, proc.stderr):
                try:
                    pipe.close()
                except OSError:
                    pass
            log.info("%s off after %.1fs", name, time.monotonic() - started)
            self._set(False, error or None)


# -- MQTT ------------------------------------------------------------------------


def parse_command(payload: bytes) -> dict | None:
    """A checked command, or None if it makes no sense."""

    def number(key: str, default: float, low: float, high: float) -> float:
        value = data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            return default  # also for NaN
        return float(value)

    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        data = payload.decode(errors="replace").strip()
    if isinstance(data, str):
        data = {"state": data}
    if not isinstance(data, dict) or data.get("state") not in ("ON", "OFF"):
        return None
    id_ = data.get("id")
    return {
        "on": data["state"] == "ON",
        "tone": data.get("tone") if data.get("tone") in TONES else "siren",
        "duration": number("duration", DEFAULT_DURATION, 0, 86400),
        "volume": number("volume_level", 1.0, 0, 1),
        "max_duration": number("max_duration", DEFAULT_MAX, 0, 86400),
        "id": id_[:64] if isinstance(id_, str) else None,
    }


class Service:
    def __init__(self, client, player: Player) -> None:
        self.client = client
        self.player = player
        self.wake = threading.Event()
        player.changed = self.wake.set
        client.on_connect = self.on_connect
        client.on_disconnect = lambda *a: log.warning("lost the connection to the message broker")
        client.on_message = self.on_message
        client.will_set(f"{TOPIC}/availability", "offline", qos=1, retain=True)

    def on_connect(self, client, _userdata, _flags, reason, *_properties) -> None:
        if reason != 0:
            log.error("the message broker refuses the connection: %s", reason)
            return
        log.info("connected to the message broker")
        client.subscribe(f"{TOPIC}/set", qos=0)
        client.publish(f"{TOPIC}/availability", "online", qos=1, retain=True)
        self.wake.set()

    def on_message(self, _client, _userdata, msg) -> None:
        if msg.retain:  # stored earlier: not an alarm happening now
            return
        command = parse_command(msg.payload)
        if command is None:
            log.warning("ignored a message that makes no sense")
            return
        if command["on"]:
            self.player.on(command["tone"], command["duration"], command["volume"],
                           command["max_duration"], command["id"])
        else:
            self.player.off(command["id"])
        self.wake.set()

    def state(self) -> dict:
        p = self.player
        state = {"state": "ON" if p.sounding else "OFF", "tone": p.tone, "id": p.id}
        problem = p.problem or (speaker_problem(p.speaker) if p.command is None else "")
        if problem:
            state["problem"] = problem
        return state

    def run(self, stop: threading.Event) -> None:
        self.player.probe()
        probed = time.monotonic()
        while not stop.is_set():
            if not self.player.sounding and self.state().get("problem") and time.monotonic() - probed > PROBE_SECONDS:
                self.player.probe()
                probed = time.monotonic()
            self.wake.wait(ON_REPORT_SECONDS if self.player.sounding else IDLE_REPORT_SECONDS)
            self.wake.clear()
            if self.client.is_connected():
                self.client.publish(f"{TOPIC}/state", json.dumps(self.state()), qos=0)


def new_client():
    import paho.mqtt.client as mqtt

    if hasattr(mqtt, "CallbackAPIVersion"):  # paho 2 (Debian 13)
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="yardwatch-siren")
    return mqtt.Client(client_id="yardwatch-siren")  # paho 1 (Debian 12)


def load_tones(siren: Path) -> dict[str, Tone]:
    return {"siren": Tone.from_wav(siren), "chirp": Tone.chirp()}


def serve(conf: dict[str, str], command: list[str] | None = None) -> int:
    stop = threading.Event()
    client = new_client()
    client.username_pw_set(conf["USER"], conf["PASSWORD"])
    client.reconnect_delay_set(1, 5)
    player = Player(conf.get("SPEAKER", ""), load_tones(Path(conf["SOUND"])), command)
    service = Service(client, player)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: (stop.set(), service.wake.set()))
    client.connect_async(conf.get("HOST", "127.0.0.1"), int(conf.get("PORT", "1883")), keepalive=10)
    client.loop_start()
    service.run(stop)
    player.off()
    if client.is_connected():
        client.publish(f"{TOPIC}/availability", "offline", qos=1, retain=True)
        time.sleep(0.2)  # for it to go out
    client.disconnect()
    return 0


def test(conf: dict[str, str], volume: float, command: list[str] | None = None) -> int:
    player = Player(conf.get("SPEAKER", ""), load_tones(Path(conf["SOUND"])), command)
    print(f"Playing a chirp and 2 seconds of siren on {player.speaker or '(no speaker)'} at {volume:.0%} volume.",
          flush=True)
    for tone, seconds in (("chirp", 1.0), ("siren", 2.0)):
        player.on(tone, seconds, volume, 10, tone)
        end, heard = time.monotonic() + seconds + 0.3, False
        while time.monotonic() < end:
            heard = heard or player.sounding
            time.sleep(0.02)
        player.off()
        if not heard:
            print(f"It didn't play: {player.problem or 'no reason given'}")
            return 1
    print("Played. If you heard nothing, the sound went to the wrong speaker or it is switched off.")
    return 0


# -- finding the speaker -----------------------------------------------------------


def find_speakers(aplay: str, sys_root: Path = Path("/sys")) -> list[tuple[str, str, str]]:
    """(kind, ALSA name, description) of each output that could work, best first."""
    found = []
    for m in re.finditer(r"^card (\d+): (\S+) \[(.*?)\], device (\d+)", aplay, re.MULTILINE):
        number, card, label = m[1], m[2], m[3]
        if any(card_of(f[1]) == card for f in found):
            continue
        device = os.path.realpath(sys_root / "class/sound" / f"card{number}" / "device")
        if "hdmi" in card.lower():
            port = re.search(r"(\d+)$", card)
            connector = f"HDMI-A-{int(port[1]) + 1}" if port else "HDMI-A-1"
            status = [p.read_text().strip() for p in (sys_root / "class/drm").glob(f"card*-{connector}/status")]
            if "connected" not in status:
                continue  # nothing plugged in there
            kind, rank = "HDMI", 2
        elif "/usb" in device:
            kind, rank = "USB", 0
        else:
            kind, rank = "built-in", 1
        found.append((kind, f"sysdefault:CARD={card}", label, rank))
    return [f[:3] for f in sorted(found, key=lambda f: f[3])]


def detect() -> int:
    """First line: the speaker. Others: what else there is, on stderr."""
    out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    speakers = find_speakers(out)
    for kind, name, label in speakers:
        print(f"  {kind}: {label} ({name})", file=sys.stderr)
    if not speakers:
        return 1
    print(speakers[0][1])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The siren of a yardwatch camera computer")
    p.add_argument("action", choices=["serve", "test", "detect"])
    p.add_argument("--conf", type=Path, default=CONF)
    p.add_argument("--volume", type=float, default=0.05, help="for test: 0 to 1 (default 0.05)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    if args.action == "detect":
        return detect()
    conf = read_conf(args.conf)
    if args.action == "test":
        return test(conf, min(1.0, max(0.0, args.volume)))
    return serve(conf)


if __name__ == "__main__":
    sys.exit(main())
