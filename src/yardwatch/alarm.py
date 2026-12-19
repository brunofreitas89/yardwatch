"""Alarm sinks.

The detector only talks to the `Alarm` interface. New outputs (Telegram,
relay-driven siren, ...) are added as new subclasses and combined with
`CompositeAlarm`, without touching the detection loop.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlarmEvent:
    timestamp: datetime
    people_in_zone: int
    snapshot_path: Path | None = None
    extra: dict = field(default_factory=dict)


class Alarm(ABC):
    @abstractmethod
    def trigger(self, event: AlarmEvent) -> None:
        """Start alerting. Must return quickly (never block the detection loop)."""

    @abstractmethod
    def stop(self) -> None:
        """Stop alerting immediately. Must be safe to call at any time."""

    def extend(self, seconds: float) -> None:
        """The intruder is still there: keep alerting for at least `seconds` more.

        Called on every check that still sees a person during an alarm, so it
        must be cheap. One-shot sinks (e.g. a Telegram message) should ignore it,
        which is the default.
        """

    def close(self) -> None:
        """Release resources at shutdown."""
        self.stop()

    @property
    def problem(self) -> str:
        """What would keep this alarm from sounding right now; "" if nothing known."""
        return ""


class LogAlarm(Alarm):
    """Writes the alarm to the log. Used for --mute runs and as an audit trail."""

    def trigger(self, event: AlarmEvent) -> None:
        log.warning(
            "ALARM people_in_zone=%d snapshot=%s", event.people_in_zone, event.snapshot_path
        )

    def stop(self) -> None:
        pass


class ChirpAlarm(Alarm):
    """Walk-test stand-in for the siren: one short system sound per trigger."""

    SOUND = Path("/System/Library/Sounds/Glass.aiff")

    def __init__(self, sound: Path | None = None) -> None:
        self.sound = Path(sound or self.SOUND)

    def trigger(self, event: AlarmEvent) -> None:
        if not self.sound.exists():
            log.warning("walk test: chirp sound %s not found", self.sound)
            return
        try:
            subprocess.Popen(["afplay", str(self.sound)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            log.exception("walk test: could not play chirp")

    def stop(self) -> None:
        pass


class CompositeAlarm(Alarm):
    """Fans out to several alarms; one failing sink never blocks the others."""

    def __init__(self, alarms: list[Alarm]) -> None:
        self.alarms = list(alarms)

    def trigger(self, event: AlarmEvent) -> None:
        for a in self.alarms:
            try:
                a.trigger(event)
            except Exception:
                log.exception("alarm sink %s failed to trigger", type(a).__name__)

    def stop(self) -> None:
        for a in self.alarms:
            try:
                a.stop()
            except Exception:
                log.exception("alarm sink %s failed to stop", type(a).__name__)

    def extend(self, seconds: float) -> None:
        for a in self.alarms:
            try:
                a.extend(seconds)
            except Exception:
                log.exception("alarm sink %s failed to extend", type(a).__name__)

    def close(self) -> None:
        for a in self.alarms:
            try:
                a.close()
            except Exception:
                log.exception("alarm sink %s failed to close", type(a).__name__)

    @property
    def problem(self) -> str:
        return "; ".join(p for a in self.alarms if (p := a.problem))


class AfplayAlarm(Alarm):
    """Loops a sound file with macOS `afplay`.

    A background thread relaunches afplay each time the file ends, until the
    deadline passes or stop() is called. trigger() sounds for `duration_seconds`;
    extend() pushes the deadline out while the intruder is still present.
    Triggering while already sounding is a no-op.
    """

    def __init__(
        self,
        sound_file: Path,
        duration_seconds: float,
        volume: float = 1.0,
        force_system_volume: bool = False,
    ) -> None:
        self.sound_file = Path(sound_file)
        self.duration = duration_seconds
        self.volume = volume
        self.force_system_volume = force_system_volume
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._deadline = 0.0
        self._ending = False  # sound thread decided to finish; it can't be extended

    @property
    def is_active(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._ending

    def _command(self) -> list[str]:
        return ["afplay", "-v", str(self.volume), str(self.sound_file)]

    def trigger(self, event: AlarmEvent) -> None:
        self._start_or_extend(self.duration, start_only=True)

    def extend(self, seconds: float) -> None:
        if seconds > 0:
            self._start_or_extend(seconds, start_only=False)

    def _start_or_extend(self, seconds: float, start_only: bool) -> None:
        with self._lock:
            until = time.monotonic() + seconds
            if self.is_active:
                if not start_only:
                    self._deadline = max(self._deadline, until)
                return
            # Not sounding: start. For extend() this covers the race where the
            # sound thread finished a moment before the extension arrived.
            old = self._thread
            if old is not None and old.is_alive():
                old.join(timeout=5)  # let it restore the system volume first
            self._deadline = until
            self._ending = False
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="afplay-alarm", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5)

    def _keep_going(self) -> bool:
        with self._lock:
            if self._stop.is_set() or time.monotonic() >= self._deadline:
                self._ending = True
                return False
            return True

    def _run(self) -> None:
        saved_volume = _get_system_volume() if self.force_system_volume else None
        if saved_volume is not None:
            _set_system_volume(100, muted=False)
        started = time.monotonic()
        log.info("alarm sound started")
        try:
            while self._keep_going():
                try:
                    self._proc = subprocess.Popen(
                        self._command(),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                except OSError:
                    log.exception("could not launch alarm player")
                    self._ending = True
                    return
                while self._proc.poll() is None:
                    if self._stop.wait(0.1) or time.monotonic() >= self._deadline:
                        break
                if self._proc.poll() is None:
                    _terminate(self._proc)
                elif self._proc.returncode != 0:
                    err = self._proc.stderr.read().decode(errors="replace").strip() if self._proc.stderr else ""
                    log.error("alarm player exited with %s: %s", self._proc.returncode, err)
                    self._stop.wait(1.0)  # don't spin on a broken file
        finally:
            if self._proc is not None and self._proc.poll() is None:
                _terminate(self._proc)
            self._proc = None
            if saved_volume is not None:
                _set_system_volume(*saved_volume)
            log.info("alarm sound stopped after %.1fs", time.monotonic() - started)


def _terminate(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _osascript(script: str) -> str | None:
    try:
        out = subprocess.run(
            ["osascript", "-e", script], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        log.warning("osascript failed: %s", script)
        return None


def _get_system_volume() -> tuple[int, bool] | None:
    out = _osascript("get {output volume, output muted} of (get volume settings)")
    if not out:
        return None
    try:
        vol, muted = [s.strip() for s in out.split(",")]
        return int(vol), muted == "true"
    except ValueError:
        return None


def _set_system_volume(volume: int, muted: bool) -> None:
    _osascript(f"set volume output volume {int(volume)} output muted {str(muted).lower()}")
