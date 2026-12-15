"""Armed / disarmed: may a person in an alarm area sound the siren?

Disarmed only silences the siren. Detection, visits, clips and logs carry on.

    uv run yardwatch-alarm            # armed or disarmed, and why
    uv run yardwatch-alarm disarm
    uv run yardwatch-alarm arm

A choice made by hand (that command, or `a` in the preview window) is kept in a
small JSON file, `arming.state_file`, which a running yardwatch watches. So it
works from another terminal and survives a restart.

With a schedule (`arming.schedule`), a choice made by hand holds until the next
scheduled change, like a thermostat's "hold", and then the schedule takes over
again. (Home Assistant's schedule_state add-on has the same idea: an override
with an end time, on top of a schedule.)

The rule for anything doubtful is: armed. No file means nobody has chosen, so
armed. A file that can't be read or makes no sense also means armed, with an
error in the log, because it may be hiding a choice we can't see.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import load_config
from .events import iso
from .schedule import Schedule

log = logging.getLogger(__name__)

POLL_SECONDS = 0.25
# A choice dated later than this from now means the file or the clock is wrong.
MAX_FUTURE_SECONDS = 300

DEFAULT, MANUAL, SCHEDULE = "default", "manual", "schedule"
UNREADABLE, WALK_TEST = "unreadable state file", "walk test"


@dataclass(frozen=True)
class Choice:
    """A manual arm/disarm."""

    armed: bool
    set_at: float  # epoch seconds
    by: str  # "command" or "preview"
    until: float | None = None  # the next scheduled change when it was made


@dataclass(frozen=True)
class ArmState:
    armed: bool
    cause: str
    by: str | None = None  # who made a manual choice
    until: float | None = None  # when the schedule will next switch it over

    @property
    def word(self) -> str:
        return "ARMED" if self.armed else "DISARMED"

    def describe(self) -> str:
        why = f"{self.cause}, {self.by}" if self.by else self.cause
        until = f" until {datetime.fromtimestamp(self.until):%a %H:%M}" if self.until else ""
        return f"{self.word}{until} ({why})"

    def fields(self) -> dict:
        """For the event log."""
        out: dict = {"armed": self.armed, "cause": self.cause}
        if self.by:
            out["by"] = self.by
        if self.until:
            out["until"] = iso(datetime.fromtimestamp(self.until).astimezone())
        return out


# -- state file --------------------------------------------------------------------


def write_choice(path: Path, choice: Choice) -> None:
    """Replace the file in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "armed": choice.armed,
        "set_at": datetime.fromtimestamp(choice.set_at).astimezone().isoformat(),
        "by": choice.by,
        "until": datetime.fromtimestamp(choice.until).astimezone().isoformat() if choice.until else None,
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_choice(path: Path) -> Choice | None:
    """The manual choice, or None if nobody has made one. Raises OSError or
    ValueError if there is a file but it can't be trusted."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("armed"), bool):
        raise ValueError('"armed" must be true or false')
    try:
        set_at = _epoch(data["set_at"])
        until = _epoch(data["until"]) if data.get("until") is not None else None
    except (KeyError, TypeError) as e:
        raise ValueError(f"bad or missing time: {e!r}") from None
    if set_at > time.time() + MAX_FUTURE_SECONDS:
        raise ValueError(f"set_at is in the future: {data['set_at']}")
    return Choice(data["armed"], set_at, str(data.get("by", "unknown")), until)


def _epoch(value: str) -> float:
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        raise ValueError(f"time has no UTC offset: {value}")
    return when.timestamp()


# -- the state -------------------------------------------------------------------


class Arming:
    """Answers "armed right now?" for the main loop.

    `state_file=None` keeps manual choices in memory: video-file runs use that so
    testing a clip can't disarm (or be disarmed by) the live system. `fixed`
    pins the answer (walk tests, which must always test the alarm).
    """

    def __init__(self, state_file: Path | None = None, schedule: Schedule | None = None,
                 fixed: ArmState | None = None) -> None:
        self.state_file = state_file
        self.schedule = schedule or Schedule([])
        self.fixed = fixed
        self._lock = threading.Lock()
        self._choice: Choice | None = None
        self._error: str | None = None
        self._signature: object = None
        self._broken = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reload()

    def reload(self) -> None:
        """Read the state file again if it has changed since the last look."""
        if self.state_file is None or self.fixed is not None:
            return
        with self._lock:
            signature = _signature(self.state_file)
            if signature == self._signature and self._error is None:
                return
            try:
                self._choice, error = read_choice(self.state_file), None
            except (OSError, ValueError) as e:  # ValueError covers bad JSON and bad UTF-8
                self._choice, error = None, f"{type(e).__name__}: {e}"
            if error and error != self._error:
                log.error(
                    "cannot read arm state %s (%s): staying ARMED. Run `yardwatch-alarm arm` "
                    "or `yardwatch-alarm disarm` to replace it.", self.state_file, error,
                )
            self._signature, self._error = signature, error

    def at(self, when: datetime) -> ArmState:
        """The state at `when`. Never raises: if it can't tell, it's armed."""
        if self.fixed is not None:
            return self.fixed
        try:
            with self._lock:
                state = self._evaluate(when.timestamp())
            self._broken = False
            return state
        except Exception:
            if not self._broken:
                log.exception("could not work out the arm state: staying ARMED")
            self._broken = True
            return ArmState(True, "error")

    def _evaluate(self, now: float) -> ArmState:
        if self._error is not None:
            return ArmState(True, UNREADABLE)
        choice = self._choice
        if choice is not None:
            until = self._hold_until(choice)
            if until is None:
                return ArmState(choice.armed, MANUAL, choice.by)
            if now < until:
                # If the schedule then wants the same thing, nothing switches until
                # the change after that: disarmed at 01:00 means until 23:00, not 06:00.
                armed_then, change_after = self._scheduled(until)
                return ArmState(choice.armed, MANUAL, choice.by,
                                until if armed_then != choice.armed else change_after)
        armed, change = self._scheduled(now)
        return ArmState(armed, SCHEDULE if self.schedule else DEFAULT, until=change)

    def _scheduled(self, t: float) -> tuple[bool, float | None]:
        return self.schedule.at(t) if self.schedule else (True, None)

    def _hold_until(self, choice: Choice) -> float | None:
        """When a choice lapses. Besides the time stored with it, the current
        schedule counts too: if one was added since, an old "disarm" must not
        hold it off for good."""
        ends = [choice.until, self._scheduled(choice.set_at)[1]]
        return min((e for e in ends if e is not None), default=None)

    def choose(self, armed: bool, when: datetime, by: str) -> None:
        """Arm or disarm by hand. Takes effect even if it can't be saved."""
        if self.fixed is not None:
            log.info("the alarm stays armed during a %s", self.fixed.cause)
            return
        now = when.timestamp()
        with self._lock:
            choice = Choice(armed, now, by, self._scheduled(now)[1])
            self._choice, self._error = choice, None
            if self.state_file is None:
                return
            try:
                write_choice(self.state_file, choice)
                self._signature = None  # look again, in case someone else wrote just after
            except OSError:
                log.exception("could not save the arm state; it will be lost on restart")
                self._signature = _signature(self.state_file)  # don't go back to the old file

    # -- watching the file --

    def watch(self, silence: Callable[[], None]) -> None:
        """Follow the state from a thread, and call `silence` on every look while
        disarmed. The main loop only runs when a frame arrives, so without this a
        camera that drops out mid-alarm would leave the siren deaf to `disarm`.

        Every look, not only when it changes: the main loop may have decided to
        sound the siren just before the disarm and start it just after. `silence`
        must therefore be cheap when there is nothing to stop."""
        if self.fixed is not None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._watch, args=(silence,),
                                        name="arming", daemon=True)
        self._thread.start()

    def _watch(self, silence: Callable[[], None]) -> None:
        while not self._stop.wait(POLL_SECONDS):
            try:
                self.reload()
                if not self.at(datetime.now()).armed:
                    silence()
            except Exception:
                log.exception("arm state watcher failed; trying again")

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)


def _signature(path: Path) -> object:
    """Changes whenever the file does."""
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino
    except OSError as e:
        return e.errno


# -- yardwatch-alarm ---------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="yardwatch-alarm",
        description="Arm or disarm the siren, also while yardwatch is running",
    )
    p.add_argument("action", nargs="?", choices=["status", "arm", "disarm"], default="status")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    now = datetime.now()
    schedule = Schedule(cfg.arming.schedule)
    if args.action != "status":
        choice = Choice(args.action == "arm", now.timestamp(), "command", schedule.at(now.timestamp())[1])
        try:
            write_choice(cfg.arming.state_file, choice)
        except OSError as e:
            print(f"Nothing changed: can't write {cfg.arming.state_file}: {e}", file=sys.stderr)
            return 1
    state = Arming(cfg.arming.state_file, schedule).at(now)  # logs the reason if unreadable
    print(state.describe())
    if not state.armed:
        print("The siren won't sound. People are still detected, recorded and logged.")
    if state.until:
        print(f"Next change: {datetime.fromtimestamp(state.until):%a %d %b %H:%M}, "
              f"{'disarmed' if state.armed else 'armed'} by the schedule.")
    if args.action != "status":
        print("If yardwatch is running, it follows within a second.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
