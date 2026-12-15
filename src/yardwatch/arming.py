"""Armed / disarmed: may a person in an alarm area sound the siren?

Disarmed only silences the siren. Detection, visits, clips and logs carry on.

    uv run yardwatch-alarm            # armed or disarmed, and why
    uv run yardwatch-alarm disarm
    uv run yardwatch-alarm arm

A choice made by hand (that command, or `a` in the preview window) is kept in a
small JSON file, `arming.state_file`, which a running yardwatch watches. So it
works from another terminal and survives a restart.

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

log = logging.getLogger(__name__)

POLL_SECONDS = 0.25
# A choice dated later than this from now means the file or the clock is wrong.
MAX_FUTURE_SECONDS = 300

DEFAULT, MANUAL, UNREADABLE, WALK_TEST = "default", "manual", "unreadable state file", "walk test"


@dataclass(frozen=True)
class Choice:
    """A manual arm/disarm."""

    armed: bool
    set_at: float  # epoch seconds
    by: str  # "command" or "preview"


@dataclass(frozen=True)
class ArmState:
    armed: bool
    cause: str
    by: str | None = None  # who made a manual choice

    @property
    def word(self) -> str:
        return "ARMED" if self.armed else "DISARMED"

    def describe(self) -> str:
        why = f"{self.cause}, {self.by}" if self.by else self.cause
        return f"{self.word} ({why})"

    def fields(self) -> dict:
        """For the event log."""
        return {"armed": self.armed, "cause": self.cause, **({"by": self.by} if self.by else {})}


# -- state file --------------------------------------------------------------------


def write_choice(path: Path, choice: Choice) -> None:
    """Replace the file in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "armed": choice.armed,
        "set_at": datetime.fromtimestamp(choice.set_at).astimezone().isoformat(),
        "by": choice.by,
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
    except (KeyError, TypeError) as e:
        raise ValueError(f"bad or missing time: {e!r}") from None
    if set_at > time.time() + MAX_FUTURE_SECONDS:
        raise ValueError(f"set_at is in the future: {data['set_at']}")
    return Choice(data["armed"], set_at, str(data.get("by", "unknown")))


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

    def __init__(self, state_file: Path | None = None, fixed: ArmState | None = None) -> None:
        self.state_file = state_file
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
        if self._choice is not None:
            return ArmState(self._choice.armed, MANUAL, self._choice.by)
        return ArmState(True, DEFAULT)

    def choose(self, armed: bool, when: datetime, by: str) -> None:
        """Arm or disarm by hand. Takes effect even if it can't be saved."""
        if self.fixed is not None:
            log.info("the alarm stays armed during a %s", self.fixed.cause)
            return
        choice = Choice(armed, when.timestamp(), by)
        with self._lock:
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

    def watch(self, on_disarm: Callable[[], None]) -> None:
        """Follow the state from a thread, and call `on_disarm` when it changes to
        disarmed. The main loop only runs when a frame arrives, so without this a
        camera that drops out mid-alarm would leave the siren deaf to `disarm`."""
        if self.fixed is not None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._watch, args=(on_disarm,),
                                        name="arming", daemon=True)
        self._thread.start()

    def _watch(self, on_disarm: Callable[[], None]) -> None:
        armed = self.at(datetime.now()).armed
        while not self._stop.wait(POLL_SECONDS):
            try:
                self.reload()
                was, armed = armed, self.at(datetime.now()).armed
                if was and not armed:
                    on_disarm()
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
    if args.action != "status":
        choice = Choice(args.action == "arm", now.timestamp(), "command")
        try:
            write_choice(cfg.arming.state_file, choice)
        except OSError as e:
            print(f"Nothing changed: can't write {cfg.arming.state_file}: {e}", file=sys.stderr)
            return 1
    state = Arming(cfg.arming.state_file).at(now)  # logs the reason if unreadable
    print(state.describe())
    if not state.armed:
        print("The siren won't sound. People are still detected, recorded and logged.")
    if args.action != "status":
        print("If yardwatch is running, it follows within a second.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
