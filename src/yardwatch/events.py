"""Activity event log: one JSON object per line, one file per day.

    events/2026-12-14.jsonl

Every line has "ts" (local time, ISO 8601 with offset) and "type". These files
are the source for `yardwatch-report` and are meant to be easy to hand to an
LLM or grep. Event types:

    run_start    run_stop
    visit_start  area_enter  area_exit  visit_end
    alarm_start  alarm_end
    clip_saved
    arm_state    (armed or disarmed, and why)
    outage_start outage_end  (camera, recording or remote siren not working)
    siren_fallback           (the remote siren didn't answer; this Mac sounded)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)


class WallClock:
    """Maps source timestamps (monotonic for live, video time for files) to
    local wall-clock datetimes."""

    def __init__(self, live: bool, start: datetime | None = None) -> None:
        self.live = live
        self.start = (start or datetime.now()).astimezone()

    def __call__(self, ts: float) -> datetime:
        if self.live:
            return datetime.fromtimestamp(time.time() - (time.monotonic() - ts)).astimezone()
        return self.start + timedelta(seconds=ts)


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


class EventLog:
    def __init__(self, folder: Path, extra: dict | None = None, keep: bool = False) -> None:
        """`extra` is added to every record (walk tests add {"test": True});
        with keep=True records are also kept in `self.records`."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # clip_saved is emitted from a worker thread
        self.extra = dict(extra or {})
        self.records: list[dict] | None = [] if keep else None

    def emit(self, type_: str, when: datetime, **fields) -> dict:
        record = {"ts": iso(when), "type": type_, **fields, **self.extra}
        if self.records is not None:
            with self._lock:
                self.records.append(record)
        line = json.dumps(record, ensure_ascii=False, default=str)
        path = self.folder / f"{when:%Y-%m-%d}.jsonl"
        try:
            with self._lock, path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            log.exception("could not write event %s", type_)
        return record


def read_events(folder: Path, day: str) -> list[dict]:
    path = Path(folder) / f"{day}.jsonl"
    if not path.exists():
        return []
    events = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("skipping bad line %d in %s", n, path)
    return events
