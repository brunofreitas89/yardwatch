"""Weekly arming schedule: is this moment inside an armed range, and when does that change?

Works like Home Assistant's `schedule` (a weekly list of from/to ranges with a
"next event"), except that a range may cross midnight. A range belongs to the
day it starts on: `days: [fri]`, 23:00 to 06:00 ends on Saturday morning.

Times are local wall-clock times. When the clocks change, a range can start or end
at a time that happens twice or not at all that night. Both readings are
tried and the one that keeps the siren armed longer is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time, timedelta, tzinfo

from .config import DAYS, ScheduleRange

# A weekly schedule with any change at all has one within a week (plus a clock change).
HORIZON_SECONDS = 8 * 86400
# How long a result is reused, in case the Mac's time zone changes meanwhile.
CACHE_SECONDS = 60


class Schedule:
    def __init__(self, ranges: Sequence[ScheduleRange], tz: tzinfo | None = None) -> None:
        """`tz=None` is the Mac's own time zone."""
        self.tz = tz
        self._ranges = [
            (frozenset(DAYS.index(d) for d in r.days), _minutes(r.from_), _minutes(r.to)) for r in ranges
        ]
        self._cached: tuple[float, float, bool, float | None] | None = None

    def __bool__(self) -> bool:
        return bool(self._ranges)

    def at(self, t: float) -> tuple[bool, float | None]:
        """(armed, when that next changes or None if it never does), at epoch time `t`."""
        if self._cached is None or not self._cached[0] <= t < self._cached[1]:
            armed, change = self._work_out(t)
            self._cached = (t, min(t + CACHE_SECONDS, change or t + CACHE_SECONDS), armed, change)
        return self._cached[2], self._cached[3]

    def _work_out(self, t: float) -> tuple[bool, float | None]:
        for start, end in self._windows(datetime.fromtimestamp(t, self.tz).date()):
            if t < start:
                return False, start if start - t < HORIZON_SECONDS else None
            if t < end:
                return True, end if end - t < HORIZON_SECONDS else None
        return False, None

    def _windows(self, today: date) -> list[tuple[float, float]]:
        """Armed periods around `today` as epoch times, with touching ones joined
        (so 22:00-24:00 plus 00:00-06:00 has no change at midnight)."""
        spans = []
        for offset in range(-2, 11):
            day = today + timedelta(days=offset)
            for days, start, end in self._ranges:
                if day.weekday() in days:
                    until = end if end > start else end + 24 * 60
                    spans.append((min(self._instants(day, start)), max(self._instants(day, until))))
        merged: list[tuple[float, float]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def _instants(self, day: date, minutes: int) -> tuple[float, float]:
        """Both readings of a wall-clock time (PEP 495). They differ only for
        times that a clock change repeats or skips."""
        wall = datetime.combine(day + timedelta(days=minutes // 1440), time(minutes % 1440 // 60, minutes % 60))
        return (wall.replace(tzinfo=self.tz, fold=0).timestamp(),
                wall.replace(tzinfo=self.tz, fold=1).timestamp())


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)
