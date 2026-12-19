"""Keeps track of parts that stop working: the camera, recording, the remote siren.

A security system that has gone blind must say so. Each part gets an `Outage`,
told on every look whether the part works. After a short grace time (a camera
may drop out for a second) it writes an error to the log and an `outage_start`
event, and gives the preview a line to show; when the part is back, an
`outage_end` event with how long it was gone.
"""

from __future__ import annotations

import logging
from datetime import date

from .events import EventLog, WallClock, iso

log = logging.getLogger(__name__)

CAMERA, RECORDING, SIREN = "camera", "recording", "siren"
MESSAGES = {
    # what: (while it lasts, when it's over)
    CAMERA: ("CAMERA LOST: not watching", "camera is back"),
    RECORDING: ("NOT RECORDING", "recording again"),
    SIREN: ("REMOTE SIREN DOWN", "remote siren is back"),
}
GRACE_SECONDS = {CAMERA: 5.0, RECORDING: 20.0, SIREN: 8.0}


class Outage:
    def __init__(self, what: str, events: EventLog, wall: WallClock, grace: float | None = None) -> None:
        self.what = what
        self.grace = GRACE_SECONDS[what] if grace is None else grace
        self._events = events
        self._wall = wall
        self._since: float | None = None
        self._reported: date | None = None  # the last day whose log has it
        self._reason = ""

    @property
    def text(self) -> str:
        """For the preview; "" while all is well."""
        if self._reported is None:
            return ""
        return f"{MESSAGES[self.what][0]} since {self._wall(self._since):%H:%M:%S}" + (
            f" ({self._reason})" if self._reason else "")

    def update(self, ts: float, down_since: float | None, reason: str = "") -> None:
        """`down_since`: None if it works, else when it last did (source clock)."""
        if down_since is None:
            if self._reported is not None:
                log.warning("%s after %.0fs", MESSAGES[self.what][1], ts - self._since)
                self._events.emit("outage_end", self._wall(ts), what=self.what,
                                  start=iso(self._wall(self._since)), duration_s=round(ts - self._since, 1))
            self._since = self._reported = None
            return
        if self._since is None:
            self._since = down_since
        self._reason = reason
        if ts - self._since < self.grace:
            return
        today = self._wall(ts).date()
        if today == self._reported:
            return
        fields = {"reason": reason} if reason else {}
        if self._reported is None:
            log.error("%s", f"{MESSAGES[self.what][0]}, since {self._wall(self._since):%H:%M:%S}"
                            + (f": {reason}" if reason else ""))
        else:  # reports read one day's file, so each day starts by saying it's still down
            fields["carried_over"] = True
        self._reported = today
        self._events.emit("outage_start", self._wall(ts), what=self.what,
                          start=iso(self._wall(self._since)), **fields)
