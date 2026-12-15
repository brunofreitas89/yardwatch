"""Debounce / cooldown state machine.

Pure Python, no OpenCV or torch imports, and the clock is injectable so it can
be unit-tested with synthetic inputs and fake time.

    IDLE --person--> ARMED_CANDIDATE --N consecutive checks--> ALARMING
    ALARMING --zone clear for alarm_duration--> COOLDOWN --cooldown elapsed--> IDLE
    ARMED_CANDIDATE --more than miss_tolerance empty checks in a row--> IDLE

While ALARMING, every check that still sees a person pushes the alarm's end
time to `now + alarm_duration`, so the siren keeps going as long as someone
stays in (or keeps returning to) the zone. `max_alarm_seconds` caps one
incident so a false positive that never leaves (a statue, a coat on a chair)
cannot sound forever; after the cap it goes through cooldown and must pass
the debounce again.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    IDLE = "IDLE"
    ARMED_CANDIDATE = "ARMED_CANDIDATE"
    ALARMING = "ALARMING"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class StepResult:
    previous: State
    state: State
    triggered: bool  # True only on the check that started an alarm
    extended: bool = False  # True when this check pushed the alarm's end time out

    @property
    def changed(self) -> bool:
        return self.previous != self.state


class TriggerStateMachine:
    def __init__(
        self,
        frames_to_trigger: int,
        alarm_duration_seconds: float,
        cooldown_seconds: float,
        miss_tolerance: int = 0,
        max_alarm_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if frames_to_trigger < 1:
            raise ValueError("frames_to_trigger must be >= 1")
        if miss_tolerance < 0:
            raise ValueError("miss_tolerance must be >= 0")
        if max_alarm_seconds is not None and max_alarm_seconds < alarm_duration_seconds:
            raise ValueError("max_alarm_seconds must be >= alarm_duration_seconds")
        self.frames_to_trigger = frames_to_trigger
        self.alarm_duration = alarm_duration_seconds
        self.cooldown = cooldown_seconds
        self.miss_tolerance = miss_tolerance
        self.max_alarm = max_alarm_seconds
        self._clock = clock
        self._alarm_started = 0.0
        self._alarm_until = 0.0

        self.state = State.IDLE
        self.hits = 0  # consecutive checks with a person in the zone
        self._misses = 0  # consecutive empty checks while a candidate
        self._state_since = clock()

    def update(self, person_in_zone: bool) -> StepResult:
        """Feed one inference check. Returns what happened on this step."""
        previous = self.state
        now = self._clock()
        self._advance_timers(now)

        triggered = extended = False
        if self.state is State.IDLE:
            if person_in_zone:
                self.hits, self._misses = 1, 0
                self._enter(State.ARMED_CANDIDATE, now)
                triggered = self._maybe_trigger(now)
        elif self.state is State.ARMED_CANDIDATE:
            if person_in_zone:
                self.hits += 1
                self._misses = 0
                triggered = self._maybe_trigger(now)
            else:
                self._misses += 1
                if self._misses > self.miss_tolerance:
                    self._reset_to_idle(now)
        elif self.state is State.ALARMING and person_in_zone:
            extended = self._extend(now)
        # COOLDOWN ignores detections; only time moves it on.

        return StepResult(previous=previous, state=self.state, triggered=triggered, extended=extended)

    @property
    def alarm_remaining(self) -> float:
        """Seconds until the alarm ends if nobody else is seen (0 unless ALARMING)."""
        if self.state is not State.ALARMING:
            return 0.0
        return max(0.0, self._alarm_until - self._clock())

    @property
    def alarm_elapsed(self) -> float:
        """Seconds since the current (or last) alarm started."""
        end = self._clock() if self.state is State.ALARMING else self._alarm_until
        return max(0.0, end - self._alarm_started)

    def tick(self) -> StepResult:
        """Advance time-based transitions without a new detection result."""
        previous = self.state
        self._advance_timers(self._clock())
        return StepResult(previous=previous, state=self.state, triggered=False)

    def reset(self) -> StepResult:
        """Back to IDLE from any state, ending a running alarm now (disarmed).
        Whoever is in the zone next has to pass the normal debounce."""
        previous = self.state
        now = self._clock()
        if self.state is State.ALARMING:
            self._alarm_until = min(self._alarm_until, now)
        self._reset_to_idle(now)
        return StepResult(previous=previous, state=self.state, triggered=False)

    # -- internals ---------------------------------------------------------

    def _maybe_trigger(self, now: float) -> bool:
        if self.hits >= self.frames_to_trigger:
            self._enter(State.ALARMING, now)
            self._alarm_started = now
            self._alarm_until = now + self.alarm_duration
            return True
        return False

    def _extend(self, now: float) -> bool:
        until = now + self.alarm_duration
        if self.max_alarm is not None:
            until = min(until, self._alarm_started + self.max_alarm)
        if until > self._alarm_until:
            self._alarm_until = until
            return True
        return False

    def _advance_timers(self, now: float) -> None:
        # Loop so a long gap between calls can pass through several states.
        while True:
            elapsed = now - self._state_since
            if self.state is State.ALARMING and now >= self._alarm_until:
                self._enter(State.COOLDOWN, self._alarm_until)
            elif self.state is State.COOLDOWN and elapsed >= self.cooldown:
                self._reset_to_idle(self._state_since + self.cooldown)
            else:
                return

    def _reset_to_idle(self, at: float) -> None:
        self.hits, self._misses = 0, 0
        self._enter(State.IDLE, at)

    def _enter(self, state: State, at: float) -> None:
        self.state = state
        self._state_since = at
