import pytest

from yardwatch.state import State, TriggerStateMachine


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make(frames=3, alarm=10.0, cooldown=20.0, miss_tolerance=0):
    clock = FakeClock()
    sm = TriggerStateMachine(frames, alarm, cooldown, miss_tolerance=miss_tolerance, clock=clock)
    return sm, clock


def feed(sm, seq):
    return [sm.update(x) for x in seq]


def test_starts_idle_and_stays_idle_without_people():
    sm, _ = make()
    results = feed(sm, [False] * 10)
    assert sm.state is State.IDLE
    assert not any(r.triggered for r in results)


def test_triggers_after_n_consecutive_checks():
    sm, _ = make(frames=3)
    r1, r2, r3 = feed(sm, [True, True, True])
    assert r1.state is State.ARMED_CANDIDATE and not r1.triggered
    assert r2.state is State.ARMED_CANDIDATE and not r2.triggered
    assert r3.state is State.ALARMING and r3.triggered
    assert r3.changed


def test_gap_resets_debounce():
    sm, _ = make(frames=3)
    results = feed(sm, [True, True, False, True, True])
    assert sm.state is State.ARMED_CANDIDATE
    assert sm.hits == 2
    assert not any(r.triggered for r in results)
    assert results[2].state is State.IDLE


def test_miss_tolerance_absorbs_single_gap():
    sm, _ = make(frames=3, miss_tolerance=1)
    results = feed(sm, [True, True, False, True])
    assert results[-1].triggered
    assert sm.state is State.ALARMING


def test_miss_tolerance_exceeded_resets():
    sm, _ = make(frames=3, miss_tolerance=1)
    feed(sm, [True, True, False, False])
    assert sm.state is State.IDLE
    assert sm.hits == 0


def test_frames_to_trigger_one_fires_immediately():
    sm, _ = make(frames=1)
    r = sm.update(True)
    assert r.triggered and r.state is State.ALARMING


def test_no_retrigger_while_alarming_or_cooling_down():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    assert sm.state is State.ALARMING

    clock.advance(5)
    assert not any(r.triggered for r in feed(sm, [True] * 5))
    assert sm.state is State.ALARMING

    clock.advance(15)  # t=20; last sighting t=5 -> alarm ended t=15, cooldown until t=35
    r = sm.update(True)
    assert r.state is State.COOLDOWN and not r.triggered and not r.extended

    clock.advance(14.9)  # t=34.9, still in cooldown
    assert not any(r.triggered or r.extended for r in feed(sm, [True] * 5))
    assert sm.state is State.COOLDOWN


def make_capped(max_alarm, frames=2, alarm=10, cooldown=20):
    clock = FakeClock()
    sm = TriggerStateMachine(frames, alarm, cooldown, max_alarm_seconds=max_alarm, clock=clock)
    return sm, clock


def test_alarm_keeps_sounding_while_person_present():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    for _ in range(12):  # 60s of someone lingering, seen every 5s
        clock.advance(5)
        r = sm.update(True)
        assert r.state is State.ALARMING and r.extended and not r.triggered
    assert sm.alarm_elapsed == pytest.approx(60)


def test_alarm_ends_duration_after_last_sighting():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    clock.advance(7)
    sm.update(True)  # last sighting at t=7 -> alarm until t=17
    assert sm.alarm_remaining == pytest.approx(10)
    clock.advance(9.9)
    assert sm.update(False).state is State.ALARMING
    clock.advance(0.1)
    r = sm.update(False)
    assert r.previous is State.ALARMING and r.state is State.COOLDOWN
    assert sm.alarm_elapsed == pytest.approx(17)


def test_intruder_leaving_and_returning_during_alarm_keeps_it_going():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    clock.advance(8)
    feed(sm, [False] * 3)  # stepped out
    clock.advance(1)
    r = sm.update(True)  # back at t=9, before the alarm ran out
    assert r.extended and r.state is State.ALARMING
    clock.advance(9)
    assert sm.update(False).state is State.ALARMING  # t=18 < 19


def test_empty_checks_do_not_extend():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    clock.advance(5)
    assert not any(r.extended for r in feed(sm, [False] * 5))
    clock.advance(5)
    assert sm.tick().state is State.COOLDOWN


def test_max_alarm_cap_stops_a_never_leaving_detection():
    sm, clock = make_capped(max_alarm=30, alarm=10, cooldown=20)
    feed(sm, [True, True])
    states = []
    for _ in range(40):  # 40s of a "person" that never leaves
        clock.advance(1)
        states.append(sm.update(True).state)
    assert states[28] is State.ALARMING  # t=29
    assert states[29] is State.COOLDOWN  # t=30: cap reached
    assert sm.alarm_elapsed == pytest.approx(30)
    # After cooldown the debounce has to pass again before it re-triggers.
    clock.advance(20)
    r1, r2 = feed(sm, [True, True])
    assert r1.state is State.ARMED_CANDIDATE and r2.triggered


def test_extension_reports_false_once_capped():
    sm, clock = make_capped(max_alarm=12, alarm=10)
    feed(sm, [True, True])
    clock.advance(1)
    assert sm.update(True).extended  # until 11
    clock.advance(1)
    assert sm.update(True).extended  # until 12 (cap)
    clock.advance(1)
    assert not sm.update(True).extended  # still capped at 12
    assert sm.alarm_remaining == pytest.approx(9)


def test_alarm_remaining_zero_outside_alarm():
    sm, _ = make()
    assert sm.alarm_remaining == 0


def test_returns_to_idle_after_cooldown_then_can_retrigger():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    clock.advance(10)
    sm.tick()
    assert sm.state is State.COOLDOWN
    clock.advance(20)
    r = sm.tick()
    assert r.state is State.IDLE and r.previous is State.COOLDOWN

    results = feed(sm, [True, True])
    assert results[-1].triggered


def test_long_gap_passes_through_cooldown_to_idle_in_one_call():
    sm, clock = make(frames=2, alarm=10, cooldown=20)
    feed(sm, [True, True])
    clock.advance(1000)
    r = sm.update(True)
    # Cooldown finished long ago: this detection starts a fresh candidate.
    assert r.previous is State.ALARMING
    assert r.state is State.ARMED_CANDIDATE
    assert sm.hits == 1


def test_person_present_through_cooldown_needs_fresh_debounce():
    sm, clock = make(frames=3, alarm=10, cooldown=20)
    feed(sm, [True] * 3)
    clock.advance(30)
    r1 = sm.update(True)
    assert r1.state is State.ARMED_CANDIDATE and not r1.triggered
    r2, r3 = feed(sm, [True, True])
    assert r3.triggered


def test_zero_cooldown():
    sm, clock = make(frames=1, alarm=10, cooldown=0)
    sm.update(True)
    clock.advance(10)
    r = sm.update(True)
    assert r.triggered


@pytest.mark.parametrize("kwargs", [{"frames": 0}, {"miss_tolerance": -1}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def test_cap_shorter_than_duration_rejected():
    with pytest.raises(ValueError):
        make_capped(max_alarm=5, alarm=10)
