"""The siren on another computer: yardwatch's side talking to the real pi/siren.py,
with an in-process message broker that can break."""

import json
import threading
import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from test_pi import SWALLOW, siren, wait_for
from yardwatch import remote_siren
from yardwatch.alarm import Alarm, CompositeAlarm
from yardwatch.app import build_alarm
from yardwatch.config import AlarmConfig, RemoteSirenConfig, load_config
from yardwatch.remote_siren import CHIRP, RemoteSiren

from conftest import make_user_config


class Broker:
    """Delivers messages while `up`; QoS 0, nothing is kept."""

    def __init__(self):
        self.up = True
        self.clients = []
        self.sent = []  # (topic, message)

    def deliver(self, topic, payload):
        if not self.up:
            return
        payload = payload.encode() if isinstance(payload, str) else payload
        self.sent.append((topic, payload))
        for c in list(self.clients):
            if topic in c.topics:
                c.on_message(c, None, SimpleNamespace(topic=topic, payload=payload, retain=False))

    def drop(self):
        """The connection breaks, and both ends notice."""
        self.up = False
        for c in list(self.clients):
            c.on_disconnect(c, None, None, None, None)

    def restore(self):
        self.up = True
        for c in list(self.clients):
            c.on_connect(c, None, None, OK, None)


class Reason(int):
    value = property(int)
    is_failure = property(lambda self: int(self) >= 128)


OK = Reason(0)


class Client:
    def __init__(self, broker):
        self.broker, self.topics = broker, set()

    def subscribe(self, topics, qos=0):
        self.topics |= {topics} if isinstance(topics, str) else {t for t, _ in topics}

    def publish(self, topic, payload, qos=0, retain=False):
        self.broker.deliver(topic, payload)

    def is_connected(self):
        return self.broker.up

    def connect_async(self, *a, **k):
        self.broker.clients.append(self)

    def loop_start(self):
        if self.broker.up:
            self.on_connect(self, None, None, OK, None)

    def disconnect(self):
        if self in self.broker.clients:
            self.broker.clients.remove(self)

    def __getattr__(self, _name):  # username_pw_set, will_set, loop_stop, ...
        return lambda *a, **k: None


class Local(Alarm):
    """Stands in for this Mac's own siren."""

    def __init__(self):
        self.on, self.triggered = False, 0

    def trigger(self, event):
        self.triggered += 1
        self.on = True

    def extend(self, seconds):
        self.on = True

    def stop(self):
        self.on = False


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(remote_siren, "LEASE_SECONDS", 1.0)
    monkeypatch.setattr(remote_siren, "RENEW_SECONDS", 0.2)
    monkeypatch.setattr(remote_siren, "CONFIRM_SECONDS", 0.8)
    monkeypatch.setattr(remote_siren, "LOST_SECONDS", 0.6)
    monkeypatch.setattr(siren, "ON_REPORT_SECONDS", 0.2)
    monkeypatch.setattr(siren, "IDLE_REPORT_SECONDS", 0.2)
    broker = Broker()
    tones = siren.load_tones(siren.Path(__file__).resolve().parents[1] / "sounds" / "alarm.wav")
    player = siren.Player("fake", tones, SWALLOW, turn_up=lambda s: None)
    pi_client = Client(broker)
    service = siren.Service(pi_client, player)
    pi_client.connect_async()
    pi_client.on_connect(pi_client, None, None, 0, None)
    stop = threading.Event()
    threading.Thread(target=service.run, args=(stop,), daemon=True).start()
    monkeypatch.setattr(remote_siren.mqtt, "Client", lambda *a, **k: Client(broker))
    made = []

    def make(duration=20, **kw):
        s = RemoteSiren(RemoteSirenConfig(host="pi", password="pw"), duration, kw.pop("max_duration", 60),
                        fallback=Local(), **kw)
        made.append(s)
        assert wait_for(lambda: not s.problem)
        return s

    yield SimpleNamespace(broker=broker, player=player, make=make)
    for s in made:
        s.close()
    stop.set()
    player.off()


def test_sounds_there_and_not_here(setup):
    s = setup.make()
    started = time.monotonic()
    s.trigger(None)
    assert time.monotonic() - started < 0.05  # never waits for the network
    assert wait_for(lambda: s.confirmed) and setup.player.sounding
    time.sleep(1.5)  # longer than one ON lasts: it's being renewed
    assert setup.player.sounding and not s.fallback.on
    s.stop()
    assert wait_for(lambda: not setup.player.sounding, 0.5)


def test_ends_when_the_alarm_does(setup):
    s = setup.make(duration=0.8)
    s.trigger(None)
    assert wait_for(lambda: s.confirmed)
    s.extend(1.2)
    time.sleep(0.8)
    assert setup.player.sounding
    assert wait_for(lambda: not setup.player.sounding, 1.5)


def test_goes_silent_by_itself_when_yardwatch_is_gone(setup):
    s = setup.make()
    s.trigger(None)
    assert wait_for(lambda: setup.player.sounding)
    s._step = lambda now: None  # as if the Mac had crashed: nothing is said any more
    assert wait_for(lambda: not setup.player.sounding, 2)


def test_local_siren_at_once_if_the_connection_is_down(setup):
    s = setup.make()
    told = []
    s.on_fallback = told.append
    setup.broker.drop()
    assert "doesn't answer" in s.problem
    s.trigger(None)
    assert wait_for(lambda: s.fallback.on, 0.5)
    assert len(told) == 1 and "pi" in told[0]
    s.stop()
    assert not s.fallback.on


def test_local_siren_takes_over_when_the_network_goes_silent_halfway(setup):
    s = setup.make()
    s.trigger(None)
    assert wait_for(lambda: s.confirmed)
    setup.broker.up = False  # nobody is told: packets just vanish
    assert wait_for(lambda: s.fallback.on, 2)
    assert wait_for(lambda: not setup.player.sounding, 2)
    s.stop()
    assert not s.fallback.on


def test_local_siren_if_the_speaker_there_fails(setup):
    s = setup.make()
    setup.player.command = ["false"]
    s.trigger(None)
    assert wait_for(lambda: s.fallback.on, 2) and not s.confirmed


def test_disarmed_while_disconnected_stays_silent_afterwards(setup):
    s = setup.make()
    s.trigger(None)
    assert wait_for(lambda: s.confirmed)
    late = next(p for t, p in setup.broker.sent if t.endswith("/set"))
    setup.broker.drop()
    s.stop()
    setup.broker.restore()
    setup.broker.deliver("yardwatch/siren/set", late)  # was still on its way
    assert wait_for(lambda: s._reported.get("state") == "ON", 1) or not setup.player.sounding
    assert wait_for(lambda: not setup.player.sounding, 0.7)  # sooner than the ON would have ended


def test_stop_is_cheap_and_sends_nothing_when_idle(setup):
    s = setup.make()
    before = len([1 for t, _ in setup.broker.sent if t.endswith("/set")])
    started = time.monotonic()
    for _ in range(1000):  # the arming watcher does this 4 times a second while disarmed
        s.stop()
    assert time.monotonic() - started < 0.1
    time.sleep(0.2)
    assert len([1 for t, _ in setup.broker.sent if t.endswith("/set")]) == before


def test_another_yardwatch_does_not_end_a_real_alarm(setup):
    real, check = setup.make(), setup.make()
    real.trigger(None)
    assert wait_for(lambda: real.confirmed)
    check.stop()
    check.close()
    time.sleep(0.3)
    assert setup.player.sounding


def test_longest_duration_is_sent_along(setup):
    s = setup.make(max_duration=0.7)
    s.trigger(None)
    assert wait_for(lambda: s.confirmed)
    assert wait_for(lambda: not setup.player.sounding, 1.5)


def test_walk_test_chirps_there(setup):
    s = setup.make(tone=CHIRP)
    s.trigger(None)
    assert wait_for(lambda: s.confirmed) and setup.player.tone == "chirp"
    time.sleep(1.2)
    tones = {json.loads(p)["tone"] for t, p in setup.broker.sent if t.endswith("/set")}
    assert tones == {"chirp"} and not s.fallback.on and not setup.player.sounding


def test_walk_test_chirps_here_once_if_it_cannot_there(setup):
    s = setup.make(tone=CHIRP)
    setup.broker.drop()
    s.trigger(None)
    time.sleep(0.5)
    assert s.fallback.triggered == 1


def test_refused_password_is_named_and_not_shown(setup):
    s = setup.make()
    s._on_disconnect(None, None, None, None, None)
    s._on_connect(None, None, None, Reason(134), None)
    assert "refuses the user name or password" in s.problem
    assert "pw" not in repr(s.cfg)


# -- configuration -------------------------------------------------------------------


def kinds(alarm: CompositeAlarm):
    return [type(a).__name__ for a in alarm.alarms]


@pytest.mark.parametrize("play_on, walk_test, expected, fallback", [
    ("local", False, ["LogAlarm", "AfplayAlarm"], None),
    ("remote", False, ["LogAlarm", "RemoteSiren"], "AfplayAlarm"),
    ("both", False, ["LogAlarm", "AfplayAlarm", "RemoteSiren"], "NoneType"),
    ("local", True, ["LogAlarm", "ChirpAlarm"], None),
    ("remote", True, ["LogAlarm", "RemoteSiren"], "ChirpAlarm"),
    ("both", True, ["LogAlarm", "ChirpAlarm", "RemoteSiren"], "NoneType"),
])
def test_play_on(tmp_path, monkeypatch, play_on, walk_test, expected, fallback):
    monkeypatch.setattr(remote_siren.mqtt, "Client", lambda *a, **k: Client(Broker()))
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.alarm.sound_file = tmp_path / "config.yaml"  # only has to exist
    assert cfg.alarm.play_on == "local"  # so nothing changes for existing setups
    cfg.alarm.play_on = play_on
    cfg.alarm.remote = RemoteSirenConfig(host="pi", password="pw")
    alarm = build_alarm(cfg, mute=False, walk_test=walk_test)
    assert kinds(alarm) == expected
    if fallback:
        remote = alarm.alarms[-1]
        assert type(remote.fallback).__name__ == fallback and (remote.tone == CHIRP) is walk_test
    assert kinds(build_alarm(cfg, mute=True, walk_test=walk_test)) == ["LogAlarm"]
    alarm.alarms[-1].close()


def test_remote_needs_an_address_and_a_password():
    with pytest.raises(ValidationError, match="alarm.remote.host"):
        AlarmConfig(play_on="remote")
    AlarmConfig(play_on="both", remote={"host": "pi", "password": "x"})


@pytest.mark.parametrize("line", [
    'source: "rtsp://me:hunter2@pi/cam" oops: [',
    'source: "rtsp://me:hunter2@pi/cam"\nsource: 0',
    "alarm: {play_on: remote, remote: {host: pi, pasword: hunter2}}",
    "alarm: {play_on: remote, remote: {host: pi, password: [hunter2]}}",
])
def test_config_errors_do_not_show_passwords(tmp_path, line):
    path = tmp_path / "config.yaml"
    path.write_text(line + "\n")
    with pytest.raises(ValueError) as error:
        load_config(path)
    assert "hunter2" not in str(error.value)
