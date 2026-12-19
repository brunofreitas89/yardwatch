"""Sounds a siren on another computer, e.g. the Raspberry Pi the camera is on.

It speaks MQTT, the way Home Assistant, Frigate and Zigbee2MQTT talk to sirens.
The commands and states are the JSON that Home Assistant's MQTT siren uses,
{"state": "ON", "tone": "siren", "duration": 5, "volume_level": 1.0}, plus `id`
(which alarm this belongs to) and `max_duration`. The other end is pi/siren.py.

How it stays safe:

* It can't get stuck on. Every ON lasts LEASE_SECONDS and is renewed every second
  while the alarm lasts. If this Mac crashes or the network drops, the renewals
  stop and so does the siren. (Zigbee and Shelly sirens have the same: an ON with
  a duration.) The Pi enforces alarm.max_duration_seconds as well.
* It can't fail silently. The Pi confirms that it's really playing, every second.
  Without that confirmation the local siren sounds instead, also when the Pi drops
  out halfway. Between alarms the Pi reports every few seconds, and `problem` says
  what's wrong.
* It never blocks the caller. trigger(), extend() and stop() only note what is
  wanted; a thread does the talking.
* stop() is final. If the Pi still says ON afterwards (a delayed message, a dropped
  connection), the thread repeats OFF until it doesn't.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from collections.abc import Callable

import paho.mqtt.client as mqtt

from .alarm import Alarm, AlarmEvent
from .config import RemoteSirenConfig

log = logging.getLogger(__name__)

TOPIC = "yardwatch/siren"
LEASE_SECONDS = 5.0
RENEW_SECONDS = 1.0
CONFIRM_SECONDS = 1.5  # an alarm must be confirmed within this, or the Mac sounds
LOST_SECONDS = 3.0  # no confirmation for this long halfway: the same
QUIET_SECONDS = 12.0  # the Pi reports every 5 s, also when idle
CHIRP_SECONDS = 1.0

SIREN, CHIRP = "siren", "chirp"


class RemoteSiren(Alarm):
    def __init__(
        self,
        cfg: RemoteSirenConfig,
        duration_seconds: float,
        max_duration_seconds: float = 0.0,
        fallback: Alarm | None = None,
        tone: str = SIREN,
        volume: float | None = None,
    ) -> None:
        """`fallback` sounds when the other end doesn't. None if a local siren is
        sounding anyway (alarm.play_on: both); it's still logged.
        tone=CHIRP plays one chirp per alarm instead (walk tests)."""
        self.cfg = cfg
        self.duration = duration_seconds
        self.max_duration = max_duration_seconds
        self.fallback = fallback
        self.tone = tone
        self.volume = cfg.volume if volume is None else volume
        self.on_fallback: Callable[[str], None] | None = None  # told why, e.g. for the event log

        self._session = secrets.token_hex(4)
        self._cond = threading.Condition()  # guards everything below; held only for moments
        self._event: AlarmEvent | None = None
        self._count = 0
        self._id = ""
        self._deadline = 0.0  # sound until then; 0 = silent
        self._started = 0.0
        self._sent_at: float | None = None
        self._confirmed_at: float | None = None
        self._fallback_used = False
        self._connected = False
        self._connect_error = ""
        self._online = False
        self._heard_at = 0.0
        self._reported: dict = {}
        self._closing = False
        # The fallback's own start and stop can take a moment, so they have their own lock.
        self._fallback_lock = threading.Lock()

        self._client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id=f"yardwatch-{self._session}", clean_session=True)
        self._client.username_pw_set(cfg.username, cfg.password.get_secret_value())
        self._client.reconnect_delay_set(1, 5)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.connect_async(cfg.host, cfg.port, keepalive=10)
        self._client.loop_start()
        self._thread = threading.Thread(target=self._run, name="remote-siren", daemon=True)
        self._thread.start()

    # -- Alarm -----------------------------------------------------------------

    def trigger(self, event: AlarmEvent) -> None:
        self._event = event
        self._sound(self.duration)

    def extend(self, seconds: float) -> None:
        if seconds > 0 and self.tone != CHIRP:
            self._sound(seconds, extend=True)

    def _sound(self, seconds: float, extend: bool = False) -> None:
        with self._cond:
            now = time.monotonic()
            if now < self._deadline:
                if extend:
                    self._deadline = max(self._deadline, now + seconds)
                return
            self._count += 1
            self._id = f"{self._session}-{self._count}"
            self._deadline = now + (CONFIRM_SECONDS + 1 if self.tone == CHIRP else seconds)
            self._started = now
            self._sent_at = self._confirmed_at = None
            self._fallback_used = False
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            if self._deadline:
                self._deadline = 0.0
                self._cond.notify_all()
        if self.fallback is not None:
            with self._fallback_lock:
                self.fallback.stop()

    def close(self) -> None:
        self.stop()
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._thread.join(timeout=2)  # it says OFF first
        self._client.disconnect()
        # loop_stop() waits for paho's thread, which may be in the middle of connecting.
        stopper = threading.Thread(target=self._client.loop_stop, daemon=True)
        stopper.start()
        stopper.join(timeout=2)
        if self.fallback is not None:
            self.fallback.close()

    @property
    def problem(self) -> str:
        """Why an alarm would not sound over there right now; "" if it would."""
        with self._cond:
            return self._problem(time.monotonic())

    def _problem(self, now: float) -> str:
        if not self._connected:
            return self._connect_error or f"{self.cfg.host} doesn't answer"
        if not self._online:
            return f"the siren service on {self.cfg.host} isn't running"
        if now - self._heard_at > QUIET_SECONDS:
            return f"{self.cfg.host} stopped answering"
        return str(self._reported.get("problem") or "")[:200]

    def wait_ready(self, seconds: float) -> str:
        """For yardwatch-check: wait for a connection; returns `problem`."""
        deadline = time.monotonic() + seconds
        while (problem := self.problem) and time.monotonic() < deadline:
            time.sleep(0.05)
        return problem

    @property
    def confirmed(self) -> bool:
        """Whether the other end has said it's playing the latest alarm."""
        with self._cond:
            return self._confirmed_at is not None

    # -- the thread that does the talking ----------------------------------------

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._closing and not self._deadline and self._sent_at is None and not self._must_silence():
                    return
                self._cond.wait(0.1 if self._deadline or self._must_silence() else 1.0)
                closing = self._closing
            try:
                self._step(time.monotonic())
            except Exception:
                log.exception("remote siren: unexpected error; trying again")
                time.sleep(0.1)
            if closing:
                return

    def _must_silence(self) -> bool:
        """It's sounding, as far as we know, because of us, and it shouldn't be."""
        mine = str(self._reported.get("id") or "").startswith(self._session)
        return not self._deadline and self._reported.get("state") == "ON" and mine

    def _step(self, now: float) -> None:
        send = None
        fail = ""
        with self._cond:
            if self._deadline and now >= self._deadline:
                self._deadline = 0.0
            if self._deadline:
                due = self._sent_at is None or (
                    self.tone != CHIRP and now - self._sent_at >= RENEW_SECONDS)
                if due and self._connected:
                    self._sent_at = now
                    send = self._command()
                fail = "" if self._fallback_used else self._failure(now)
                self._fallback_used = self._fallback_used or bool(fail)
            elif self._sent_at is not None or self._must_silence():
                # Once straight away, then again for as long as it says it's still on.
                if self._connected and self.tone != CHIRP:
                    send = {"state": "OFF", "id": self._reported["id"] if self._must_silence() else self._id}
                self._sent_at = None
            fallback_on = self._fallback_used and self._deadline
            remaining = self._deadline - now
        if send is not None:
            # QoS 0, and only while connected: a command must never be kept and
            # delivered later.
            self._client.publish(f"{TOPIC}/set", json.dumps(send), qos=0)
        if fail:
            self._report_failure(fail)
        if self.fallback is not None and fallback_on and (fail or self.tone != CHIRP):
            with self._fallback_lock:
                with self._cond:
                    if not self._deadline:  # stopped just now
                        return
                if self.tone == CHIRP:
                    self.fallback.trigger(self._event)
                else:  # starts it if it isn't sounding
                    self.fallback.extend(remaining)

    def _command(self) -> dict:
        chirp = self.tone == CHIRP
        return {"state": "ON", "tone": self.tone, "duration": CHIRP_SECONDS if chirp else LEASE_SECONDS,
                "volume_level": self.volume, "id": self._id, "max_duration": self.max_duration}

    def _failure(self, now: float) -> str:
        """Why the local siren has to take over; "" if it doesn't."""
        if self._confirmed_at is None:
            if problem := self._problem(now):
                return problem
            if now - self._started > CONFIRM_SECONDS:
                return f"{self.cfg.host} didn't confirm that it's sounding"
        elif self.tone != CHIRP:
            if problem := self._problem(now):
                return problem
            if now - self._confirmed_at > LOST_SECONDS:
                return f"{self.cfg.host} stopped confirming that it's sounding"
        return ""

    def _report_failure(self, why: str) -> None:
        log.error("remote siren failed: %s. %s", why,
                  "Sounding on this Mac instead" if self.fallback is not None else "Only this Mac is sounding")
        if self.on_fallback is not None:
            try:
                self.on_fallback(why)
            except Exception:
                log.exception("could not note that the remote siren failed")

    # -- MQTT callbacks (paho's thread) --------------------------------------------

    def _on_connect(self, client, _userdata, _flags, reason, _properties) -> None:
        with self._cond:
            if reason.is_failure:
                self._connect_error = (
                    f"{self.cfg.host} refuses the user name or password in alarm.remote"
                    if reason.value in (134, 135) else f"{self.cfg.host} refuses the connection ({reason})")
                return
            self._connected, self._connect_error = True, ""
            self._heard_at = time.monotonic()
        log.info("remote siren: connected to %s", self.cfg.host)
        client.subscribe([(f"{TOPIC}/state", 0), (f"{TOPIC}/availability", 0)])

    def _on_disconnect(self, _client, _userdata, _flags, _reason, _properties) -> None:
        with self._cond:
            was = self._connected
            self._connected = self._online = False
            self._cond.notify_all()
        if was and not self._closing:
            log.warning("remote siren: lost the connection to %s", self.cfg.host)

    def _on_message(self, _client, _userdata, msg) -> None:
        now = time.monotonic()
        with self._cond:
            if msg.topic == f"{TOPIC}/availability":
                self._online = msg.payload == b"online"
            elif msg.topic == f"{TOPIC}/state" and not msg.retain:
                try:
                    state = json.loads(msg.payload)
                except ValueError:
                    return
                if not isinstance(state, dict):
                    return
                self._heard_at = now
                self._online = True
                self._reported = state
                if state.get("state") == "ON" and state.get("id") == self._id and self._deadline:
                    self._confirmed_at = now
            self._cond.notify_all()
