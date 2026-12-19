"""Main detection loop: `uv run yardwatch [--show] [--source X] [--mute] [--no-check]`."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import supervision as sv

from .alarm import AfplayAlarm, Alarm, AlarmEvent, ChirpAlarm, CompositeAlarm, LogAlarm
from .arming import WALK_TEST, Arming, ArmState
from .config import AppConfig, load_config
from .logging_setup import setup_logging
from .schedule import Schedule
from .source import open_source, parse_source
from .state import State, TriggerStateMachine
from .zone import AreaSet

log = logging.getLogger("yardwatch")

WINDOW = "yardwatch"
# How often the loop looks around while the camera sends nothing.
NO_FRAME_TICK_SECONDS = 0.25


def build_alarm(cfg: AppConfig, mute: bool, walk_test: bool = False) -> CompositeAlarm:
    if mute:
        return CompositeAlarm([LogAlarm()])
    if walk_test:
        local: Alarm = ChirpAlarm()
    else:
        if not cfg.alarm.sound_file.exists():
            raise FileNotFoundError(
                f"Alarm sound not found: {cfg.alarm.sound_file}\n"
                "Put your WAV/MP3 there (see sounds/README.md), or run with --mute to test."
            )
        local = AfplayAlarm(
            cfg.alarm.sound_file,
            cfg.alarm.duration_seconds,
            volume=cfg.alarm.volume,
            force_system_volume=cfg.alarm.force_system_volume,
        )
    sinks: list[Alarm] = [LogAlarm()]
    if cfg.alarm.play_on != "remote":
        sinks.append(local)
    if cfg.alarm.play_on != "local":
        from .remote_siren import CHIRP, SIREN, RemoteSiren

        sinks.append(RemoteSiren(
            cfg.alarm.remote, cfg.alarm.duration_seconds, cfg.alarm.max_duration_seconds,
            fallback=local if cfg.alarm.play_on == "remote" else None,
            tone=CHIRP if walk_test else SIREN,
        ))
    # Future sinks (Telegram, relay siren, ...) get appended here.
    return CompositeAlarm(sinks)


def build_arming(cfg: AppConfig, live: bool, walk_test: bool, video_start: datetime | None = None) -> Arming:
    if walk_test:  # always tests the alarm, even when disarmed
        return Arming(fixed=ArmState(True, WALK_TEST))
    schedule = Schedule(cfg.arming.schedule)
    if not live:
        # A test on a video must not read or change the real system's state, nor give
        # different results by time of day: the schedule needs a stated start time.
        if schedule and video_start is None:
            log.info("video file: the schedule is ignored; use --video-start to test it")
        return Arming(schedule=schedule if video_start else None)
    return Arming(cfg.arming.state_file, schedule)


class _FpsMeter:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._t0 = time.monotonic()
        self.frames = 0
        self.inferences = 0
        self.infer_time = 0.0

    def maybe_log(self, state: State, night: str = "off") -> None:
        now = time.monotonic()
        elapsed = now - self._t0
        if elapsed < self.interval:
            return
        avg_ms = 1000 * self.infer_time / self.inferences if self.inferences else 0.0
        log.info(
            "stats frame_fps=%.1f inference_fps=%.1f avg_inference_ms=%.1f state=%s night_vision=%s",
            self.frames / elapsed, self.inferences / elapsed, avg_ms, state.value, night,
        )
        self._t0, self.frames, self.inferences, self.infer_time = now, 0, 0, 0.0


def build_recorder(cfg: AppConfig, spec, no_record: bool):
    from .recorder import FileClipRecorder, NullRecorder, SegmentRecorder, ffmpeg_available

    if no_record or not cfg.recording.enabled:
        return NullRecorder()
    if not ffmpeg_available():
        log.error("recording disabled: ffmpeg not found (install with `brew install ffmpeg`)")
        return NullRecorder()
    if spec.kind == "file":
        return FileClipRecorder(Path(str(spec.target)))
    buffer_dir = cfg.recording.folder / ".buffer"
    if spec.kind == "device":
        return SegmentRecorder(cfg.recording, buffer_dir, mode="pipe")
    return SegmentRecorder(
        cfg.recording, buffer_dir, mode="pull", url=str(spec.target),
        rtsp_transport=cfg.capture.rtsp_transport,
    )


def run(
    cfg: AppConfig,
    show: bool,
    mute: bool,
    stop: threading.Event,
    no_record: bool = False,
    walk_test: bool = False,
    video_start: datetime | None = None,
) -> int:
    # Imported here so `--help` and config errors don't wait for torch to load.
    from .annotate import FrameAnnotator, draw_arm_state, draw_problems, save_snapshot
    from .detector import PersonDetector
    from .events import EventLog, WallClock
    from .outage import CAMERA, RECORDING, SIREN, Outage
    from .movement import MovementRecorder
    from .nightvision import NightVision
    from .recognise import PeopleRecorder
    from .recorder import ClipManager, prune_recordings
    from .visits import VisitTracker

    areas = AreaSet(cfg.areas)
    if not areas.has_alarm_area:
        raise ValueError(
            "No alarm area configured. Draw one with: uv run yardwatch-zone --area yard --alarm"
        )
    spec = parse_source(cfg.source)
    if video_start is not None and spec.kind != "file":
        raise ValueError("--video-start only works with a video file source")
    # Walk test: chirp instead of siren; clips, thumbnails and snapshots go to
    # tests/ folders; events are marked "test": true so reports skip them.
    clips_folder = cfg.recording.folder / "tests" if walk_test else cfg.recording.folder
    snapshots_folder = cfg.snapshots.folder / "tests" if walk_test else cfg.snapshots.folder
    alarm = build_alarm(cfg, mute, walk_test)
    detector = PersonDetector(cfg.model.path, cfg.model.confidence, cfg.model.imgsz, cfg.model.device)
    annotator = FrameAnnotator()
    night = NightVision(cfg.night_vision)
    recorder = build_recorder(cfg, spec, no_record)
    source = open_source(spec, cfg.capture, on_frame=recorder.feed if recorder.live else None)

    # Files run faster than real time, so timing follows video time there;
    # live sources use the wall clock.
    video_clock = [0.0]
    clock = time.monotonic if source.is_live else (lambda: video_clock[0])
    wall = WallClock(live=source.is_live, start=video_start)
    events = EventLog(cfg.events.folder, extra={"test": True} if walk_test else None, keep=walk_test)
    for sink in getattr(alarm, "alarms", []):
        if hasattr(sink, "on_fallback"):
            sink.on_fallback = lambda why: events.emit("siren_fallback", wall(clock()), reason=why)
    clips = ClipManager(recorder, cfg.recording, wall, events, clips_folder)
    visits = VisitTracker(
        events, wall,
        thumbs_dir=lambda day: clips_folder / f"{day:%Y-%m-%d}" / "thumbs",
        visit_end_seconds=cfg.tracking.visit_end_seconds,
        min_visit_checks=cfg.tracking.min_visit_checks,
        area_debounce_checks=cfg.tracking.area_debounce_checks,
        current_incident=lambda: clips.current_id,
    )
    movement = MovementRecorder(cfg.movement, spec.describe(), wall, test=walk_test,
                                visit_end_seconds=cfg.tracking.visit_end_seconds)
    models_folder = Path(cfg.model.path).parent if "/" in cfg.model.path else Path("models")
    people = PeopleRecorder(cfg.people, wall, models=models_folder, test=walk_test,
                            movement=cfg.movement.folder if cfg.movement.enabled else None)
    machine = TriggerStateMachine(
        frames_to_trigger=cfg.trigger.frames_to_trigger,
        alarm_duration_seconds=cfg.alarm.duration_seconds,
        cooldown_seconds=cfg.trigger.cooldown_seconds,
        miss_tolerance=cfg.trigger.miss_tolerance,
        max_alarm_seconds=cfg.alarm.max_duration_seconds or None,
        clock=clock,
    )
    arming = build_arming(cfg, source.is_live, walk_test, video_start)
    arm = arming.at(wall(clock()))
    visits.armed = arm.armed
    arm_day = wall(clock()).date()
    prune_recordings(cfg.recording.folder, cfg.recording.retention_days, cfg.recording.max_total_gb)
    last_retention = time.monotonic()

    if show:
        import cv2

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    recording_desc = type(recorder).__name__.replace("Recorder", "").lower() or "off"
    if walk_test:
        log.info("WALK TEST: walk into the alarm area. No siren; it stops by itself after the "
                 "alarm and the clip's post-roll (%.0fs). q/Ctrl+C ends it early.",
                 cfg.recording.post_roll_seconds)
    log.info(
        "started source=%s preview=%s mute=%s recording=%s every_n=%d frames_to_trigger=%d cooldown=%.0fs areas=%s",
        spec.describe(), show, mute, recording_desc, cfg.model.inference_every_n_frames,
        cfg.trigger.frames_to_trigger, cfg.trigger.cooldown_seconds,
        ",".join(f"{n}{'*' if a else ''}" for n, a in zip(areas.names, areas.alarm_flags)),
    )
    events.emit(
        "run_start", wall(clock()), source=spec.describe(), recording=recording_desc,
        areas=[{"name": n, "alarm": a} for n, a in zip(areas.names, areas.alarm_flags)],
        **arm.fields(),
    )
    log.log(logging.INFO if arm.armed else logging.WARNING, "alarm is %s", arm.describe())

    def follow_arming(ts: float) -> None:
        """Apply an arm/disarm made since the last frame."""
        nonlocal arm, arm_day
        when = wall(ts)
        new = arming.at(when)
        visits.armed = new.armed
        if new.armed != arm.armed:
            log.warning("alarm is now %s", new.describe())
            events.emit("arm_state", when, **new.fields())
            if not new.armed:
                alarm.stop()
            step = machine.reset()
            if step.previous is State.ALARMING:
                log.info("siren stopped: disarmed (alarm lasted %.0fs)", machine.alarm_elapsed)
                events.emit("alarm_end", when, duration_s=round(machine.alarm_elapsed, 1),
                            reason="disarmed")
        else:
            notes = {}
            if (new.cause, new.by) != (arm.cause, arm.by):
                # E.g. armed by hand, and now the schedule has taken over.
                log.info("alarm is still %s", new.describe())
                notes["cause_only"] = True
            if when.date() != arm_day:
                # Reports read one day's file, so each day starts by saying where it stands.
                notes["carried_over"] = True
            if notes:
                events.emit("arm_state", when, **new.fields(), **notes)
        arm, arm_day = new, when.date()

    outages = {what: Outage(what, events, wall) for what in (CAMERA, RECORDING, SIREN)}
    last_frame_at = clock()
    last_picture: np.ndarray | None = None

    def check_outages(ts: float, frame_arrived: bool) -> None:
        nonlocal last_frame_at
        if not source.is_live:
            return
        if frame_arrived:
            last_frame_at = ts
        outages[CAMERA].update(ts, None if frame_arrived else last_frame_at)
        outages[RECORDING].update(ts, recorder.down_since)
        problem = alarm.problem
        outages[SIREN].update(ts, ts if problem else None, problem)

    def log_alarm_end(step, ts: float) -> None:
        log.info("state ALARMING -> %s (alarm lasted %.0fs)", step.state.value, machine.alarm_elapsed)
        events.emit("alarm_end", wall(ts), duration_s=round(machine.alarm_elapsed, 1))

    def show_picture(picture: np.ndarray, ts: float) -> bool:
        """Draw the state on the preview and handle keys. False: quit."""
        nonlocal last_arm_key
        import cv2

        draw_arm_state(picture, arm)
        draw_problems(picture, [o.text for o in outages.values() if o.text])
        cv2.imshow(WINDOW, picture)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("a"), ord("A")):
            # A held key repeats; only the first press counts.
            if time.monotonic() - last_arm_key > 0.7:
                arming.choose(not arm.armed, wall(ts), "preview")
            last_arm_key = time.monotonic()
        if key in (ord("q"), 27):
            log.info("quit from preview window")
            return False
        return True

    def without_frame(ts: float) -> bool:
        """The camera sends nothing. Time still passes for everything else: visits and
        clips must end, a disarm must count, and the owner must see it. False: quit."""
        follow_arming(ts)
        visits.expire(ts)
        step = machine.tick()
        if step.previous is State.ALARMING and step.changed:
            log_alarm_end(step, ts)
        clips.update(ts, False, [])
        check_outages(ts, frame_arrived=False)
        if not show:
            return True
        picture = np.zeros((720, 1280, 3), np.uint8) if last_picture is None else last_picture // 2
        return show_picture(picture, ts)

    meter = _FpsMeter(cfg.logging.fps_log_interval_seconds)
    detections = sv.Detections.empty()
    in_zone = np.zeros(0, dtype=bool)
    last_inferred = None
    triggers = 0
    last_extend_log = -1e9
    last_disarmed_log = -1e9
    last_arm_key = -1e9
    if source.is_live:
        arming.watch(silence=alarm.stop)
    try:
        for frame in source.frames(stop, idle=NO_FRAME_TICK_SECONDS):
            if frame is None:
                if not without_frame(clock()):
                    break
                meter.maybe_log(machine.state, night.log_mode)
                if walk_test and triggers and machine.state is not State.ALARMING and clips.current_id is None:
                    break
                continue
            ts = frame.timestamp
            video_clock[0] = ts
            meter.frames += 1
            check_outages(ts, frame_arrived=True)
            wh = frame.wh

            due = last_inferred is None or frame.index - last_inferred >= cfg.model.inference_every_n_frames
            # Recording, snapshots and thumbnails keep using frame.image as the camera saw it.
            view = night.view(frame.image, ts, detecting=due, showing=show)
            if due:
                last_inferred = frame.index
                t0 = time.perf_counter()
                detections = detector.detect(view.detect)
                meter.infer_time += time.perf_counter() - t0
                meter.inferences += 1
                follow_arming(ts)  # after the slow part, so a disarm isn't a check late
                area_labels, in_zone = areas.locate(detections, wh)
                visits.update(ts, detections, area_labels, in_zone, frame.image)
                movement.update(ts, detections, visits, frame.image)
                people.update(ts, detections, visits, frame.image)
                step = machine.update(arm.armed and bool(in_zone.any()))
                if in_zone.any() and not arm.armed and ts - last_disarmed_log >= 10:
                    last_disarmed_log = ts
                    log.info("person in alarm area while disarmed: no siren (people=%d)", int(in_zone.sum()))
            else:
                follow_arming(ts)
                visits.expire(ts)
                step = machine.tick()
            # Post-roll counts from the last actual sighting, not from when the
            # visit is closed (visit_end_seconds later).
            seen = visits.seen_at(ts) if due else []
            clips.update(ts, bool(seen), [v.id for v in seen])

            if step.extended:
                alarm.extend(machine.alarm_remaining)
                visits.mark_alarmed(visits.visit_ids(detections, in_zone))
                if ts - last_extend_log >= 10:  # throttle: checks run ~10x/s
                    last_extend_log = ts
                    log.info(
                        "alarm extended: person still in zone (people=%d, alarm running %.0fs)",
                        int(in_zone.sum()), machine.alarm_elapsed,
                    )

            if step.changed:
                if step.previous is State.ALARMING:
                    log_alarm_end(step, ts)
                else:
                    log.info("state %s -> %s (hits=%d)", step.previous.value, step.state.value, machine.hits)

            annotated = None
            if step.triggered:
                triggers += 1
                last_extend_log = ts  # first "still there" line 10s in
                alarm_visits = visits.visit_ids(detections, in_zone)
                visits.mark_alarmed(alarm_visits)
                annotated = annotator.draw(
                    frame.image, detections, in_zone, areas.polygons(wh), step.state,
                    f"people in alarm area: {int(in_zone.sum())}",
                )
                snapshot = None
                try:
                    snapshot = save_snapshot(annotated, snapshots_folder, cfg.snapshots.jpeg_quality)
                except Exception:
                    log.exception("failed to save snapshot")
                log.warning(
                    "trigger people_in_zone=%d visits=%s snapshot=%s video_t=%s",
                    int(in_zone.sum()), ",".join(alarm_visits) or "-", snapshot,
                    f"{ts:.2f}s" if not source.is_live else "-",
                )
                events.emit(
                    "alarm_start", wall(ts), visits=alarm_visits, people=int(in_zone.sum()),
                    snapshot=str(snapshot) if snapshot else None, incident=clips.current_id,
                )
                alarm.trigger(AlarmEvent(datetime.now(), int(in_zone.sum()), snapshot))

            if show:
                if annotated is None or view.show is not frame.image:
                    annotated = annotator.draw(
                        view.show, detections, in_zone, areas.polygons(wh), machine.state,
                        f"in alarm area: {int(in_zone.sum())}  hits: {machine.hits}  "
                        f"visits: {len(visits.active())}" + ("  REC" if clips.current_id else "")
                        + (f"  {night.status}" if night.status else ""),
                        armed=arm.armed,
                    )
                movement.draw(annotated)
                last_picture = annotated
                if not show_picture(annotated.copy(), ts):
                    break

            # Walk test ends once the alarm has fired, finished, and the clip's
            # incident has closed (post-roll after the last sighting).
            if (walk_test and triggers and machine.state is not State.ALARMING
                    and clips.current_id is None):
                log.info("walk test complete")
                break

            meter.maybe_log(machine.state, night.log_mode)
            if time.monotonic() - last_retention > 3600:
                last_retention = time.monotonic()
                prune_recordings(cfg.recording.folder, cfg.recording.retention_days, cfg.recording.max_total_gb)
    finally:
        end_ts = clock()
        log.info("shutting down (triggers this run: %d)", triggers)
        arming.close()
        alarm.close()
        source.close()
        visits.close_all()
        clips.close(end_ts)
        movement.close()
        events.emit("run_stop", wall(end_ts), triggers=triggers, visits=visits.visit_count,
                    clips=clips.clips_saved)
        people.close()
        if show:
            import cv2

            cv2.destroyAllWindows()
            cv2.waitKey(1)
    if walk_test:
        return print_walk_test(events.records or [], cfg)
    return 0


def print_walk_test(records: list[dict], cfg: AppConfig) -> int:
    """Timeline of a walk test, and whether it passed (the alarm fired)."""
    alarm_names = {a.name for a in cfg.areas if a.alarm}
    base = Path.cwd()

    def rel(p) -> str:
        try:
            return str(Path(p).resolve().relative_to(base))
        except (ValueError, TypeError):
            return str(p)

    lines = []
    who: dict[str, str] = {}
    for e in records:
        t, kind = e["ts"][11:19], e["type"]
        p = who.get(e.get("visit"), "person")
        if kind == "visit_start":
            who[e.get("visit")] = f"#{e.get('track')}"
            where = f" in {e['area']}" if e.get("area") else " (outside all areas)"
            lines.append(f"{t}  person #{e.get('track')} seen{where}  [{e.get('visit')}]")
        elif kind == "area_enter":
            tag = " (alarm area)" if e.get("area") in alarm_names else ""
            lines.append(f"{t}  {p} entered {e.get('area')}{tag}")
        elif kind == "area_exit":
            lines.append(f"{t}  {p} left {e.get('area')}")
        elif kind == "alarm_start":
            lines.append(f"{t}  ALARM (people in alarm area: {e.get('people')}; snapshot {rel(e.get('snapshot'))})")
        elif kind == "alarm_end":
            lines.append(f"{t}  alarm ended after {e.get('duration_s')}s")
        elif kind == "clip_saved":
            lines.append(f"{t}  clip saved: {rel(e.get('clip'))} ({e.get('duration_s')}s)")
        elif kind == "visit_end":
            lines.append(f"{t}  {p} gone: path {' > '.join(e.get('path') or []) or '-'}, "
                         f"{e.get('duration_s')}s")
    print("\nWalk test timeline")
    print("\n".join("  " + line for line in lines) or "  (nobody was seen)")
    fired = any(e["type"] == "alarm_start" for e in records)
    clip = any(e["type"] == "clip_saved" for e in records)
    if fired:
        print("\nPASS: you were detected in the alarm area and the alarm fired."
              + ("" if clip or not cfg.recording.enabled else " (no clip was saved: check the log)"))
        return 0
    seen = any(e["type"] == "visit_start" for e in records)
    print("\nNO ALARM: " + (
        "you were seen, but never stood in an alarm area long enough. Check the area "
        "outline in the preview: it's your feet that must be inside it." if seen else
        "nobody was detected. Check the camera view and lighting."))
    return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="yardwatch", description="Front-yard person intrusion alarm")
    p.add_argument("--config", type=Path, default=Path("config.yaml"), help="path to config.yaml")
    p.add_argument("--show", action="store_true", help="open a preview window (default: headless)")
    p.add_argument("--source", help="override source: device index, rtsp:// URL, or video file")
    p.add_argument("--mute", action="store_true", help="don't play sound; log + snapshot only")
    p.add_argument("--no-record", action="store_true", help="don't record video clips this run")
    check = p.add_mutually_exclusive_group()
    check.add_argument("--check", action="store_true",
                       help="show the area check before watching, even without --show")
    p.add_argument("--walk-test", action="store_true",
                   help="end-to-end test: walk into the yard; chirp instead of siren, "
                        "results kept apart from real events, stops after one alarm")
    p.add_argument("--video-start", type=datetime.fromisoformat, metavar='"YYYY-MM-DD HH:MM"',
                   help="video files only: pretend the video starts then, to test the schedule")
    check.add_argument("--no-check", action="store_true",
                       help="skip the area check that --show starts with")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    def _load() -> AppConfig:
        cfg = load_config(args.config)
        if args.source is not None:
            cfg.source = args.source
            cfg = cfg.resolve_paths(Path.cwd())
        return cfg

    try:
        cfg = _load()
    except Exception as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    show = args.show or cfg.show_preview
    if (show or args.check) and not args.no_check:
        from .startup import check_areas
        try:
            reference = args.config.resolve().parent / "zone_reference.jpg"
            if not check_areas(args.config, cfg.source, reference):
                print("Quit at the area check; not watching.")
                return 0
            cfg = _load()  # pick up any redrawn areas
        except Exception as e:
            print(f"Area check failed: {e}", file=sys.stderr)
            return 1

    log_path = setup_logging(
        cfg.logging.folder, cfg.logging.level, cfg.logging.max_bytes, cfg.logging.backup_count
    )
    log.info("logging to %s", log_path)

    stop = threading.Event()

    def _handle_signal(signum, _frame):
        log.info("received %s, stopping", signal.Signals(signum).name)
        stop.set()
        # A second Ctrl+C forces exit.
        signal.signal(signal.SIGINT, signal.default_int_handler)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        return run(cfg, show=show, mute=args.mute, stop=stop,
                   no_record=args.no_record, walk_test=args.walk_test,
                   video_start=args.video_start)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
