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

from .alarm import AfplayAlarm, Alarm, AlarmEvent, CompositeAlarm, LogAlarm
from .config import AppConfig, load_config
from .logging_setup import setup_logging
from .source import open_source, parse_source
from .state import State, TriggerStateMachine
from .zone import AreaSet

log = logging.getLogger("yardwatch")

WINDOW = "yardwatch"


def build_alarm(cfg: AppConfig, mute: bool) -> Alarm:
    sinks: list[Alarm] = [LogAlarm()]
    if not mute:
        if not cfg.alarm.sound_file.exists():
            raise FileNotFoundError(
                f"Alarm sound not found: {cfg.alarm.sound_file}\n"
                "Put your WAV/MP3 there (see sounds/README.md), or run with --mute to test."
            )
        sinks.append(
            AfplayAlarm(
                cfg.alarm.sound_file,
                cfg.alarm.duration_seconds,
                volume=cfg.alarm.volume,
                force_system_volume=cfg.alarm.force_system_volume,
            )
        )
    # Future sinks (Telegram, relay siren, ...) get appended here.
    return CompositeAlarm(sinks)


class _FpsMeter:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._t0 = time.monotonic()
        self.frames = 0
        self.inferences = 0
        self.infer_time = 0.0

    def maybe_log(self, state: State) -> None:
        now = time.monotonic()
        elapsed = now - self._t0
        if elapsed < self.interval:
            return
        avg_ms = 1000 * self.infer_time / self.inferences if self.inferences else 0.0
        log.info(
            "stats frame_fps=%.1f inference_fps=%.1f avg_inference_ms=%.1f state=%s",
            self.frames / elapsed, self.inferences / elapsed, avg_ms, state.value,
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


def run(cfg: AppConfig, show: bool, mute: bool, stop: threading.Event, no_record: bool = False) -> int:
    # Imported here so `--help` and config errors don't wait for torch to load.
    from .annotate import FrameAnnotator, save_snapshot
    from .detector import PersonDetector
    from .events import EventLog, WallClock
    from .recorder import ClipManager, prune_recordings
    from .visits import VisitTracker

    areas = AreaSet(cfg.areas)
    if not areas.has_alarm_area:
        raise ValueError(
            "No alarm area configured. Draw one with: uv run yardwatch-zone --area yard --alarm"
        )
    spec = parse_source(cfg.source)
    alarm = build_alarm(cfg, mute)
    detector = PersonDetector(cfg.model.path, cfg.model.confidence, cfg.model.imgsz, cfg.model.device)
    annotator = FrameAnnotator()
    recorder = build_recorder(cfg, spec, no_record)
    source = open_source(spec, cfg.capture, on_frame=recorder.feed if recorder.live else None)

    # Files run faster than real time, so timing follows video time there;
    # live sources use the wall clock.
    video_clock = [0.0]
    clock = time.monotonic if source.is_live else (lambda: video_clock[0])
    wall = WallClock(live=source.is_live)
    events = EventLog(cfg.events.folder)
    clips = ClipManager(recorder, cfg.recording, wall, events, cfg.recording.folder)
    visits = VisitTracker(
        events, wall,
        thumbs_dir=lambda day: cfg.recording.folder / f"{day:%Y-%m-%d}" / "thumbs",
        visit_end_seconds=cfg.tracking.visit_end_seconds,
        min_visit_checks=cfg.tracking.min_visit_checks,
        area_debounce_checks=cfg.tracking.area_debounce_checks,
        current_incident=lambda: clips.current_id,
    )
    machine = TriggerStateMachine(
        frames_to_trigger=cfg.trigger.frames_to_trigger,
        alarm_duration_seconds=cfg.alarm.duration_seconds,
        cooldown_seconds=cfg.trigger.cooldown_seconds,
        miss_tolerance=cfg.trigger.miss_tolerance,
        max_alarm_seconds=cfg.alarm.max_duration_seconds or None,
        clock=clock,
    )
    prune_recordings(cfg.recording.folder, cfg.recording.retention_days, cfg.recording.max_total_gb)
    last_retention = time.monotonic()

    if show:
        import cv2

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    recording_desc = type(recorder).__name__.replace("Recorder", "").lower() or "off"
    log.info(
        "started source=%s preview=%s mute=%s recording=%s every_n=%d frames_to_trigger=%d cooldown=%.0fs areas=%s",
        spec.describe(), show, mute, recording_desc, cfg.model.inference_every_n_frames,
        cfg.trigger.frames_to_trigger, cfg.trigger.cooldown_seconds,
        ",".join(f"{n}{'*' if a else ''}" for n, a in zip(areas.names, areas.alarm_flags)),
    )
    events.emit(
        "run_start", wall(clock()), source=spec.describe(), recording=recording_desc,
        areas=[{"name": n, "alarm": a} for n, a in zip(areas.names, areas.alarm_flags)],
    )

    meter = _FpsMeter(cfg.logging.fps_log_interval_seconds)
    detections = sv.Detections.empty()
    in_zone = np.zeros(0, dtype=bool)
    last_inferred = None
    triggers = 0
    last_extend_log = -1e9
    try:
        for frame in source.frames(stop):
            ts = frame.timestamp
            video_clock[0] = ts
            meter.frames += 1
            wh = frame.wh

            due = last_inferred is None or frame.index - last_inferred >= cfg.model.inference_every_n_frames
            if due:
                last_inferred = frame.index
                t0 = time.perf_counter()
                detections = detector.detect(frame.image)
                meter.infer_time += time.perf_counter() - t0
                meter.inferences += 1
                area_labels, in_zone = areas.locate(detections, wh)
                visits.update(ts, detections, area_labels, in_zone, frame.image)
                step = machine.update(bool(in_zone.any()))
            else:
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
                    log.info(
                        "state ALARMING -> %s (alarm lasted %.0fs)", step.state.value, machine.alarm_elapsed
                    )
                    events.emit("alarm_end", wall(ts), duration_s=round(machine.alarm_elapsed, 1))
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
                    snapshot = save_snapshot(annotated, cfg.snapshots.folder, cfg.snapshots.jpeg_quality)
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
                import cv2

                if annotated is None:
                    annotated = annotator.draw(
                        frame.image, detections, in_zone, areas.polygons(wh), machine.state,
                        f"in alarm area: {int(in_zone.sum())}  hits: {machine.hits}  "
                        f"visits: {len(visits.active())}" + ("  REC" if clips.current_id else ""),
                    )
                cv2.imshow(WINDOW, annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    log.info("quit from preview window")
                    break

            meter.maybe_log(machine.state)
            if time.monotonic() - last_retention > 3600:
                last_retention = time.monotonic()
                prune_recordings(cfg.recording.folder, cfg.recording.retention_days, cfg.recording.max_total_gb)
    finally:
        end_ts = clock()
        log.info("shutting down (triggers this run: %d)", triggers)
        alarm.close()
        source.close()
        visits.close_all()
        clips.close(end_ts)
        events.emit("run_stop", wall(end_ts), triggers=triggers, visits=visits.visit_count,
                    clips=clips.clips_saved)
        if show:
            import cv2

            cv2.destroyAllWindows()
            cv2.waitKey(1)
    return 0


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
                   no_record=args.no_record)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
