"""Daily activity report from the event log, as Markdown.

    uv run yardwatch-report                      # today
    uv run yardwatch-report --date yesterday
    uv run yardwatch-report --date 2026-12-14 --days 7 --out week.md

Built to be pasted into (or piped to) an LLM for review: a short summary, then
one table row per alarm and per visit, with file paths to the clips, snapshots
and thumbnails.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from . import people_report
from .config import load_config
from .events import read_events
from .floor import Distance, total
from .tracks import TrackStore

LEGEND = """\
### How to read this
- **Visit**: one person, from when the camera first saw them until they were out of sight for a
  few seconds. Visit IDs are `v<date>-<time>-<track>`; the same real person coming back later gets
  a new visit ID. See "People", if present, for who may be the same person.
- **Path**: the named areas the person's feet were in, in order (areas are drawn by the owner;
  ones marked ALARM sound the siren). "-" means they stayed outside all named areas.
- **Alarm**: yes if the person was in an alarm area while the siren was sounding.
  "no (disarmed)" means they were in an alarm area while the owner had the siren switched off:
  that is expected, not a missed alarm.
- **Armed / Disarmed**: when the siren was on or off, and why ("default" = nobody changed it,
  "schedule" = the owner's timetable, "manual" = switched by hand). Everything else keeps working while disarmed.
- **Walked**: metres walked on the floor, shown once the floor is calibrated. "at least" means part
  of the walk was out of measuring range; "unknown" means it couldn't be measured;
  "(unconfirmed)" means it isn't certain (yet) that the camera was where it was calibrated.
- **Clip**: video (with audio when available) covering the visit, including a few seconds before
  and after. One clip can contain several visits.
- **Camera offline / Not recording / Remote siren down**: part of the system didn't work then. While the
  camera was offline nobody could be detected, so no visits in that time means nothing.
- **Monitoring**: periods when the system was running. Nothing is recorded outside them.
"""


def _parse_day(value: str) -> date:
    v = value.lower()
    if v == "today":
        return date.today()
    if v == "yesterday":
        return date.today() - timedelta(days=1)
    return datetime.strptime(value, "%Y-%m-%d").date()


def _t(ts: str | None) -> str:
    return datetime.fromisoformat(ts).strftime("%H:%M:%S") if ts else "?"


def _dur(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _alarm_cell(visit: dict) -> str:
    if visit.get("alarm"):
        return "yes"
    return "no (disarmed)" if visit.get("alarm_area_while_disarmed") else "no"


def _rel(path: str | None, base: Path) -> str:
    if not path:
        return "-"
    p = Path(path)
    try:
        return str(p.relative_to(base))
    except ValueError:
        return str(p)


def arming_periods(events: list[dict]) -> list[tuple[bool, str, str]]:
    """(armed, "start–end", why) for each stretch of a day, in order. If only the
    cause changes, the stretch goes on: "manual, preview; schedule from 23:00:00"."""
    periods = []
    current = None  # (armed, start, why)
    last_why = ""

    def close(end: str | None) -> None:
        if current:
            periods.append((current[0], f"{_t(current[1])}–{_t(end) if end else 'end of log'}", current[2]))

    for e in events:
        if e["type"] in ("run_start", "arm_state"):
            # Logs from before arming existed have no "armed": it was always armed.
            armed = e.get("armed", True)
            why = ", ".join(x for x in (e.get("cause"), e.get("by")) if x) or "default"
            if e["type"] == "arm_state" and current and current[0] is armed:
                if why != last_why:
                    current = (armed, current[1], f"{current[2]}; {why} from {_t(e['ts'])}")
            else:
                # A new run without a stop before it: the last one crashed or was killed.
                close(e["ts"] if e["type"] == "arm_state" else None)
                current = (armed, e["ts"], why)
            last_why = why
        elif e["type"] == "run_stop":
            close(e["ts"])
            current = None
    close(None)
    return periods


OUTAGE_LABELS = {"camera": "**Camera offline** (nothing detected)", "recording": "**Not recording**",
                 "siren": "Remote siren down"}


def outages(events: list[dict]) -> list[tuple[str, str]]:
    """(what, "start–end (length)") for each time part of the system didn't work."""
    found = []
    open_: dict[str, dict] = {}

    def add(what: str, start: str, end: str | None, unfinished: str = "end of log") -> None:
        length = ""
        if end:
            seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            length = f" ({_dur(seconds)})"
        found.append((what, f"{_t(start)}–{_t(end) if end else unfinished}{length}"))

    for e in events:
        if e["type"] == "outage_start":
            # Carried over from the day before: count from where this log has it.
            start = e["ts"] if e.get("carried_over") else e["start"]
            open_.setdefault(e["what"], {"start": start})
        elif e["type"] == "outage_end":
            start = open_.pop(e["what"], {"start": e["start"]})["start"]
            add(e["what"], start, e["ts"])
        elif e["type"] == "run_stop":
            for what, o in open_.items():
                add(what, o["start"], e["ts"])
            open_.clear()
        elif e["type"] == "run_start":  # no stop before it: the last run crashed
            for what, o in open_.items():
                add(what, o["start"], None, "crash")
            open_.clear()
    for what, o in open_.items():
        add(what, o["start"], None)
    return found


def walked_distances(folder: Path, visit_ids: list[str]) -> dict[str, Distance]:
    """Distance per visit from the movement database. The report never fails over it."""
    try:
        with TrackStore(folder) as store:
            return {v: store.distance(v) for v in visit_ids}
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"Distances left out: {e}", file=sys.stderr)
        return {}


def render_day(events: list[dict], day: date, base: Path, walked: dict[str, Distance] | None = None,
               people: tuple[dict, dict] | None = None) -> str:
    """`walked`: distance per visit ID. `people`: from people_report.load(). Columns
    are left out if nothing is known."""
    clips_by_incident: dict[str, list[dict]] = {}
    for e in events:
        if e["type"] == "clip_saved":
            clips_by_incident.setdefault(e["incident"], []).append(e)
    visits = [e for e in events if e["type"] == "visit_end"]
    alarm_starts = [e for e in events if e["type"] == "alarm_start"]
    alarm_ends = [e for e in events if e["type"] == "alarm_end"]
    runs_start = [e for e in events if e["type"] == "run_start"]
    runs_stop = [e for e in events if e["type"] == "run_stop"]

    lines = [f"## {day:%A %Y-%m-%d}", ""]
    if not events:
        lines += ["No events (the system was not running, or nothing happened).", ""]
        return "\n".join(lines)

    # Summary
    clips = [c for cs in clips_by_incident.values() for c in cs]
    hours = Counter(datetime.fromisoformat(v["start"]).hour for v in visits)
    busiest = max(hours.items(), key=lambda kv: kv[1]) if hours else None
    alarmed = sum(1 for v in visits if v.get("alarm"))
    lines += [
        "### Summary",
        f"- Visits: **{len(visits)}** ({alarmed} involved in an alarm)",
        f"- Alarms: **{len(alarm_starts)}**"
        + (f", total siren time {_dur(sum(e.get('duration_s', 0) for e in alarm_ends))}" if alarm_ends else ""),
        f"- Clips saved: **{len(clips)}** ({_dur(sum(c.get('duration_s', 0) for c in clips))} of video)",
    ]
    distances = {v["visit"]: (walked or {}).get(v["visit"], Distance(None)) for v in visits}
    show_walked = any(d.metres is not None for d in distances.values())
    if show_walked:
        lines.append(f"- Walked: {total(list(distances.values())).describe()} in total")
    if busiest:
        lines.append(f"- Busiest hour: {busiest[0]:02d}:00–{busiest[0] + 1:02d}:00 ({busiest[1]} visits)")
    periods = []
    for i, r in enumerate(runs_start):
        stop = next((s for s in runs_stop if s["ts"] >= r["ts"]), None)
        nxt = runs_start[i + 1]["ts"] if i + 1 < len(runs_start) else None
        if stop and nxt and stop["ts"] > nxt:
            stop = None  # that stop belongs to a later run; this run ended without one (crash/kill)
        periods.append(f"{_t(r['ts'])}–{_t(stop['ts']) if stop else 'end of log'}")
    if periods:
        lines.append(f"- Monitoring: {', '.join(periods)}")
    down = outages(events)
    for what, label in OUTAGE_LABELS.items():
        spans = [span for w, span in down if w == what]
        if spans:
            lines.append(f"- {label}: {', '.join(spans)}")
    fallbacks = [e for e in events if e["type"] == "siren_fallback"]
    if fallbacks:
        lines.append("- The remote siren failed during an alarm, so the Mac had to sound: "
                     + ", ".join(f"{_t(e['ts'])} ({e.get('reason')})" for e in fallbacks))
    arming = arming_periods(events)
    for armed, label in ((True, "Armed"), (False, "Disarmed (no siren)")):
        spans = [f"{span} ({why})" for a, span, why in arming if a is armed]
        if spans:
            lines.append(f"- {label}: {', '.join(spans)}")
    disarmed = [v for v in visits if v.get("alarm_area_while_disarmed")]
    unalarmed = [v["visit"] for v in disarmed if not v.get("alarm")]
    both = [v["visit"] for v in disarmed if v.get("alarm")]
    if unalarmed:
        lines.append(f"- In an alarm area while disarmed: **{len(unalarmed)}** visits, so no siren was "
                     f"due at that time ({', '.join(unalarmed)})")
    if both:
        lines.append(f"- In an alarm area both while armed and while disarmed: **{len(both)}** visits; the siren "
                     f"sounded for them, but only while armed ({', '.join(both)})")
    lines.append("")

    # Alarms
    if alarm_starts:
        lines += ["### Alarms", "", "| Time | Siren | Visits | Snapshot |", "|---|---|---|---|"]
        for a in alarm_starts:
            end = next((e for e in alarm_ends if e["ts"] >= a["ts"]), None)
            lines.append(
                f"| {_t(a['ts'])} | {_dur(end.get('duration_s')) if end else '?'} | "
                f"{', '.join(a.get('visits') or []) or '-'} | {_rel(a.get('snapshot'), base)} |"
            )
        lines.append("")

    links, maybe = people or ({}, {})
    lines += people_report.render_people(people_report.summarise(visits, links, maybe), distances)

    # Visits
    if visits:
        lines += [
            "### Visits", "",
            "| Start | Visit | Duration | Path | Time in areas | Alarm | Clip | Thumbnail |"
            + (" Walked |" if show_walked else "") + (" Person | How sure |" if links else ""),
            "|---|---|---|---|---|---|---|---|" + ("---|" if show_walked else "") + ("---|---|" if links else ""),
        ]
        for v in sorted(visits, key=lambda v: v["start"]):
            areas = ", ".join(f"{k} {_dur(s)}" for k, s in (v.get("area_seconds") or {}).items() if s >= 0.5)
            clip_paths = [
                _rel(c["clip"], base) for inc in v.get("incidents") or [] for c in clips_by_incident.get(inc, [])
            ]
            lines.append(
                f"| {_t(v['start'])} | {v['visit']} | {_dur(v.get('duration_s'))} | "
                f"{' → '.join(v.get('path') or []) or '-'} | {areas or '-'} | "
                f"{_alarm_cell(v)} | {'<br>'.join(clip_paths) or '-'} | "
                f"{_rel(v.get('thumbnail'), base)} |"
                + (f" {distances[v['visit']].describe()} |" if show_walked else "")
                + people_report.visit_cells(links, v["visit"])
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yardwatch-report", description="Markdown activity report")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--date", default="today", help="YYYY-MM-DD, 'today' or 'yesterday' (last day of the report)")
    p.add_argument("--days", type=int, default=1, help="number of days ending at --date")
    p.add_argument("--out", type=Path, help="write to this file instead of stdout")
    p.add_argument("--no-legend", action="store_true", help="omit the 'How to read this' section")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    base = args.config.resolve().parent
    try:
        last = _parse_day(args.date)
    except ValueError:
        print(f"Bad --date: {args.date}", file=sys.stderr)
        return 2
    days = [last - timedelta(days=n) for n in range(max(1, args.days) - 1, -1, -1)]
    title = f"{days[0]:%Y-%m-%d}" + (f" to {days[-1]:%Y-%m-%d}" if len(days) > 1 else "")
    areas = ", ".join(f"{a.name} ({'ALARM' if a.alarm else 'logged'})" for a in cfg.areas) or "none"

    show_people = False
    parts = [f"# Front yard activity report: {title}", "", f"Areas: {areas}", ""]
    if not args.no_legend:
        parts += [LEGEND]
    for d in days:
        # Walk tests and checks are marked "test": true and left out.
        day_events = [e for e in read_events(cfg.events.folder, f"{d:%Y-%m-%d}") if not e.get("test")]
        visit_ids = [e["visit"] for e in day_events if e["type"] == "visit_end"]
        people = people_report.load(cfg.people.folder, visit_ids)
        show_people = show_people or bool(people[0])
        parts.append(render_day(day_events, d, base, walked_distances(cfg.movement.folder, visit_ids), people))
    if show_people and not args.no_legend:
        parts.insert(parts.index(LEGEND) + 1, people_report.LEGEND)
    text = "\n".join(parts).rstrip() + "\n"
    if args.out:
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
