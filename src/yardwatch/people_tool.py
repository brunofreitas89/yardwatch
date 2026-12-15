"""People who were seen: list them, look somebody up, correct mistakes.

    uv run yardwatch-people                              everybody, last seen first
    uv run yardwatch-people show 3                       person 3 today
    uv run yardwatch-people show Anna --days 7           ... the last 7 days
    uv run yardwatch-people name 3 Anna                  give person 3 a name
    uv run yardwatch-people merge 5 3                    5 is the same person as 3
    uv run yardwatch-people different 5 3                5 is not 3, whatever they look like
    uv run yardwatch-people move v20261215-140201-3 5    that visit was person 5 (or: new)
    uv run yardwatch-people forget 3                     delete everything about person 3
    uv run yardwatch-people delete-faces                 delete all face data

People go by number or name. Works while yardwatch is running.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from .config import AppConfig, load_config
from .events import read_events
from .people import Link, PeopleStore, Person
from .people_report import area_times, clock, duration, walked_total
from .report import _parse_day, walked_distances
from .tracks import TrackStore


def _days(first: date, last: date) -> list[date]:
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def _ended_visits(cfg: AppConfig, days: list[date]) -> dict[str, dict]:
    return {e["visit"]: e for d in days for e in read_events(cfg.events.folder, f"{d:%Y-%m-%d}")
            if e["type"] == "visit_end" and not e.get("test")}


def _person(store: PeopleStore, who: str) -> Person:
    person = store.find(who)
    if person is None:
        raise ValueError(f"no person {who}. `yardwatch-people` lists them")
    return person


def _heights(cfg: AppConfig, visits: list[Link]) -> list[float]:
    """Sorted; only of visits for which the camera was certainly where it was calibrated."""
    try:
        with TrackStore(cfg.movement.folder) as tracks:
            return sorted(v.height.metres for v in visits
                          if v.height and (track := tracks.track(v.visit_id)) and track.confirmed)
    except (FileNotFoundError, sqlite3.Error, RuntimeError):
        return []


def _list(store: PeopleStore, cfg: AppConfig) -> None:
    people = [(p, store.visits_of(p.id), store.possible_visits(p.id)) for p in store.people()]
    if not people:
        print("Nobody yet.")
    for person, visits, possible in sorted(people, key=lambda x: x[1][-1].start if x[1] else datetime.min.astimezone(),
                                           reverse=True):
        heights = _heights(cfg, visits)
        print(f"{person.label}: {len(visits)} visit{'s' if len(visits) != 1 else ''}"
              + (f" (and {len(possible)} that may be them)" if possible else "")
              + (f", last {visits[-1].start:%Y-%m-%d %H:%M}" if visits else "")
              + (f", about {heights[len(heights) // 2]:.2f} m tall" if heights else ""))
        picture = next((v.picture for v in reversed(visits) if v.picture), None)
        if picture:
            print(f"    {picture}")


def _show(store: PeopleStore, cfg: AppConfig, person: Person, first: date, last: date) -> None:
    def inside(links):
        return [v for v in links if first <= v.end.date() <= last]  # like the events and the daily report

    period = f"{first:%Y-%m-%d}" + (f" to {last:%Y-%m-%d}" if first != last else "")
    visits, possible = inside(store.visits_of(person.id)), inside(store.possible_visits(person.id))
    ended = _ended_visits(cfg, _days(first, last))
    distances = walked_distances(cfg.movement.folder, [v.visit_id for v in [*visits, *possible]])

    def details(link: Link) -> dict:
        return ended.get(link.visit_id) or {
            "visit": link.visit_id, "start": link.start.isoformat(), "end": link.end.isoformat(),
            "duration_s": (link.end - link.start).total_seconds()}

    def lines(links) -> None:
        for link in links:
            e = details(link)
            walked = distances.get(link.visit_id)
            print(f"  {link.start:%Y-%m-%d} {clock(e['start'])}-{clock(e['end'])}  {link.visit_id}  "
                  f"{duration(e['duration_s'])}  path {' > '.join(e.get('path') or []) or '-'}  "
                  f"{'ALARM  ' if e.get('alarm') else ''}walked {walked.describe() if walked else 'unknown'}")
            print(f"      {link.who()}: {link.why()}" + (f"; {link.picture}" if link.picture else ""))

    print(f"{person.label}, {period}")
    if visits:
        events = [details(v) for v in visits]
        print(f"Visits: {len(visits)}, time in view {duration(sum(e['duration_s'] for e in events))}, "
              f"visits with alarm {sum(bool(e.get('alarm')) for e in events)}, walked {walked_total(events, distances)}")
        print(f"Areas: {area_times(events)}")
        lines(visits)
    else:
        print("Not recognised in this period." + ("" if possible else " They may have been missed: see the README."))
    if possible:
        print(f"\nNot certain, not counted above: {len(possible)} visit{'s' if len(possible) != 1 else ''} "
              "that may be them")
        lines(possible)
        print("If it is them: yardwatch-people merge NUMBER " + str(person.id)
              + "   If not: yardwatch-people different NUMBER " + str(person.id))


def _files(cfg: AppConfig, visits: list[Link]) -> tuple[list[Path], list[Path]]:
    """(thumbnails, alarm snapshots and clips) of these visits, from the event log."""
    ids = {v.visit_id for v in visits}
    days = sorted({d for v in visits for d in (v.start.date(), v.end.date() + timedelta(days=1), v.end.date())})
    thumbnails, snapshots, videos = [], [], []
    for day in days:
        for e in read_events(cfg.events.folder, f"{day:%Y-%m-%d}"):
            if e["type"] == "visit_end" and e["visit"] in ids and e.get("thumbnail"):
                thumbnails.append(Path(e["thumbnail"]))
            elif e["type"] == "alarm_start" and ids & set(e.get("visits") or []) and e.get("snapshot"):
                snapshots.append(Path(e["snapshot"]))
            elif e["type"] == "clip_saved" and ids & set(e.get("visits") or []) and e.get("clip"):
                videos.append(Path(e["clip"]))
    return thumbnails, [p for p in dict.fromkeys([*snapshots, *videos]) if p.exists()]


def _forget(store: PeopleStore, cfg: AppConfig, person: Person, yes: bool, clips: bool) -> int:
    visits = store.visits_of(person.id)
    footage = _files(cfg, visits)[1]
    print(f"This deletes {person.label}: {len(visits)} visits with their pictures, vectors and walked paths. "
          "It can't be undone.")
    if footage:
        print(f"{len(footage)} alarm snapshots and video clips also show them, and maybe other people. "
              + ("They are deleted too." if clips else "They are kept; add --clips to delete them too."))
    if not yes:
        try:
            if input("Type yes to delete: ").strip().lower() != "yes":
                print("Nothing deleted.")
                return 1
        except EOFError:
            print("\nNothing deleted. Add --yes to delete without asking.")
            return 1
    # The person goes last, so that after a problem the same command can be run again. Visits
    # are looked up anew, because yardwatch may have added one in the meantime.
    while True:
        traces = False
        if store.find(person.id) is None:
            print(f"Error: {person.label} is gone already, maybe merged into somebody else. `yardwatch-people` "
                  "lists everybody", file=sys.stderr)
            return 1
        visits, possible = store.visits_of(person.id), store.possible_visits(person.id)
        thumbnails, footage = _files(cfg, visits)
        problems = []
        try:
            with TrackStore(cfg.movement.folder) as tracks:
                traces = not tracks.delete(v.visit_id for v in visits)
        except FileNotFoundError:
            pass
        except (sqlite3.Error, OSError, RuntimeError) as e:
            problems.append(f"their walked paths in {cfg.movement.folder}: {e}")
        for path in [*thumbnails, *(footage if clips else [])]:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                problems.append(f"{path}: {e.strerror}")
        if not problems:
            try:
                if not store.forget(person.id, {v.visit_id for v in visits}):
                    continue
            except (sqlite3.Error, OSError) as e:
                problems.append(f"their pictures and vectors in {cfg.people.folder}: {e}")
        break
    if problems:
        for problem in problems:
            print(f"Could not delete {problem}", file=sys.stderr)
        print(f"{person.label} is NOT completely deleted. Run the same command again to delete the rest.",
              file=sys.stderr)
        return 1
    traces |= store.traces_left
    print(f"Deleted {person.label}, {len(visits)} visits.")
    if footage and not clips:
        print("Still there:\n" + "\n".join(f"  {p}" for p in footage))
    if possible:
        print("These visits may also be them, and are kept:\n"
              + "\n".join(f"  {v.visit_id}  {v.who()}" for v in store.links([p.visit_id for p in possible]).values()))
    print("The event log keeps the times and areas of the visits, without pictures. Pictures you made with "
          "yardwatch-map, and reports you saved, are not changed.")
    return _traces_notice() if traces else 0


def _traces_notice() -> int:
    print("NOT finished yet: another program is reading the database, so traces of the deleted data are still in "
          "its -wal file. A running yardwatch clears them within the hour, otherwise yardwatch does when it next "
          "starts.", file=sys.stderr)
    return 1


def _visit_span(cfg: AppConfig, visit_id: str) -> tuple[float, float] | None:
    """Start and end of a visit that recognition skipped, from the event log."""
    try:
        day = datetime.strptime(visit_id[1:9], "%Y%m%d").date()
    except ValueError:
        return None
    e = _ended_visits(cfg, [day, day + timedelta(days=1)]).get(visit_id)
    return (datetime.fromisoformat(e["start"]).timestamp(), datetime.fromisoformat(e["end"]).timestamp()) if e else None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="yardwatch-people", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    sub = p.add_subparsers(dest="command")
    sub.add_parser("list", help="everybody (the default)")
    show = sub.add_parser("show", help="one person's visits")
    show.add_argument("person")
    show.add_argument("--date", default="today", help="YYYY-MM-DD, 'today' or 'yesterday' (last day of the range)")
    show.add_argument("--days", type=int, default=1, help="number of days ending at --date")
    name = sub.add_parser("name", help="name somebody")
    name.add_argument("person")
    name.add_argument("name", help="'' takes the name away")
    merge = sub.add_parser("merge", help="two people are the same one")
    merge.add_argument("person", help="goes away")
    merge.add_argument("into", help="stays")
    merge.add_argument("--force", action="store_true", help="even if both were in view at the same time")
    different = sub.add_parser("different", help="two people are not the same one")
    different.add_argument("person")
    different.add_argument("other")
    move = sub.add_parser("move", help="a visit was somebody else")
    move.add_argument("visit")
    move.add_argument("to", help="a person, or 'new'")
    move.add_argument("--force", action="store_true", help="even if both were in view at the same time")
    forget = sub.add_parser("forget", help="delete everything about a person")
    forget.add_argument("person")
    forget.add_argument("--clips", action="store_true", help="also video clips and alarm snapshots showing them")
    forget.add_argument("--yes", action="store_true", help="don't ask")
    sub.add_parser("delete-faces", help="delete all face data")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
        with PeopleStore(cfg.people.folder) as store:
            return _run(args, cfg, store)
    except FileNotFoundError as e:
        print(str(e).capitalize() if "nobody" in str(e) else e)
        return 1
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, cfg: AppConfig, store: PeopleStore) -> int:
    if args.command in (None, "list"):
        _list(store, cfg)
        if cfg.people.enabled is False:
            print("(Recognition is off: people.enabled in config.yaml)")
    elif args.command == "show":
        last = _parse_day(args.date)
        _show(store, cfg, _person(store, args.person), last - timedelta(days=max(1, args.days) - 1), last)
    elif args.command == "name":
        person = _person(store, args.person)
        store.name(person.id, args.name)
        print(f"{person.label} is now {_person(store, str(person.id)).label}.")
    elif args.command == "merge":
        person, into = _person(store, args.person), _person(store, args.into)
        store.merge(person.id, into.id, args.force)
        print(f"{person.label} is now part of {_person(store, str(into.id)).label}.")
    elif args.command == "different":
        person, other = _person(store, args.person), _person(store, args.other)
        store.different(person.id, other.id)
        print(f"{person.label} and {other.label} are noted as different people.")
    elif args.command == "move":
        to = None if args.to.lower() == "new" else _person(store, args.to).id
        print(f"{args.visit} now belongs to "
              f"{store.move(args.visit, to, _visit_span(cfg, args.visit), args.force).label}.")
    elif args.command == "forget":
        return _forget(store, cfg, _person(store, args.person), args.yes, args.clips)
    elif args.command == "delete-faces":
        print(f"Deleted the face data of {store.delete_faces()} visits. If yardwatch is running, it saves no more "
              "faces until it is restarted.")
        if cfg.people.faces:
            print("Faces are still on in your settings, so it will after a restart. To stop that, set people.faces "
                  "to false in config.yaml.")
        if store.traces_left:
            return _traces_notice()
    return 0


if __name__ == "__main__":
    sys.exit(main())
