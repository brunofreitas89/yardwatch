"""Per-person tables for the daily report and `yardwatch-people show`.

Only visits that were matched, or given by the owner, count for a person.
Possible ones are listed apart, in every table, and never added to a total.
"""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .floor import Distance, total
from .people import Link, PeopleStore, Person

LEGEND = """\
### People
- **Person**: who the visit was matched to, by looks (clothes, build), and by face when one was
  clear enough (the owner can turn that off). Numbers are given by the program, names by the owner. This is an estimate, not
  proof of identity: "matched by ..." can be wrong, "set by owner" is confirmed by the owner.
- **possibly person N**: not sure enough. Do not count such a visit as person N's. Give it
  separately, e.g. "3 visits, and 1 more that may have been them".
- **unknown**: there was no clear picture, or the visit may show two people. A person who isn't
  listed may still have been here as one of these, or under a new number: somebody who changed
  clothes, or comes back another day, often gets a new number. So never answer "no, they were not
  here" from this report, only "not recognised".
- In the People table, **Visits**, times, alarms and **Walked** cover certain matches only.
"""


@dataclass
class Summary:
    person: Person
    visits: list[dict] = field(default_factory=list)  # visit_end events
    possible: list[dict] = field(default_factory=list)


def load(folder: Path, visit_ids: list[str]) -> tuple[dict[str, Link], dict[str, set[Person]]]:
    """Links per visit, and who else each visit may have been. Never fails."""
    try:
        with PeopleStore(folder) as store:
            links = store.links(visit_ids)
            wanted, maybe = set(visit_ids), {}
            for person in store.people():
                for link in store.possible_visits(person.id):
                    if link.visit_id in wanted:
                        maybe.setdefault(link.visit_id, set()).add(person)
            return links, maybe
    except FileNotFoundError:
        return {}, {}
    except (sqlite3.Error, OSError, RuntimeError) as e:
        print(f"People left out: {e}", file=sys.stderr)
        return {}, {}


def summarise(visits: list[dict], links: dict[str, Link], maybe: dict[str, set[Person]]) -> list[Summary]:
    """One per person, by first visit; people who were only possibly there come last."""
    out: dict[int, Summary] = {}
    for v in sorted(visits, key=lambda v: v["start"]):
        link = links.get(v["visit"])
        if link and link.person:
            out.setdefault(link.person.id, Summary(link.person)).visits.append(v)
    for v in sorted(visits, key=lambda v: v["start"]):
        for person in sorted(maybe.get(v["visit"], ()), key=lambda p: p.id):
            out.setdefault(person.id, Summary(person)).possible.append(v)
    return list(out.values())


def clock(ts: str) -> str:
    return datetime.fromisoformat(ts).strftime("%H:%M:%S")


def duration(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def area_times(visits: list[dict]) -> str:
    seconds: dict[str, float] = {}
    for v in visits:
        for area, s in (v.get("area_seconds") or {}).items():
            seconds[area] = seconds.get(area, 0.0) + s
    return ", ".join(f"{a} {duration(s)}" for a, s in seconds.items() if s >= 0.5) or "-"


def walked_total(visits: list[dict], distances: dict[str, Distance]) -> str:
    return total([distances.get(v["visit"], Distance(None)) for v in visits]).describe()


def visit_cells(links: dict[str, Link], visit_id: str) -> str:
    """The Person and How sure columns of the visits table; nothing if nobody is known at all."""
    if not links:
        return ""
    link = links.get(visit_id)
    return f" {link.who()} | {link.why()} |" if link else " unknown (not compared) | - |"


def render_people(summaries: list[Summary], distances: dict[str, Distance]) -> list[str]:
    """Markdown lines of the per-person table."""
    if not summaries:
        return []
    lines = ["### People", "",
             "| Person | Visits | First seen | Last seen | Time | Time in areas | Visits with alarm | Walked "
             "| Not certain: may also be them |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        possible = ", ".join(f"{v['visit']} at {clock(v['start'])}" for v in s.possible) or "-"
        if s.visits:
            lines.append(
                f"| {s.person.label} | {len(s.visits)} | {clock(s.visits[0]['start'])} | "
                f"{clock(max(v['end'] for v in s.visits))} | "
                f"{duration(sum(v.get('duration_s') or 0 for v in s.visits))} | {area_times(s.visits)} | "
                f"{sum(bool(v.get('alarm')) for v in s.visits)} | {walked_total(s.visits, distances)} | {possible} |")
        else:
            lines.append(f"| {s.person.label} | 0 certain | - | - | - | - | - | - | {possible} |")
    return [*lines, ""]
