"""Decides whether somebody has been here before. Pure functions, no database.

Three outcomes, like the "unknown" and "recognition" scores of Frigate's face
recognition: the same person, possibly the same, or somebody new. Calling two
people the same is the worse mistake, so everything doubtful ends up as
"possible", which is never counted as a visit of that person.

The thresholds come from measurements on real surveillance pictures; see
"How accurate is it?" in the README for what they were measured on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .height import Height, differ

SAME, POSSIBLE, NEW = "same", "possible", "new"

# Appearance scores (cosine, 1 = identical), chosen on 29 people of MEVID. At 0.65, 0.7% of
# strangers were taken for one of 20 known people; at 0.60 it was 0.9%, at 0.55 2.4%, at
# 0.70 0.3% but with fewer than half of the returning people recognised.
BODY_SAME = 0.65
BODY_POSSIBLE = 0.50
MARGIN = 0.05  # the next best person has to be at least this much less alike
SAME_CLOTHES_HOURS = 12.0  # after this, clothes may have changed: at most "possible"
# Face scores (cosine).
FACE_SAME = 0.50
FACE_POSSIBLE = 0.36  # what OpenCV recommends as "same"; too loose with many people
FACE_DIFFERENT = 0.15  # two clear faces less alike than this are two people
# A visit whose beginning and end look less alike than this may be two people.
SWAP = 0.30


@dataclass(frozen=True)
class Look:
    """What is known about one visit's person. `poor_light`: dark or black-and-white
    (infrared) pictures, in which different clothes look alike."""

    body: np.ndarray | None = None
    face: np.ndarray | None = None
    height: Height | None = None
    poor_light: bool = False


@dataclass(frozen=True)
class Known:
    """An earlier visit of a known person."""

    person: int
    look: Look
    start: float  # epoch seconds
    end: float


@dataclass(frozen=True)
class Candidate:
    person: int
    outcome: str  # SAME or POSSIBLE
    basis: str  # "face" or "appearance"
    score: float
    note: str = ""  # why it is not more certain


@dataclass(frozen=True)
class Decision:
    outcome: str
    candidates: tuple[Candidate, ...] = ()  # one for SAME, one or more for POSSIBLE, best first


def decide(look: Look, start: float, end: float, known: list[Known], not_them: set[int] = frozenset(),
           unsure: set[int] = frozenset()) -> Decision:
    """`not_them`: people who it can't be, because they were in view at the same time.
    `unsure`: the same, but so close together that it may have been one person."""
    people: dict[int, list[Known]] = {}
    for k in known:
        if k.person not in not_them:
            people.setdefault(k.person, []).append(k)
    found = [c for person, visits in people.items()
             if (c := _compare(look, start, end, person, visits, person in unsure))]
    found.sort(key=lambda c: (c.outcome == SAME, c.basis == "face", c.score), reverse=True)
    if not found:
        return Decision(NEW)
    best = found[0]
    if best.outcome == SAME:
        rivals = [c for c in found[1:] if c.basis == best.basis and best.score - c.score < MARGIN]
        if not rivals:
            return Decision(SAME, (best,))
        found = [Candidate(c.person, POSSIBLE, c.basis, c.score, "looks like more than one person")
                 for c in [best, *rivals]]
    return Decision(POSSIBLE, tuple(found[:3]))


def _compare(look: Look, start: float, end: float, person: int, visits: list[Known],
             unsure: bool) -> Candidate | None:
    # These hold for the person, not only for the visit that looks most alike.
    doubt = ("in view at the same time, too close together to tell" if unsure
             else "different height" if any(differ(look.height, k.look.height) for k in visits) else "")
    other_face = False
    if look.face is not None:
        faces = [float(look.face @ k.look.face) for k in visits if k.look.face is not None]
        if faces:
            if max(faces) >= FACE_SAME:
                return Candidate(person, POSSIBLE if doubt else SAME, "face", max(faces), doubt)
            if max(faces) >= FACE_POSSIBLE:
                return Candidate(person, POSSIBLE, "face", max(faces), "the face is not a clear match")
            if max(faces) < FACE_DIFFERENT:
                return None
            other_face = True
    if look.body is None:
        return None
    best: Candidate | None = None
    for k in visits:
        if k.look.body is None:
            continue
        score = float(look.body @ k.look.body)
        if score < BODY_POSSIBLE:
            continue
        note = ""
        if score < BODY_SAME:
            note = "not alike enough"
        elif doubt:
            note = doubt
        elif other_face:
            note = "the face looks different"
        elif max(start - k.end, k.start - end) > SAME_CLOTHES_HOURS * 3600:
            note = "too long ago to go by clothes"
        elif look.poor_light or k.look.poor_light:
            note = "too dark, or no colours"
        found = Candidate(person, POSSIBLE if note else SAME, "appearance", score, note)
        if best is None or (found.outcome == SAME, found.score) > (best.outcome == SAME, best.score):
            best = found
    return best


def split(vectors: list[np.ndarray]) -> int | None:
    """Index where a visit's pictures (in order of time) turn into somebody else,
    or None. Needs two pictures on both sides: one odd picture proves nothing."""
    if len(vectors) < 4:
        return None
    v = np.stack(vectors)
    scores = []
    for i in range(2, len(v) - 1):
        a, b = v[:i].mean(axis=0), v[i:].mean(axis=0)
        scores.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)))
    worst = int(np.argmin(scores))
    return worst + 2 if scores[worst] < SWAP else None
