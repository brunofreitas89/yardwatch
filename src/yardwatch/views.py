"""Recognises whether the camera still points where it did.

A view is one source in one position. What a position looks like is kept as
"looks": image features (ORB) at one light level, never pictures. A view gathers
looks while yardwatch runs, so one that ran from day into night is recognised
in both.

There are three answers. SAME and MOVED_AWAY both need a good match, spread over
the picture, that measures how far the picture shifted. Anything else is UNSURE:
two pictures that don't match may be night and day, a switch to infrared, or
something in the way, so that is never taken as proof that the camera moved.

Many cameras write the time and a name on the picture. That text stays put when
the camera moves, so the top and bottom of the picture, where it is, are ignored.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .tracks import TrackStore, View

log = logging.getLogger(__name__)

WIDTH = 640  # pictures are compared at this width
MOVED = 0.015  # a shift by this fraction of the frame width means the camera moved
EXACT = 0.005  # shift allowed for a look that others will be compared with
MIN_MATCHES = 25  # matching details needed to judge that
MIN_SPREAD = 0.3  # of the width they must cover, or it may be one object that moved
MIN_SPREAD_DOWN = 0.12  # the same up and down (also of the width), or it may be a line of text
TEXT_BAND = 0.16  # of the height, at the top and at the bottom: cameras write there
DARK = 60.0  # average brightness (0-255) under which noise needs smoothing
MAX_VIEWS_TRIED = 8  # comparing takes about 10 ms per look

SAME, MOVED_AWAY, UNSURE, NEW = "same", "moved", "unsure", "new"


@dataclass(frozen=True)
class Look:
    """What a position looks like in one light."""

    light: float  # average brightness, 0-255
    points: np.ndarray  # N x 2 float32, in a picture WIDTH wide
    descriptors: np.ndarray  # N x 32 uint8


def look_at(frames: np.ndarray | Sequence[np.ndarray]) -> Look:
    """The look of one picture, or of several averaged, which takes out much of
    a camera's noise in the dark."""
    frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
    h, w = frames[0].shape[:2]
    size = (WIDTH, round(WIDTH * h / w))
    gray = np.mean([
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)
        for f in frames
    ], axis=0)
    band = round(TEXT_BAND * size[1])
    scene = gray[band:size[1] - band]
    light = float(scene.mean())
    # Stretch dark pictures to the full range first; ORB ignores faint contrast.
    low, high = np.percentile(scene, (1, 99.5))
    gray = np.clip((gray - low) * 255 / max(high - low, 4), 0, 255)
    if light < DARK:
        gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
    mask = np.zeros(gray.shape, np.uint8)
    mask[band:size[1] - band] = 255
    points, descriptors = cv2.ORB_create(nfeatures=1500).detectAndCompute(gray.astype(np.uint8), mask)
    if descriptors is None:
        return Look(light, np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8))
    return Look(light, np.float32([p.pt for p in points]), descriptors)


def shift_between(a: Look, b: Look) -> float | None:
    """How far the camera moved between two looks, as a fraction of the frame
    width. None if they have too little in common to tell."""
    if min(len(a.points), len(b.points)) < MIN_MATCHES:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(a.descriptors, b.descriptors)
    if len(matches) < MIN_MATCHES:
        return None
    pa = a.points[[m.queryIdx for m in matches]]
    pb = b.points[[m.trainIdx for m in matches]]
    moved, inliers = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3.0)
    if moved is None or int(inliers.sum()) < max(MIN_MATCHES, 0.2 * len(matches)):
        return None
    # Leaving out the outermost few, which can be chance matches.
    (left, top), (right, bottom) = np.percentile(pa[inliers.ravel() == 1], (5, 95), axis=0)
    if right - left < MIN_SPREAD * WIDTH or bottom - top < MIN_SPREAD_DOWN * WIDTH:
        return None
    spots = np.array([[0, 0], [WIDTH, 0], [WIDTH, 0.6 * WIDTH], [0, 0.6 * WIDTH]], float)
    return float(np.linalg.norm(spots @ moved[:, :2].T + moved[:, 2] - spots, axis=1).max() / WIDTH)


def view_shift(reference: np.ndarray, frame: np.ndarray) -> float | None:
    return shift_between(look_at(reference), look_at(frame))


def judge(known: Iterable[Look], look: Look) -> tuple[str, float | None]:
    """(SAME, shift), (MOVED_AWAY, shift) or (UNSURE, None) for a picture against
    the looks of one position."""
    verdict: tuple[str, float | None] = (UNSURE, None)
    for old in known:
        try:
            shift = shift_between(old, look)
        except cv2.error:
            log.exception("could not compare the camera view")
            continue
        if shift is not None:
            if shift <= MOVED:
                return SAME, shift
            verdict = (MOVED_AWAY, shift)
    return verdict


def find_view(store: TrackStore, source: str, look: Look, frame_wh: tuple[int, int]) -> tuple[View | None, str]:
    """The view this look belongs to. SAME: that one. MOVED_AWAY: none, the
    camera has moved away from the last one. UNSURE: the last one, but it
    can't be told whether it still is. NEW: none known yet."""
    w, h = frame_wh
    known = [v for v in store.views(source) if abs(v.frame_wh[0] / v.frame_wh[1] - w / h) < 0.02]
    if not known:
        return None, NEW
    last, told = known[0], UNSURE
    for view in known[:MAX_VIEWS_TRIED]:  # also finds an earlier view if the camera was put back
        verdict = judge(store.looks(view.id), look)[0]
        if verdict == SAME:
            return view, SAME
        if view is last:
            told = verdict
    if (told == UNSURE and last.plane is None and len(look.points) >= MIN_MATCHES
            and all(len(old.points) < MIN_MATCHES for old in store.looks(last.id))):
        return None, NEW  # it began in the dark, so it could never be recognised
    return (None if told == MOVED_AWAY else last), told


def new_view(store: TrackStore, source: str, frame: np.ndarray, look: Look, empty: bool = False) -> View:
    """The camera is somewhere new. `empty`: there is nobody in the frame."""
    before = store.views(source)
    if before:
        store.lost_view(before[0].id, moved=True)
    return store.add_view(source, frame, look=look, empty=empty)


def resolve_view(store: TrackStore, source: str, frames: np.ndarray | Sequence[np.ndarray],
                 force_new: bool = False) -> tuple[View, str]:
    """The stored view these frames show. Adds one if there is none yet (NEW) or
    the camera has moved (MOVED_AWAY). On UNSURE it is the last view, which may
    be wrong."""
    frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
    h, w = frames[-1].shape[:2]
    look = look_at(frames)
    view, verdict = (None, NEW) if force_new else find_view(store, source, look, (w, h))
    if view is None:
        return new_view(store, source, frames[-1], look), verdict
    if verdict == SAME:
        store.use_view(view.id)
    return view, verdict
