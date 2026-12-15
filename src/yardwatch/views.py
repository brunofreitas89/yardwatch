"""Recognises whether the camera still points where it did.

A view is one source in one position. What a position looks like is kept as
"looks": image features (ORB) at one light level, never pictures. A view gathers
looks while yardwatch runs, so one that ran from day into night is recognised
in both.

When a new picture can't be matched to the known position and can't be ruled
out either (night against day), the run gets a separate, unconfirmed view. It
borrows the calibration of the view it is assumed to be, and everything measured
in it is marked as unconfirmed until a later picture settles the question.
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
# Two pictures at least this bright (0-255), this alike in brightness and this
# detailed should match if they show the same place.
DAYLIGHT = 60.0
LIKE_LIGHT = 2.0
DETAILED = 300
MAX_VIEWS_TRIED = 20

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
    light = float(gray.mean())
    # Stretch dark pictures to the full range first; ORB ignores faint contrast.
    low, high = np.percentile(gray, (1, 99.5))
    gray = np.clip((gray - low) * 255 / max(high - low, 4), 0, 255)
    if light < DAYLIGHT:
        gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
    points, descriptors = cv2.ORB_create(nfeatures=1500).detectAndCompute(gray.astype(np.uint8), None)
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
    if np.ptp(pa[inliers.ravel() == 1, 0]) < MIN_SPREAD * WIDTH:
        return None
    spots = np.array([[0, 0], [WIDTH, 0], [WIDTH, 0.6 * WIDTH], [0, 0.6 * WIDTH]], float)
    return float(np.linalg.norm(spots @ moved[:, :2].T + moved[:, 2] - spots, axis=1).max() / WIDTH)


def view_shift(reference: np.ndarray, frame: np.ndarray) -> float | None:
    return shift_between(look_at(reference), look_at(frame))


def judge(known: Iterable[Look], look: Look) -> tuple[str, float | None]:
    """(SAME, shift), (MOVED_AWAY, ...) or (UNSURE, None) for a picture against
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
        elif (min(old.light, look.light) >= DAYLIGHT
              and max(old.light, look.light) <= LIKE_LIGHT * min(old.light, look.light)
              and min(len(old.points), len(look.points)) >= DETAILED and verdict[1] is None):
            verdict = (MOVED_AWAY, None)  # two good daylight pictures of different scenes
    return verdict


def resolve_view(store: TrackStore, source: str, frames: np.ndarray | Sequence[np.ndarray],
                 force_new: bool = False, empty: bool = False) -> tuple[View, str]:
    """The stored view these frames show, or a new one. The second value says
    why: "same", "moved", "new" (nothing known yet) or "unsure" (a new,
    unconfirmed view). `empty`: there is nobody in the frames."""
    frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
    h, w = frames[-1].shape[:2]
    look = look_at(frames)
    known = [v for v in store.views(source) if abs(v.frame_wh[0] / v.frame_wh[1] - w / h) < 0.02]
    if force_new or not known:
        return store.add_view(source, frames[-1], look=look, empty=empty), NEW
    # Confirmed views first: matching one of those settles it. This also finds
    # an earlier view if the camera was put back.
    verdicts = {}
    for view in sorted(known, key=lambda v: not v.confirmed)[:MAX_VIEWS_TRIED]:
        verdicts[view.id] = judge(store.looks(view.id), look)[0]
        if verdicts[view.id] == SAME:
            store.use_view(view.id)
            return view, SAME
    last = known[0].id if known[0].confirmed else known[0].assumed_view
    if verdicts.get(last, UNSURE) == UNSURE:
        return store.add_view(source, frames[-1], look=look, assumed_view=last, empty=empty), UNSURE
    return store.add_view(source, frames[-1], look=look, empty=empty), MOVED_AWAY


def confirm_view(store: TrackStore, view: View, same_as: int) -> View:
    """The unconfirmed `view` is the same position as `same_as`. Merge them, and
    any other unconfirmed views (earlier nights, say) that this settles as well."""
    merged = store.merge_view(view.id, same_as)
    for other in store.views(view.source):
        if other.assumed_view == same_as:
            known = store.looks(same_as)
            if any(judge(known, look)[0] == SAME for look in store.looks(other.id)):
                merged = store.merge_view(other.id, same_as)
    return merged
