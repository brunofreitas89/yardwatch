"""Floor geometry: where a person stands, how far apart two spots are in metres,
and how far somebody walked.

Positions are the bottom centre of a person's box, normalized to 0..1 of the
frame. A `FloorPlane` turns them into metres, using four clicked corners of a
floor rectangle whose size is known (a homography, the same method as
supervision's speed estimation example, MIT licence).

Distances are never guessed. A position only counts when a small pixel error
there is still a small error on the floor, which rules out spots far from the
calibrated rectangle and near the horizon. What can't be measured is reported
as unknown, or as "at least" when only part of a visit could be measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# A box this close to the frame border (fraction of the frame) is cut off by it.
EDGE_MARGIN = 0.01

# Error assumed for a box edge, as a fraction of the frame height (7 px at 720p).
PIXEL_ERROR = 0.01
# Positions where that error moves the spot by more than this are not measured.
MAX_ERROR_M = 1.0
# ...nor are positions further from the rectangle than this many times its longer side.
MAX_REACH = 2.0

# Averaging window that takes out the frame-to-frame jitter of the box.
SMOOTH_SECONDS = 1.2
# A person has to get this far from their last counted spot before it counts as
# walking, or MOVE_ERRORS times what PIXEL_ERROR is worth there if that is more.
MIN_MOVE_M = 0.4
MOVE_ERRORS = 2.0
# Faster than this is not a person walking but the tracker jumping to someone else.
MAX_SPEED_MPS = 8.0
# Samples further apart than this are not averaged together, or joined in pictures.
GAP_SECONDS = 2.0


def foot_point(xyxy, frame_wh: tuple[int, int]) -> tuple[float, float, bool]:
    """(x, y, visible) of a box's bottom centre, normalized to the frame.

    `visible` is False when the frame edge cuts the box off at the bottom (the
    feet are below the picture) or at a side (the centre is off), because the
    point is then not where the person stands.
    """
    w, h = frame_wh
    x1, _, x2, y2 = (float(c) for c in xyxy)
    x1, x2, y2 = x1 / (w - 1), x2 / (w - 1), y2 / (h - 1)
    visible = y2 < 1 - EDGE_MARGIN and x1 > EDGE_MARGIN and x2 < 1 - EDGE_MARGIN
    return min(max((x1 + x2) / 2, 0.0), 1.0), min(max(y2, 0.0), 1.0), visible


class FloorPlane:
    """Maps normalized frame positions to metres on the floor.

    Corners go around the rectangle: 1-2 is `width_m` long and 2-3 is
    `length_m`. Corner 1 is (0, 0) in metres, corner 3 is (width, length).
    """

    def __init__(self, corners, width_m: float, length_m: float, aspect: float) -> None:
        """`aspect` is frame width / height."""
        self.corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        self.width_m, self.length_m, self.aspect = float(width_m), float(length_m), float(aspect)
        if self.corners.shape != (4, 2):
            raise ValueError("the floor rectangle needs exactly 4 corners")
        if not (0 < self.width_m < 1000 and 0 < self.length_m < 1000):
            raise ValueError("the rectangle's sides must be longer than 0 m")
        quad = self.corners.astype(np.float32)
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1e-3:
            raise ValueError("click the corners in order around the rectangle; "
                             "they must not cross, line up or be too close together")
        target = np.array([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]], np.float32)
        m = cv2.getPerspectiveTransform(quad, target)
        # Scale so the perspective divisor is positive on the rectangle's side of the horizon.
        self._m = m * np.sign(m[2] @ [*self.corners.mean(axis=0), 1.0])
        self._inverse = np.linalg.inv(self._m)

    def project(self, xy) -> tuple[np.ndarray, np.ndarray]:
        """(metres N x 2, error N). Metres are NaN where they can't be trusted;
        `error` is how many metres a PIXEL_ERROR mistake is worth at each spot."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        m = self._m
        div = xy @ m[2, :2] + m[2, 2]
        with np.errstate(all="ignore"):
            out = (xy @ m[:2, :2].T + m[:2, 2]) / div[:, None]
            # How far the spot moves for a small step in the picture, with x put
            # into units of the frame height too. The largest stretch is the 2-norm.
            jac = (m[None, :2, :2] - out[:, :, None] * m[None, None, 2, :2]) / div[:, None, None]
            jac = jac / np.array([self.aspect, 1.0])
            a, b = (jac**2).sum(axis=(1, 2)), np.linalg.det(np.nan_to_num(jac, posinf=0, neginf=0))
            error = PIXEL_ERROR * np.sqrt((a + np.sqrt(np.maximum(a**2 - 4 * b**2, 0))) / 2)
            size = np.array([self.width_m, self.length_m])
            outside = np.linalg.norm(np.maximum(np.maximum(-out, out - size), 0), axis=1)
            ok = (div > 0) & (error <= MAX_ERROR_M) & (outside <= MAX_REACH * size.max())
        out[~ok] = np.nan
        return out, error

    def to_frame(self, metres) -> np.ndarray:
        """Floor metres -> normalized frame positions (for drawing)."""
        pts = np.asarray(metres, dtype=np.float64).reshape(-1, 2)
        p = np.c_[pts, np.ones(len(pts))] @ self._inverse.T
        with np.errstate(all="ignore"):
            return p[:, :2] / p[:, 2:]


@dataclass(frozen=True)
class Distance:
    """Distance walked. `metres` is None when it isn't known."""

    metres: float | None
    coverage: float = 0.0  # share of the positions that could be measured, 0..1
    samples: int = 0
    reason: str = ""  # why metres is None

    @property
    def complete(self) -> bool:
        """False: part of the walk was out of range, so metres is a minimum."""
        return self.metres is not None and self.coverage >= 0.9

    def describe(self) -> str:
        if self.metres is None:
            return "unknown"
        value = f"{self.metres:.1f} m" if self.metres < 10 else f"{self.metres:.0f} m"
        if self.complete:
            return value
        return f"at least {value}" if self.metres >= MIN_MOVE_M else "unknown"


def total(distances: list[Distance]) -> Distance:
    """Sum of several visits. Visits that couldn't be measured lower `coverage`,
    so a partly unknown total reads as "at least"."""
    samples = sum(d.samples for d in distances)
    known = [d.metres for d in distances if d.metres is not None]
    if not known:
        return Distance(None, 0.0, samples, distances[0].reason if distances else "no visits")
    # A visit without any samples left (expired) still has to count as a hole.
    weights = [max(d.samples, 1) for d in distances]
    coverage = sum(d.coverage * w for d, w in zip(distances, weights)) / sum(weights)
    if len(known) < len(distances):
        coverage = min(coverage, 0.89)
    return Distance(sum(known), coverage, samples)


def split_gaps(t: np.ndarray, gap: float = GAP_SECONDS) -> list[slice]:
    """Runs of samples without a pause longer than `gap` seconds."""
    if len(t) == 0:
        return []
    cuts = [0, *(np.flatnonzero(np.diff(t) > gap) + 1).tolist(), len(t)]
    return [slice(a, b) for a, b in zip(cuts, cuts[1:])]


def smooth(t: np.ndarray, xy: np.ndarray, window: float = SMOOTH_SECONDS) -> np.ndarray:
    """Centred moving average over `window` seconds. The window shrinks evenly
    towards both ends, so the first and last positions stay where they were."""
    half = np.minimum(window / 2, np.minimum(t - t[0], t[-1] - t))
    lo = np.searchsorted(t, t - half - 1e-6, side="left")
    hi = np.searchsorted(t, t + half + 1e-6, side="right")
    sums = np.vstack([np.zeros((1, xy.shape[1])), np.cumsum(xy, axis=0)])
    return (sums[hi] - sums[lo]) / (hi - lo)[:, None]


def walked(t, xy, visible, plane: FloorPlane | None) -> Distance:
    """Metres walked along one visit's positions.

    The box jitters while a person stands still, and adding up every wobble
    would give many metres. So positions are averaged over a moment, and a step
    only counts once the person is clearly away from the last counted spot
    (the threshold grows where a pixel covers more floor). Frigate thins its
    object paths with a movement threshold in the same way.
    """
    t, xy = np.asarray(t, float), np.asarray(xy, float).reshape(-1, 2)
    n = len(t)
    if plane is None:
        return Distance(None, 0.0, n, "not calibrated")
    if n == 0:
        return Distance(None, 0.0, 0, "no positions recorded")
    metres, error = plane.project(xy)
    ok = np.asarray(visible, bool) & ~np.isnan(metres[:, 0])
    coverage = float(ok.mean())
    if ok.sum() < 2:
        return Distance(None, coverage, n, "outside the calibrated floor, or feet not visible")
    t, metres, error = t[ok], metres[ok], error[ok]

    # Cut where the position jumps further than anyone can run (an ID swap, or a
    # box that suddenly ends at someone's knees), and don't count the jump.
    step = np.linalg.norm(np.diff(metres, axis=0), axis=1)
    allowed = MAX_SPEED_MPS * np.diff(t) + error[1:] + error[:-1]
    jumps = set((np.flatnonzero(step > allowed) + 1).tolist())
    pauses = {s.start for s in split_gaps(t)}
    starts = sorted(jumps | pauses | {0})

    walked_m = 0.0
    anchor, moved_at = metres[0], None
    for a, b in zip(starts, [*starts[1:], len(t)]):
        path = smooth(t[a:b], metres[a:b])
        if a in jumps:
            anchor, moved_at = path[0], None
        for now, p, err in zip(t[a:b], path, error[a:b]):
            d = float(np.hypot(*(p - anchor)))
            if d >= max(MIN_MOVE_M, MOVE_ERRORS * err):
                walked_m += d
                anchor, moved_at = p, now
    if moved_at is not None and t[-1] - moved_at < GAP_SECONDS:
        # Still walking when last seen: the begun step counts as well.
        walked_m += float(np.hypot(*(path[-1] - anchor)))
    return Distance(walked_m, coverage, n)
