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

from dataclasses import dataclass, replace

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

# Somebody has to get this far, both on the floor and in the picture (fraction of
# the frame height), before it counts as walking. The box jitters by so many
# pixels, so it is the picture that tells jitter from walking; far away that can
# be a metre or more of floor towards or away from the camera.
MIN_MOVE_M = 0.4
MIN_MOVE_FRAME = 0.04
# Averaging window against the jitter. Averaging also cuts turns short, so keep it small.
SMOOTH_SECONDS = 0.6
# Faster than this is not a person walking but the tracker jumping to someone else.
MAX_SPEED_MPS = 8.0
# Samples further apart than this are not averaged together, or joined in pictures.
GAP_SECONDS = 2.0
# Unmeasured stretches up to this long at the start or end of a visit (half out
# of the picture while walking in), or GAP_SECONDS in between, are let through...
EDGE_SECONDS = 1.0
# ...unless they add up to more than this many seconds, or this share of a long visit.
UNMEASURED_SECONDS = 3.0
MAX_UNMEASURED = 0.02
# Longer without any sighting than this, and the person may have been anywhere.
LOST_SECONDS = 5.0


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
    """Distance walked. Look at `status` before using `metres`:

    "complete"     metres is the distance walked
    "partial"      metres is a minimum: some movement couldn't be measured
    "unconfirmed"  it isn't certain (yet) that the camera was where it was
                   calibrated, so metres may be wrong (and may be partial too, see `partial`)
    "unknown"      metres is None, `reason` says why
    """

    metres: float | None
    coverage: float = 0.0  # share of the positions that could be measured, 0..1; for information
    samples: int = 0
    reason: str = ""
    partial: bool = False
    confirmed: bool = True

    @property
    def status(self) -> str:
        if self.metres is None:
            return "unknown"
        if not self.confirmed:
            return "unconfirmed"
        return "partial" if self.partial else "complete"

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    def describe(self) -> str:
        if self.metres is None or (self.partial and self.metres < MIN_MOVE_M):
            return "unknown"
        value = f"{self.metres:.1f} m" if self.metres < 10 else f"{self.metres:.0f} m"
        if self.partial:
            value = f"at least {value}"
        return value if self.confirmed else f"{value} (unconfirmed)"


def total(distances: list[Distance]) -> Distance:
    """Sum of several visits. One partial or unknown visit makes it partial, and
    one unconfirmed visit makes it unconfirmed."""
    samples = sum(d.samples for d in distances)
    known = [d for d in distances if d.metres is not None]
    if not known:
        return Distance(None, 0.0, samples, distances[0].reason if distances else "no visits")
    return Distance(
        sum(d.metres for d in known),
        sum(d.coverage * d.samples for d in distances) / max(samples, 1),
        samples,
        partial=len(known) < len(distances) or any(d.partial for d in known),
        confirmed=all(d.confirmed for d in known),
    )


def unconfirmed(distance: Distance) -> Distance:
    return replace(distance, confirmed=False) if distance.metres is not None else distance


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


def _is_move(metres: np.ndarray, frame: np.ndarray) -> bool:
    return bool(np.hypot(*metres) >= MIN_MOVE_M and np.hypot(*frame) >= MIN_MOVE_FRAME)


def _strays(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a stretch of path against the straight line from its first to its last
    sample: how far each sample is off the line, how far it has gone back along
    it, and its position along it."""
    line, rel = path[-1] - path[0], path - path[0]
    length = max(float(np.hypot(*line)), 1e-9)
    along = rel @ line / length
    off = np.linalg.norm(rel - np.clip(along, 0, length)[:, None] * line / length, axis=1)
    return off, np.maximum.accumulate(along) - along, along


def _corners(metres: np.ndarray, frame: np.ndarray) -> list[int]:
    """Indices that outline a path: between two corners, no sample strays from
    the straight line, or goes back along it, far enough to count as walking.
    This is Ramer-Douglas-Peucker with a check for going back, which it would
    miss when somebody paces up and down one line. Unlike counting steps from the
    last spot, it keeps the far point of every turn."""
    keep = {0, len(metres) - 1}
    todo = [(0, len(metres) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        off, back, along = _strays(metres[a:b + 1])
        off_frame, back_frame, _ = _strays(frame[a:b + 1])
        off = np.minimum(off / MIN_MOVE_M, off_frame / MIN_MOVE_FRAME)
        back = np.minimum(back / MIN_MOVE_M, back_frame / MIN_MOVE_FRAME)
        corner, k = int(off.argmax()), int(back.argmax())
        if off[corner] < 1:
            if back[k] < 1:
                continue
            corner = int(along[:k + 1].argmax()) or k  # where they turned round
        if corner in (0, b - a):
            continue
        keep.add(a + corner)
        todo += [(a, a + corner), (a + corner, b)]
    return sorted(keep)


def _jumps(t: np.ndarray, metres: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Samples that nobody could have walked to from the one before."""
    step = np.linalg.norm(np.diff(metres, axis=0), axis=1)
    allowed = MAX_SPEED_MPS * np.diff(t) + error[1:] + error[:-1]
    return np.flatnonzero(step > allowed) + 1


def _hides_movement(t: np.ndarray, ok: np.ndarray) -> bool:
    """Whether the samples that can't be measured could hide a real distance.
    Judged by how long they last, not by their share of a visit: somebody can
    stand still in view for an hour and then walk away out of range."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~ok, False].astype(int)))
    lost = 0.0
    for a, b in zip(edges[::2], edges[1::2]):  # samples a..b-1 can't be measured
        before, after = a > 0, b < len(t)
        seconds = t[b if after else b - 1] - t[a - 1 if before else a]
        if seconds > (GAP_SECONDS if before and after else EDGE_SECONDS):
            return True
        lost += seconds
    return lost > max(MAX_UNMEASURED * (t[-1] - t[0]), UNMEASURED_SECONDS)


def walked(t, xy, visible, plane: FloorPlane | None) -> Distance:
    """Metres walked along one visit's positions.

    The box jitters while a person stands still, and adding up every wobble
    would give many metres. So positions are averaged over a moment, and the
    path is reduced to its corners, which drops wobbles too small to be steps.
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

    # A box that is wrong for a moment jumps away and back: leave those samples out.
    good = np.flatnonzero(ok)
    starts = [0, *_jumps(t[good], metres[good], error[good]).tolist(), len(good)]
    if len(starts) > 2:
        for a, b in zip(starts, starts[1:]):
            if t[good[b - 1]] - t[good[a]] < EDGE_SECONDS:
                ok[good[a:b]] = False
        if ok.sum() < 2:
            return Distance(None, coverage, n, "the tracker kept jumping")
    partial = _hides_movement(t, ok)
    t, metres, error = t[ok], metres[ok], error[ok]
    frame = xy[ok] * [plane.aspect, 1.0]  # in frame heights

    jumps = _jumps(t, metres, error).tolist()  # jumps that lasted: an ID swap, most likely
    breaks = sorted({*jumps, *(s.start for s in split_gaps(t)), len(t)} - {0})
    for a, b in zip([0, *breaks], breaks):
        metres[a:b] = smooth(t[a:b], metres[a:b])
        frame[a:b] = smooth(t[a:b], frame[a:b])
    for i in breaks[:-1]:
        # Out of sight for a moment. The straight line across is counted below, but
        # the real way may have been longer.
        partial |= _is_move(metres[i] - metres[i - 1], frame[i] - frame[i - 1]) or t[i] - t[i - 1] > LOST_SECONDS

    walked_m = 0.0
    for a, b in zip([0, *jumps], [*jumps, len(t)]):
        corners = a + np.array(_corners(metres[a:b], frame[a:b]))
        if len(corners) > 2 or _is_move(metres[b - 1] - metres[a], frame[b - 1] - frame[a]):
            walked_m += float(np.linalg.norm(np.diff(metres[corners], axis=0), axis=1).sum())
    return Distance(walked_m, coverage, n, partial=bool(partial or jumps))
