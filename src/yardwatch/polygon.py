"""Geometry for the area editor: masks to small outlines, cutting, corner edits.

No windows and no model here, so all of it can be unit-tested. Points are
integer pixels and masks are boolean arrays of the same frame.

An area is saved as ONE polygon without holes, and a person is "in" it when
their feet (bottom centre of their box) are inside. That drives the choices:

- Holes are filled. The ground continues under a parked car or a table.
- An object standing at the edge of the floor leaves a notch. It is filled only
  on image rows that have chosen floor on both sides of the object: the same row
  is roughly the same distance from the camera, so that is where the object
  stands. Its upper part is left out, because feet seen "there" belong to
  someone further away, hidden behind it.
- Surfaces a small gap apart are joined. Ones further apart are not, since that
  would watch ground nobody chose; the largest piece is kept.
- Whatever the reason a chosen surface is missing, `Outline.shares` shows it, so
  the editor never claims to watch ground that it doesn't.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

Point = tuple[int, int]

MAX_POINTS = 24         # more than this is tedious to adjust by hand
TARGET_OVERLAP = 0.95   # stop dropping corners below this overlap with the mask
MAX_GAP = 0.03          # surfaces closer than this (fraction of width) are joined
MIN_SHARE = 0.75        # a chosen surface with less than this inside the outline is reported
SLIVER = 12             # a strip thinner than this (pixels) left beside a cut goes with the cut


@dataclass
class Outline:
    points: list[Point]
    overlap: float              # intersection over union with the chosen floor, holes filled
    shares: list[float]         # per chosen surface, how much of it is inside the outline

    @property
    def missing(self) -> list[int]:
        """Positions of chosen surfaces that are not, or only partly, in the outline."""
        return [i for i, share in enumerate(self.shares) if share < MIN_SHARE]


def polygon_mask(points, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if len(points) >= 3:
        cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
    return mask.astype(bool)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def components(mask: np.ndarray) -> list[np.ndarray]:
    """Connected pieces, largest first."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [labels == i for i in order]


def share_inside(part: np.ndarray, area: np.ndarray) -> float:
    total = np.count_nonzero(part)
    return np.count_nonzero(part & area) / total if total else 0.0


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, -1)
    return out.astype(bool)


def fill_under_objects(floor: np.ndarray, objects: np.ndarray) -> np.ndarray:
    """Add the rows of each object that have floor directly to its left and right."""
    out = floor.copy()
    reach = max(3, floor.shape[1] // 100)  # masks rarely meet exactly
    n, labels, stats, _ = cv2.connectedComponentsWithStats(objects.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x0, y0, w, h, _area = stats[i]
        part = labels[y0:y0 + h, x0:x0 + w] == i
        for dy in range(h):
            xs = np.flatnonzero(part[dy])
            if not len(xs):
                continue
            left, right, row = x0 + xs[0], x0 + xs[-1], floor[y0 + dy]
            if row[max(0, left - reach):left].any() and row[right + 1:right + 1 + reach].any():
                out[y0 + dy, max(0, left - reach):right + 1 + reach] = True
    return out


def _smooth(mask: np.ndarray) -> np.ndarray:
    """Remove fringe and slivers, unless that would eat a genuinely narrow path."""
    size = max(3, mask.shape[1] // 100) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    return (opened if opened.sum() >= 0.9 * m.sum() else m).astype(bool)


def _join_near(mask: np.ndarray, max_gap: float) -> np.ndarray:
    """The largest piece, grown with strips to pieces within max_gap pixels."""
    main, *rest = components(mask)
    joined = True
    while joined and rest:
        joined = False
        # Distance from every pixel to the nearest pixel of `main`, and which one.
        dist, idx = cv2.distanceTransformWithLabels(
            (~main).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        for i, piece in enumerate(rest):
            d = np.where(piece, dist, np.inf)
            flat = int(d.argmin())
            if d.flat[flat] > max_gap:
                continue
            y, x = np.unravel_index(flat, d.shape)
            my, mx = np.argwhere(main & (idx == idx[y, x]))[0]
            strip = np.zeros(mask.shape, np.uint8)
            cv2.line(strip, (int(x), int(y)), (int(mx), int(my)), 1, max(3, int(max_gap / 2)))
            main = main | piece | strip.astype(bool)
            del rest[i]
            joined = True
            break
    return main


def _crosses_itself(pts: np.ndarray) -> bool:
    n = len(pts)

    def side(a, b, c) -> int:
        return int(np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))

    p = [tuple(map(int, q)) for q in pts]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # neighbours
            a, b, c, d = p[i], p[i + 1], p[j], p[(j + 1) % n]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return True
    return False


def simplify(mask: np.ndarray, max_points: int = MAX_POINTS, target: float = TARGET_OVERLAP,
             parts: Sequence[np.ndarray] = ()) -> tuple[list[Point], float]:
    """The fewest corners that still overlap a one-piece mask by `target`.

    Each of `parts` must keep MIN_SHARE inside as well: a narrow path beside a
    big lawn hardly changes the overlap, but the user chose it.

    If that can't be had within max_points, the closest outline that fits the
    limit. Same Douglas-Peucker step as supervision's approximate_polygon, but
    steered by the measured overlap instead of a point count.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], 0.0
    contour = max(contours, key=cv2.contourArea)
    best: tuple[list[Point], float] = ([], 0.0)
    best_rank = (0.0, 0.0)
    good: tuple[list[Point], float] | None = None
    eps, limit = 1.0, max(mask.shape) / 8
    while eps < limit:
        pts = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        eps *= 1.15
        if len(pts) < 3:
            break
        if len(pts) > max_points or _crosses_itself(pts):
            continue
        area = polygon_mask(pts, mask.shape)
        score = overlap(area, mask)
        worst = min([MIN_SHARE, *(share_inside(p, area) for p in parts)])
        found = ([(int(x), int(y)) for x, y in pts], score)
        if score >= target and worst >= MIN_SHARE and (good is None or len(pts) < len(good[0])):
            good = found
        if (worst, score) > best_rank:
            best, best_rank = found, (worst, score)
    if good or best[0]:
        return good or best
    # Too jagged for any outline within the limit: wrap it, and let the user trim.
    hull = cv2.convexHull(contour)
    eps = 1.0
    while len(hull) > max_points:
        hull, eps = cv2.approxPolyDP(hull, eps, True), eps * 1.5
    if len(hull) < 3:
        return [], 0.0
    pts = [(int(x), int(y)) for x, y in hull.reshape(-1, 2)]
    return pts, overlap(polygon_mask(pts, mask.shape), mask)


def outline_from_masks(masks: list[np.ndarray], objects: np.ndarray | None = None) -> Outline | None:
    """One editable outline around the chosen surfaces, or None if there's nothing to outline."""
    if not masks:
        return None
    chosen = np.logical_or.reduce(masks)
    if objects is not None:
        chosen = fill_under_objects(chosen, objects & ~chosen)
    union = _smooth(chosen)
    for m in masks:
        if share_inside(m, union) < 0.9:  # smoothed away, but the user clicked it
            union |= m
    if not union.any():
        return None
    main = fill_holes(_join_near(union, MAX_GAP * union.shape[1]))
    # Surfaces out of reach of the main piece can't be asked for.
    parts = [m for m in masks if share_inside(m, main) >= MIN_SHARE]
    points, _ = simplify(main, parts=parts)
    if len(points) < 3:
        return None
    area = polygon_mask(points, chosen.shape)
    # Measured against what was clicked, not the cleaned-up mask, so nothing dropped is hidden.
    return Outline(points, overlap(area, fill_holes(chosen)), [share_inside(m, area) for m in masks])


def _slivers(result: np.ndarray, area: np.ndarray, tool: np.ndarray, width: int) -> np.ndarray:
    """Strips of `result` thinner than `width`, squeezed between the cut and the area's old edge."""
    def padded(mask: np.ndarray) -> np.ndarray:  # beyond the picture counts as outside
        return cv2.copyMakeBorder(mask.astype(np.uint8), width, width, width, width, cv2.BORDER_CONSTANT, value=0)

    inner = (slice(width, -width), slice(width, -width))
    wide = cv2.morphologyEx(padded(result), cv2.MORPH_OPEN, np.ones((width, width), np.uint8))[inner] > 0
    to_outside = cv2.distanceTransform(padded(area), cv2.DIST_L2, 5)[inner]
    to_cut = cv2.distanceTransform((~tool).astype(np.uint8), cv2.DIST_L2, 5)
    thin = result & ~wide & (to_outside + to_cut <= width + 1)
    out = np.zeros(result.shape, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        # Where the cut crosses the edge there's always a thin tip; only strips are long.
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > 3 * width:
            out |= labels == i
    return out


def combine(points: list[Point], shape_points: list[Point], shape: tuple[int, int],
            keep: bool, sliver: int = SLIVER) -> tuple[list[Point], str]:
    """Cut `shape_points` out of the outline, or (keep=True) keep only what's inside it.

    A cut that stops just short of the area's edge means "up to the edge", so a
    strip thinner than `sliver` left there goes too: feet on it would count.
    Returns (new points, note for the user). The points come back unchanged,
    with the reason, if the result can't be one polygon without holes.
    """
    area, tool = polygon_mask(points, shape), polygon_mask(shape_points, shape)
    result = area & tool if keep else area & ~tool
    if not keep and not np.array_equal(result, area):
        result &= ~_slivers(result, area, tool, max(3, sliver))
    if not result.any():
        return points, "That would remove the whole area - nothing changed"
    if np.array_equal(result, area):
        return points, "That doesn't overlap the area - nothing changed"
    # Cutting leaves one-pixel slivers along shared edges; they aren't pieces.
    pieces = [p for p in components(result) if p.sum() >= 0.002 * result.sum()]
    main = pieces[0]
    hole = fill_holes(main) & tool & area
    if not keep and hole.sum() > 0.5 * (area & tool).sum():
        return points, "A cut has to reach the edge of the area - nothing changed"
    contours, _ = cv2.findContours(main.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    # About a pixel and a half: enough to undo the pixel staircase, not to move corners.
    # A finer step if that makes a narrow spot cross itself.
    for eps in (1.5, 1.0, 0.5, 0.0):
        new = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if not _crosses_itself(new):
            break
    if len(new) < 3:
        return points, "Too little would be left - nothing changed"
    note = "Kept only that part" if keep else "Cut away"
    if len(pieces) > 1:
        note += "; the area fell apart, so only the largest piece is kept"
    return [(int(x), int(y)) for x, y in new], note


def corner_at(points: list[Point], at: tuple[float, float], radius: float) -> int | None:
    """Index of the closest corner within radius, or None."""
    if not points:
        return None
    d = np.hypot(*(np.asarray(points, float) - at).T)
    i = int(d.argmin())
    return i if d[i] <= radius else None


def edge_at(points: list[Point], at: tuple[float, float], radius: float) -> int | None:
    """Where in the list to insert a corner for the closest edge within radius, or None."""
    if len(points) < 2:
        return None
    a = np.asarray(points, float)
    ab = np.roll(a, -1, axis=0) - a
    p = np.asarray(at, float)
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
    d = np.hypot(*(a + t[:, None] * ab - p).T)
    i = int(d.argmin())
    return i + 1 if d[i] <= radius else None
