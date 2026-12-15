"""How tall somebody is, in metres, from the floor calibration.

Four floor corners of known size fix the camera's position, tilt and zoom, if
its lens is taken to be straight and centred (single-view metrology, the same
idea as camera calibration from a flat pattern). The zoom follows from the
rectangle's perspective. A rectangle seen almost straight from above, or far
away, has too little of it, so the calculation is repeated with the corners
moved a few pixels. If that changes the answer much, there is no answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .floor import FloorPlane

CLICK_ERROR = 0.004  # assumed error of each calibration corner, fraction of the frame height
MAX_ERROR_M = 0.10  # a less certain height is not used
MAX_DIFFERENCE_M = 0.20  # between two visits of one person
MIN_SAMPLES = 5
TRIALS = 30


@dataclass(frozen=True)
class Height:
    metres: float
    error: float  # one standard deviation


def differ(a: Height | None, b: Height | None) -> bool:
    """Whether two heights are too far apart to be sure that it is one person. Shoes, hats
    and a stoop change it by some centimetres. The errors don't widen the limit: a doubtful
    height must not make a match more certain."""
    return a is not None and b is not None and abs(a.metres - b.metres) > MAX_DIFFERENCE_M


def _camera(corners: np.ndarray, plane: FloorPlane) -> np.ndarray | None:
    """3 x 4 projection: floor metres and height above it -> picture, in frame
    heights from the centre."""
    w, length = plane.width_m, plane.length_m
    floor = np.array([[0, 0], [w, 0], [w, length], [0, length]], np.float32)
    seen = (corners - 0.5) * [plane.aspect, 1.0]
    g = cv2.getPerspectiveTransform(floor, seen.astype(np.float32))
    a, b = g[:, 0], g[:, 1]
    # Both floor axes are perpendicular and equally long; each gives 1 / zoom^2.
    left = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
    right = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    if left @ left < 1e-12:
        return None
    inverse = (left @ right) / (left @ left)
    if not 1 / 5.0**2 < inverse < 1 / 0.4**2:  # zoom of an ordinary lens, in frame heights
        return None
    zoom = np.diag([inverse**-0.5, inverse**-0.5, 1.0])
    r = np.linalg.inv(zoom) @ g
    scale = np.sign(r[2, 2] or 1.0) * 2 / (np.linalg.norm(r[:, 0]) + np.linalg.norm(r[:, 1]))
    r = r * scale
    up = np.cross(r[:, 0], r[:, 1])
    if (-np.c_[r[:, 0], r[:, 1], up].T @ r[:, 2])[2] < 0:  # the camera is above the floor
        up = -up
    return zoom @ np.c_[r[:, 0], r[:, 1], up, r[:, 2]]


def _heights(corners: np.ndarray, plane: FloorPlane, samples: np.ndarray) -> np.ndarray | None:
    p = _camera(corners, plane)
    if p is None:
        return None
    feet = (samples[:, :2] - 0.5) * [plane.aspect, 1.0]
    head = samples[:, 2] - 0.5
    floor = np.linalg.solve(p[:, [0, 1, 3]], np.c_[feet, np.ones(len(feet))].T)
    spot = p[:, [0, 1, 3]] @ (floor / floor[2])
    with np.errstate(all="ignore"):
        return (head * spot[2] - spot[1]) / (p[1, 2] - head * p[2, 2])


def measure(plane: FloorPlane | None, samples) -> Height | None:
    """`samples`: N x 3 of (x and y of the feet, y of the top of the head), all
    0..1 of the frame. None if the calibration or the samples don't support it."""
    samples = np.asarray(samples, float).reshape(-1, 3)
    if plane is None:
        return None
    samples = samples[~np.isnan(plane.project(samples[:, :2])[0][:, 0])]
    if len(samples) < MIN_SAMPLES:
        return None
    each = _heights(plane.corners, plane, samples)
    if each is None or not np.isfinite(each).all():
        return None
    # People bend and swing their arms up, but are mostly upright: the middle is robust.
    value = float(np.median(each))
    rng = np.random.default_rng(0)
    tries = []
    for _ in range(TRIALS):
        moved = plane.corners + rng.normal(0, CLICK_ERROR, (4, 2)) * [1 / plane.aspect, 1.0]
        other = _heights(moved, plane, samples)
        if other is None or not np.isfinite(other).all():
            return None
        tries.append(np.median(other))
    spread = 1.4826 * float(np.median(np.abs(each - value)))
    error = float(np.hypot(np.std(tries), spread / np.sqrt(len(each))))
    if error > MAX_ERROR_M or not 0.9 < value < 2.3:
        return None
    return Height(value, error)
