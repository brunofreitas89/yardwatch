"""Perimeter zone: normalized polygon -> supervision PolygonZone per frame size."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import supervision as sv


# Corners at least this far down the picture count as being on its bottom edge.
BOTTOM_EDGE = 0.98


def to_pixels(points_norm, frame_wh: tuple[int, int]) -> np.ndarray:
    w, h = frame_wh
    pts = np.asarray(points_norm, dtype=np.float64).reshape(-1, 2)
    px = np.round(pts * np.array([w - 1, h - 1])).astype(np.int64)
    return px


def to_normalized(points_px, frame_wh: tuple[int, int]) -> list[tuple[float, float]]:
    w, h = frame_wh
    return [(float(x) / (w - 1), float(y) / (h - 1)) for x, y in points_px]


class PerimeterZone:
    """Answers "which detected people are standing inside the zone?".

    Uses the BOTTOM_CENTER anchor (feet), so someone walking on the sidewalk
    whose body overlaps the zone in the image does not count.
    """

    def __init__(self, points_norm) -> None:
        if len(points_norm) < 3:
            raise ValueError(
                "Zone has fewer than 3 points. Run `uv run yardwatch-zone` to draw it."
            )
        # A click can't quite reach the edge of the picture, which would leave a thin
        # unwatched strip below an area drawn "to the bottom", right where the feet
        # of someone close to the camera end up.
        self.points_norm = [(x, 1.0 if y >= BOTTOM_EDGE else y) for x, y in points_norm]
        self._zones: dict[tuple[int, int], sv.PolygonZone] = {}

    def polygon(self, frame_wh: tuple[int, int]) -> np.ndarray:
        return self._zone(frame_wh).polygon

    def _zone(self, frame_wh: tuple[int, int]) -> sv.PolygonZone:
        zone = self._zones.get(frame_wh)
        if zone is None:
            zone = sv.PolygonZone(
                polygon=to_pixels(self.points_norm, frame_wh),
                triggering_anchors=(sv.Position.BOTTOM_CENTER,),
            )
            self._zones[frame_wh] = zone
        return zone

    def contains(self, detections: sv.Detections, frame_wh: tuple[int, int]) -> np.ndarray:
        """Boolean mask, one entry per detection: True if its feet are inside."""
        if len(detections) == 0:
            return np.zeros(0, dtype=bool)
        # Someone close to the camera is cut off by the frame, so their box ends on
        # its very edge (y = height), one pixel past the last row an area can cover.
        # Without this they'd count as outside an area drawn right up to the edge.
        w, h = frame_wh
        inside_frame = replace(
            detections, xyxy=np.clip(detections.xyxy, 0, [w - 1, h - 1, w - 1, h - 1])
        )
        return np.asarray(self._zone(frame_wh).trigger(inside_frame), dtype=bool)


class AreaSet:
    """Several named areas. Some sound the alarm; all show up in visit paths.

    For the path log each person is placed in the first listed area that
    contains their feet; for the alarm, any alarm area counts.
    """

    def __init__(self, areas) -> None:
        # `areas`: objects with .name, .alarm, .points (e.g. config.AreaConfig).
        self.names = [a.name for a in areas]
        self.alarm_flags = [bool(a.alarm) for a in areas]
        self._zones = [PerimeterZone(a.points) for a in areas]

    @property
    def has_alarm_area(self) -> bool:
        return any(self.alarm_flags)

    def polygons(self, frame_wh: tuple[int, int]) -> list[tuple[str, bool, np.ndarray]]:
        return [
            (name, alarm, zone.polygon(frame_wh))
            for name, alarm, zone in zip(self.names, self.alarm_flags, self._zones)
        ]

    def locate(
        self, detections: sv.Detections, frame_wh: tuple[int, int]
    ) -> tuple[list[str | None], np.ndarray]:
        """Per detection: name of the area its feet are in (or None), and
        whether it is inside any alarm area."""
        n = len(detections)
        labels: list[str | None] = [None] * n
        in_alarm = np.zeros(n, dtype=bool)
        if n == 0:
            return labels, in_alarm
        for name, alarm, zone in zip(self.names, self.alarm_flags, self._zones):
            inside = zone.contains(detections, frame_wh)
            for i in np.flatnonzero(inside):
                if labels[i] is None:
                    labels[i] = name
            if alarm:
                in_alarm |= inside
        return labels, in_alarm
