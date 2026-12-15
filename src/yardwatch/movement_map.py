"""Pictures and exports of where people walked.

    uv run yardwatch-map                                  today: paths + heatmap
    uv run yardwatch-map --date 2026-12-14 --days 7       a week ending on a day
    uv run yardwatch-map --export csv                     also save the raw tracks
    uv run yardwatch-map --include-tests                  with walk tests

Writes to movement/maps/ (or --out). If the camera moved during the period,
each camera view gets its own pictures. Works while yardwatch is running.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from .config import load_config
from .floor import split_gaps, smooth, total
from .report import _parse_day
from .tracks import DB_NAME, Track, TrackStore, View

HEAT_BLUR = 0.012  # fraction of the picture width, about half a person's width
MAX_LABELS = 15  # more names than this would only cover the picture


def background_image(view: View, override: Path | None = None) -> np.ndarray:
    path = override or view.background
    img = cv2.imread(str(path)) if path else None
    if img is None:
        if override:
            raise ValueError(f"can't read background picture {override}")
        w, h = view.frame_wh
        img = np.full((h, w, 3), 60, np.uint8)
    return img


def _lines(track: Track) -> list[np.ndarray]:
    """Smoothed stretches of a track, broken where the person's feet weren't seen."""
    t, xy = track.t[track.visible], track.xy[track.visible]
    return [smooth(t[s], xy[s]) for s in split_gaps(t)]


def _caption(img: np.ndarray, text: str) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
    cv2.putText(img, text, (8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def render_paths(background: np.ndarray, tracks: list[Track], caption: str) -> np.ndarray:
    img = cv2.addWeighted(background, 0.6, np.zeros_like(background), 0.4, 0)
    h, w = img.shape[:2]
    for i, track in enumerate(tracks):
        color = sv.ColorPalette.DEFAULT.by_idx(i).as_bgr()
        lines = [np.round(line * [w - 1, h - 1]).astype(np.int32) for line in _lines(track)]
        if not lines:
            continue
        cv2.polylines(img, lines, False, color, 2, cv2.LINE_AA)
        start, end = tuple(map(int, lines[0][0])), tuple(map(int, lines[-1][-1]))
        cv2.circle(img, start, 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, end, 7, color, 2, cv2.LINE_AA)
        if len(tracks) <= MAX_LABELS:
            distance = track.distance()
            label = f"{track.start:%H:%M} #{track.track_id}" + (
                f" {distance.describe()}" if distance.metres is not None else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x, y = max(min(start[0] + 8, w - tw - 4), 4), max(start[1] - 8, 40)
            cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + 4), (0, 0, 0), -1)
            cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    _caption(img, f"{caption}  (dot: start, ring: end)")
    return img


def heat(tracks: list[Track], frame_wh: tuple[int, int]) -> np.ndarray:
    """Seconds people spent around each pixel, as a float32 image."""
    w, h = frame_wh
    grid = np.zeros((h, w), np.float32)
    for track in tracks:
        t, xy = track.t[track.visible], track.xy[track.visible]
        for s in split_gaps(t):
            if s.stop - s.start < 2:
                continue
            px = np.round(xy[s] * [w - 1, h - 1]).astype(int)
            np.add.at(grid, (px[:, 1], px[:, 0]), np.gradient(t[s]).astype(np.float32))
    # sv.HeatMapAnnotator stamps discs; a blur of about a person's width is smoother.
    return cv2.GaussianBlur(grid, (0, 0), sigmaX=w * HEAT_BLUR)


def render_heatmap(background: np.ndarray, tracks: list[Track], caption: str) -> np.ndarray:
    h, w = background.shape[:2]
    img = background.copy()
    # supervision does the colours and blending. Its own accumulation counts
    # detections from live frames, so the stored seconds are put in directly.
    annotator = sv.HeatMapAnnotator(opacity=0.55, kernel_size=None)
    # Colours start at a third of what one quick walk across the picture (20 s)
    # leaves behind, and are logarithmic: otherwise one person standing around
    # for an hour would hide everybody who walked by.
    one_walk = (20 / w) / (w * HEAT_BLUR * np.sqrt(2 * np.pi))
    annotator.heat_mask = np.log(np.maximum(heat(tracks, (w, h)) / (one_walk / 3), 1)).astype(np.float32)
    img = annotator.annotate(img, sv.Detections.empty())
    _caption(img, f"{caption}  (blue: little time, red: most time, log scale)")
    return img


def export_tracks(path: Path, tracks: list[Track]) -> None:
    """One row per position (CSV), or one object per visit (JSON)."""
    def point(track: Track, i: int, metres: np.ndarray) -> dict:
        x_m, y_m = (None if math.isnan(v) else round(float(v), 3) for v in metres[i])
        return {
            "time": datetime.fromtimestamp(track.t[i]).astimezone().isoformat(timespec="milliseconds"),
            "x": float(track.xy[i, 0]), "y": float(track.xy[i, 1]), "feet_visible": bool(track.visible[i]),
            "x_m": x_m, "y_m": y_m,
        }

    with path.open("w", encoding="utf-8", newline="") as f:
        if path.suffix == ".json":
            out = []
            for track in tracks:
                distance, metres = track.distance(), track.metres()
                out.append({
                    "visit": track.visit_id, "track": track.track_id, "view": track.view.id, "test": track.test,
                    "start": track.start.isoformat(timespec="seconds"), "end": track.end.isoformat(timespec="seconds"),
                    "distance_m": None if distance.metres is None else round(distance.metres, 2),
                    "distance_status": distance.status, "distance_partial": distance.partial,
                    "position_confirmed": track.confirmed,
                    "points": [point(track, i, metres) for i in range(len(track.t))],
                })
            json.dump(out, f, indent=1)
            return
        writer = csv.DictWriter(f, ["visit", "view", "test", "time", "x", "y", "feet_visible", "x_m", "y_m",
                                    "position_confirmed"])
        writer.writeheader()
        for track in tracks:
            metres = track.metres()
            for i in range(len(track.t)):
                writer.writerow({"visit": track.visit_id, "view": track.view.id, "test": track.test,
                                 **point(track, i, metres), "position_confirmed": track.confirmed})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yardwatch-map", description="Pictures of where people walked")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--date", default="today", help="YYYY-MM-DD, 'today' or 'yesterday' (last day of the range)")
    p.add_argument("--days", type=int, default=1, help="number of days ending at --date")
    p.add_argument("--export", choices=["csv", "json"], help="also write the raw tracks to a file")
    p.add_argument("--include-tests", action="store_true", help="include walk-test visits")
    p.add_argument("--background", type=Path, help="draw on this picture instead of the saved one")
    p.add_argument("--out", type=Path, help="folder to write to (default: movement/maps)")
    args = p.parse_args(argv)
    try:
        last = _parse_day(args.date)
    except ValueError:
        print(f"Bad --date: {args.date}", file=sys.stderr)
        return 2
    first = last - timedelta(days=max(1, args.days) - 1)

    cfg = load_config(args.config)
    period = f"{first:%Y-%m-%d}" + (f"_to_{last:%Y-%m-%d}" if first != last else "")
    try:
        with TrackStore(cfg.movement.folder) as store:
            tracks = store.tracks(first, last, include_test=args.include_tests)
        if not tracks:
            print(f"No movement recorded for {period.replace('_', ' ')}.")
            return 0
        out = args.out or cfg.movement.folder / "maps"
        out.mkdir(parents=True, exist_ok=True)
        # Visits that may have been in another camera position get pictures of their own.
        groups = sorted({(t.view.id, not t.confirmed) for t in tracks})
        for view_id, doubtful in groups:
            mine = [t for t in tracks if (t.view.id, not t.confirmed) == (view_id, doubtful)]
            view = mine[0].view
            background = background_image(view, args.background)
            walked = total([t.distance() for t in mine])
            visits = f"{len(mine)} {'unconfirmed ' if doubtful else ''}visit{'s' if len(mine) != 1 else ''}"
            caption = f"{period.replace('_', ' ')}  {visits}"
            if view.plane:
                caption += f", {walked.describe()} walked"
            print(f"View {view.id} ({view.source}): {visits}, distance walked: {walked.describe()}"
                  + ("" if view.plane else " (run yardwatch-calibrate to measure it)"))
            if doubtful:
                print("  It isn't certain (yet) that the camera was in this position. "
                      "See 'If the camera moves' in the README.")
            for kind, render in (("paths", render_paths), ("heatmap", render_heatmap)):
                path = out / f"{kind}-{period}-view{view.id}{'-unconfirmed' if doubtful else ''}.png"
                if not cv2.imwrite(str(path), render(background, mine, caption)):
                    raise OSError(f"could not write {path}")
                print(f"  wrote {path}")
        if args.export:
            path = out / f"tracks-{period}.{args.export}"
            export_tracks(path, tracks)
            print(f"  wrote {path}")
    except FileNotFoundError as e:
        print(str(e).capitalize())
        return 0
    except sqlite3.Error as e:
        print(f"Error: can't read {cfg.movement.folder / DB_NAME}: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
