"""What the area editor does with clicks and keys, without the window.

zone_tool.py owns the window and feeds events in; this holds the points and the
current mode, so it can be tested without a screen. Modes:

    DRAW     click corners one after another (the original editor)
    PICK     click the floor surfaces that were found, to choose them
    ADJUST   drag, add and delete corners
    CUT      draw a shape to cut out of the area
    KEEP     draw a shape; only the part of the area inside it stays

In ADJUST, clicking an edge adds a corner and right-clicking a corner deletes
it, the same gestures as Frigate's zone editor.

Points are full-frame pixels; `scale` maps them to the (smaller) display.
"""

from __future__ import annotations

import cv2
import numpy as np

from .floor_finder import FloorScan
from .polygon import Outline, Point, combine, corner_at, edge_at, outline_from_masks

DRAW, PICK, ADJUST, CUT, KEEP = "draw", "pick", "adjust", "cut", "keep"
GRAB_RADIUS = 12  # display pixels
ENTER = (13, 10)
ESC = 27

HELP = {
    DRAW: "L-click: add | U/R-click: undo | R: reset | F: find floor | E: adjust | S: save | Q/Esc: quit",
    PICK: "Click a surface: choose / unchoose | Enter: use these | Esc: back",
    ADJUST: "Drag: move corner | Click edge: add corner | R-click corner: delete | C: cut part away | "
            "K: keep only a part | U: undo | R: reset | F: find floor | E: draw corners | S: save | Q/Esc: quit",
    CUT: "Click around the part to REMOVE | U/R-click: undo | Enter: cut | Esc: back",
    KEEP: "Click around the part to KEEP | U/R-click: undo | Enter: keep only this | Esc: back",
}


class AreaEditor:
    def __init__(self, frame_wh: tuple[int, int], scale: float, points: list[Point], title: str,
                 message: str) -> None:
        self.w, self.h = frame_wh
        self.scale = scale
        self.points = points
        self.title = title          # e.g. "Editing 'yard' (ALARM area)"
        self.message = message
        self.mode = DRAW
        self.tool_points: list[Point] = []      # the shape being drawn in CUT / KEEP
        self.scan: FloorScan | None = None      # masks are display-sized
        self.chosen: list[int] = []
        self.outline: Outline | None = None     # in display pixels
        self._before_pick = DRAW
        self._history: list[list[Point]] = []
        self._dragging: int | None = None
        self._moved = False     # whether the drag has changed anything yet

    @property
    def help(self) -> str:
        return HELP[self.mode]

    def _to_frame(self, x: float, y: float) -> Point:
        return (max(0, min(int(round(x / self.scale)), self.w - 1)),
                max(0, min(int(round(y / self.scale)), self.h - 1)))

    def _to_edge(self, point: Point, radius: float) -> Point:
        """Snap a point within `radius` frame pixels of the frame's edge onto it."""
        def snap(v: int, last: int) -> int:
            return 0 if v <= radius else last if v >= last - radius else v

        return snap(point[0], self.w - 1), snap(point[1], self.h - 1)

    def _remember(self) -> None:
        self._history.append(list(self.points))

    # --- mouse ---------------------------------------------------------------
    def mouse(self, event: int, x: int, y: int, flags: int = 0) -> None:
        left, right = event == cv2.EVENT_LBUTTONDOWN, event == cv2.EVENT_RBUTTONDOWN
        if self.mode == ADJUST:
            self._mouse_adjust(event, x, y, flags)
        elif self.mode == PICK:
            if left:
                self._toggle_surface(x, y)
        else:
            target = self.points if self.mode == DRAW else self.tool_points
            if left:
                point = self._to_frame(x, y)
                if self.mode != DRAW:
                    # Clicks outside the picture never arrive, so "up to the edge" ends just inside it.
                    point = self._to_edge(point, GRAB_RADIUS / self.scale)
                target.append(point)
            elif right and target:
                target.pop()

    def _mouse_adjust(self, event: int, x: int, y: int, flags: int) -> None:
        at, radius = (x / self.scale, y / self.scale), GRAB_RADIUS / self.scale
        if event == cv2.EVENT_MOUSEMOVE and self._dragging is not None:
            if not flags & cv2.EVENT_FLAG_LBUTTON:
                self._dragging = None  # released outside the picture, where no event is sent
                return
            to = self._to_frame(x, y)
            if to != self.points[self._dragging]:
                if not self._moved:  # so a click that moves nothing doesn't use up an undo
                    self._remember()
                    self._moved = True
                self.points[self._dragging] = to
        elif event == cv2.EVENT_LBUTTONUP:
            self._dragging = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            corner = corner_at(self.points, at, radius)
            if corner is None:
                edge = edge_at(self.points, at, radius)
                if edge is None:
                    self.message = "Grab a corner to move it, or click on the outline to add one"
                    return
                self._remember()
                self.points.insert(edge, self._to_frame(x, y))
                corner = edge
                self._moved = True  # adding and then dragging it is one undo step
            else:
                self._moved = False
            self._dragging = corner
        elif event == cv2.EVENT_RBUTTONDOWN:
            corner = corner_at(self.points, at, radius)
            if corner is None:
                self.message = "Right-click on a corner to delete it"
            elif len(self.points) <= 3:
                self.message = "An area needs at least 3 corners"
            else:
                self._dragging = None
                self._remember()
                del self.points[corner]

    # --- keys ----------------------------------------------------------------
    def key(self, key: int) -> str | None:
        """Handle a key. Returns "quit", "save" or "find" when the window has to act."""
        if self.mode in (DRAW, ADJUST):
            if key in (ord("q"), ESC):
                return "quit"
            if key == ord("s"):
                return "save"
            if key == ord("f"):
                return "find"
            if key == ord("r"):
                self.points.clear()
                self._history.clear()
                self._dragging = None
                self.mode = DRAW
                self.message = f"{self.title} - reset"
            elif key == ord("e"):
                if self.mode == ADJUST:
                    self._dragging = None
                    self.mode, self.message = DRAW, f"{self.title} - clicks add corners at the end"
                elif len(self.points) < 3:
                    self.message = "Draw at least 3 points, or press F, before adjusting"
                else:
                    self._start_adjust(f"{self.title} - adjust the outline")
            elif key == ord("u"):
                if self.mode == DRAW:
                    if self.points:
                        self.points.pop()
                elif self._history:
                    self._dragging = None
                    self.points[:] = self._history.pop()
                    if len(self.points) < 3:  # back to before the floor was used
                        self.mode = DRAW
                else:
                    self.message = "Nothing to undo"
            elif key in (ord("c"), ord("k")) and self.mode == ADJUST:
                self._dragging = None
                self.tool_points = []
                self.mode = CUT if key == ord("c") else KEEP
                self.message = self.title
        elif key in (ord("q"), ESC):
            if self.mode == PICK:
                self.mode, self.message = self._before_pick, f"{self.title} - outline unchanged"
                self._clear_scan()
            else:
                self.mode, self.message = ADJUST, f"{self.title} - nothing changed"
        elif key in ENTER:
            self._use_surfaces() if self.mode == PICK else self._apply_tool()
        elif key == ord("u") and self.mode in (CUT, KEEP) and self.tool_points:
            self.tool_points.pop()
        elif key == ord("s"):
            self.message = "Press Enter to finish this step (or Esc to go back), then S to save"
        return None

    def _start_adjust(self, message: str) -> None:
        self._history.clear()
        self._dragging = None
        self.mode, self.message = ADJUST, message

    def _apply_tool(self) -> None:
        if len(self.tool_points) < 3:
            self.message = "Click at least 3 points around the part first"
            return
        new, self.message = combine(self.points, self.tool_points, (self.h, self.w), self.mode == KEEP,
                                    sliver=round(GRAB_RADIUS / self.scale))
        if new != self.points:
            self._remember()
            self.points[:] = new
        self.tool_points = []
        self.mode = ADJUST

    # --- floor surfaces ------------------------------------------------------
    def show_surfaces(self, scan: FloorScan) -> None:
        if not scan.surfaces:
            self.message = "No floor found - click the corners yourself instead"
            return
        if self.mode != PICK:
            self._before_pick = self.mode
        self._dragging = None
        self.scan, self.chosen, self.outline = scan, [], None
        self.mode = PICK
        self.message = f"Found {len(scan.surfaces)} surface(s). Names are a guess. Choose what to watch."

    def _clear_scan(self) -> None:
        self.scan, self.chosen, self.outline = None, [], None

    def _toggle_surface(self, x: int, y: int) -> None:
        assert self.scan is not None
        hit = next((i for i, s in enumerate(self.scan.surfaces)
                    if 0 <= y < s.mask.shape[0] and 0 <= x < s.mask.shape[1] and s.mask[y, x]), None)
        if hit is None:
            self.message = "No surface found there. Choose another, or Esc to draw by hand"
            return
        self.chosen.remove(hit) if hit in self.chosen else self.chosen.append(hit)
        self.outline = outline_from_masks(
            [self.scan.surfaces[i].mask for i in self.chosen], self.scan.objects)
        if self.outline is None:
            self.message = "Nothing chosen" if not self.chosen else "Too small to outline - choose more"
        elif self.outline.missing:
            self.message = (f"NOT all included: {self._missing_names()}. Only the yellow outline is used; "
                            "draw the rest as a second area (yardwatch-zone --area NAME)")
        else:
            self.message = (f"{len(self.outline.points)} corners, {self.outline.overlap:.0%} match. "
                            "Enter to use it, then trim")

    def missing(self) -> list[int]:
        """Chosen surfaces that the outline leaves out, at least in large part."""
        return [self.chosen[i] for i in self.outline.missing] if self.outline else []

    def _missing_names(self) -> str:
        assert self.scan is not None and self.outline is not None
        return ", ".join(f"{self.scan.surfaces[self.chosen[i]].label} ({self.outline.shares[i]:.0%} inside)"
                         for i in self.outline.missing)

    def _use_surfaces(self) -> None:
        if self.outline is None:
            self.message = "Click at least one surface first"
            return
        before = list(self.points)
        left_out = self._missing_names()
        # The last display pixel covers several frame pixels: go all the way to the edge.
        self.points[:] = [self._to_edge(self._to_frame(x, y), 1 / self.scale) if self.scale < 1
                          else self._to_frame(x, y) for x, y in self.outline.points]
        self._clear_scan()
        self._start_adjust(f"{self.title} - trim it to what you want watched, then S to save"
                           + (f". NOT all included: {left_out}" if left_out else ""))
        self._history.append(before)

    # --- drawing -------------------------------------------------------------
    def to_display(self, points: list[Point]) -> list[Point]:
        return [(int(x * self.scale), int(y * self.scale)) for x, y in points]


SURFACE_COLORS = [(255, 160, 60), (90, 200, 90), (200, 90, 220), (70, 140, 255),
                  (220, 220, 80), (150, 110, 255), (120, 220, 200), (190, 150, 110)]


def draw_surfaces(img: np.ndarray, editor: AreaEditor) -> np.ndarray:
    """Tint the found surfaces, the chosen ones strongly, with the outline they'd give."""
    scan = editor.scan
    if scan is None:
        return img
    tint, weight = img.copy(), np.zeros(img.shape[:2], np.float32)
    for i, s in enumerate(scan.surfaces):
        tint[s.mask] = SURFACE_COLORS[i % len(SURFACE_COLORS)]
        weight[s.mask] = 0.6 if i in editor.chosen else 0.3
    out = (img * (1 - weight[..., None]) + tint * weight[..., None]).astype(np.uint8)
    for i, s in enumerate(scan.surfaces):
        edges, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, edges, -1, SURFACE_COLORS[i % len(SURFACE_COLORS)], 1, cv2.LINE_AA)
    if editor.outline:
        cv2.polylines(out, [np.array(editor.outline.points, np.int32)], True, (0, 200, 255), 2, cv2.LINE_AA)
    missing = editor.missing()
    for i, s in enumerate(scan.surfaces):
        # The widest spot of the surface, so the name sits on it even if it's L-shaped.
        dist = cv2.distanceTransform(np.pad(s.mask, 1).astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        mark = "[NOT IN] " if i in missing else "[x] " if i in editor.chosen else ""
        text = mark + s.label
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        x = max(2, min(int(x) - tw // 2, img.shape[1] - tw - 4))
        cv2.rectangle(out, (x - 4, int(y) - th - 4), (x + tw + 4, int(y) + 6), (0, 0, 0), -1)
        cv2.putText(out, text, (x, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
