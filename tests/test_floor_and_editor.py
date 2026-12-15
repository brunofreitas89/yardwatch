"""Floor detection in the area editor: geometry, class map -> surfaces, editor modes, and the
window loop with a fake model. No GUI, no download."""

import hashlib
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yardwatch import floor_finder, zone_tool
from yardwatch.area_editor import ADJUST, CUT, DRAW, KEEP, PICK, AreaEditor
from yardwatch.config import load_config
from yardwatch.floor_finder import FloorScan, Surface, surfaces_from_classes
from yardwatch.polygon import (MAX_POINTS, _crosses_itself, combine, corner_at, edge_at, fill_under_objects, outline_from_masks,
                               overlap, polygon_mask, simplify)

from conftest import make_user_config

SHAPE = (360, 640)
DOWN, UP, MOVE, RIGHT = (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP, cv2.EVENT_MOUSEMOVE, cv2.EVENT_RBUTTONDOWN)
HELD = cv2.EVENT_FLAG_LBUTTON
ENTER, ESC = 13, 27


def box(x0, y0, x1, y1):
    m = np.zeros(SHAPE, bool)
    m[y0:y1, x0:x1] = True
    return m


# --- geometry ---------------------------------------------------------------

def test_ragged_mask_becomes_a_small_close_outline():
    rng = np.random.default_rng(0)
    mask = np.zeros(SHAPE, bool)
    for x in range(40, 600):  # a wavy, noisy top edge: hundreds of contour points
        mask[int(150 + 30 * np.sin(x / 60) + rng.integers(-3, 4)):350, x] = True
    out = outline_from_masks([mask])
    assert 4 <= len(out.points) <= MAX_POINTS
    assert out.overlap >= 0.95
    assert overlap(polygon_mask(out.points, SHAPE), mask) >= 0.94
    assert not out.missing


def test_simplify_respects_the_limit_even_when_the_target_is_out_of_reach():
    comb = box(20, 300, 620, 340)
    for x in range(20, 620, 30):
        comb |= box(x, 60, x + 15, 340)
    points, score = simplify(comb, max_points=12)
    assert 3 <= len(points) <= 12
    assert 0 < score < 0.95


def test_holes_are_filled():
    out = outline_from_masks([box(50, 100, 600, 350) & ~box(250, 180, 350, 250)])
    assert polygon_mask(out.points, SHAPE)[215, 300]


def test_parked_car_is_filled_only_where_floor_is_on_both_sides():
    ground = box(0, 200, 640, 360)
    car = box(250, 120, 400, 260)   # its roof sticks up above the far edge of the floor
    filled = fill_under_objects(ground & ~car, car)
    assert filled[230, 320]         # where the car stands
    assert not filled[150, 320]     # its roof: feet seen here are further away, behind the car


def test_object_at_the_side_of_the_floor_is_not_filled():
    ground, sofa = box(0, 200, 400, 360), box(400, 200, 500, 360)
    assert not fill_under_objects(ground, sofa)[300, 450]


def test_surfaces_a_small_gap_apart_are_joined():
    out = outline_from_masks([box(50, 200, 300, 350), box(312, 200, 600, 350)])
    inside = polygon_mask(out.points, SHAPE)
    assert inside[300, 100] and inside[300, 500] and not out.missing


def test_surfaces_far_apart_keep_the_largest_and_report_the_rest():
    out = outline_from_masks([box(20, 200, 120, 350), box(300, 200, 600, 350)])
    inside = polygon_mask(out.points, SHAPE)
    assert inside[300, 500] and not inside[300, 60] and not inside[300, 200]
    assert out.missing == [0] and out.shares[0] == 0 and out.shares[1] > 0.95
    assert out.overlap < 0.8        # measured against everything that was clicked


def test_a_tiny_surface_out_of_reach_is_reported():
    assert outline_from_masks([box(300, 200, 600, 350), box(20, 300, 45, 320)]).missing == [1]


@pytest.mark.parametrize("thick", [4, 11, 25])
def test_a_narrow_path_beside_a_big_lawn_is_kept(thick):
    lawn, path = box(0, 100, 400, 360), box(400, 200, 640, 200 + thick)
    out = outline_from_masks([lawn, path])
    assert not out.missing and overlap(polygon_mask(out.points, SHAPE) & path, path) >= 0.75


def test_smoothing_removes_fringe():
    grass = box(50, 200, 600, 350)
    for x in range(60, 600, 20):
        grass |= box(x, 150, x + 2, 201)     # blades
    out = outline_from_masks([grass])
    assert len(out.points) <= 6 and not polygon_mask(out.points, SHAPE)[:190].any()


def scribble(seed):
    """Crossing strokes: nearly touching edges that are easy to simplify wrongly."""
    rng = np.random.default_rng(seed)
    thick, n = int(rng.integers(3, 30)), int(rng.integers(5, 20))
    strokes = rng.integers([20, 20], [620, 340], (n, 2)).astype(np.int32)
    mask = np.zeros(SHAPE, np.uint8)
    cv2.polylines(mask, [strokes], False, 1, thick)
    return mask.astype(bool)


def test_outline_never_crosses_itself():
    assert _crosses_itself(np.array([(0, 0), (10, 10), (10, 0), (0, 10)]))
    assert not _crosses_itself(np.array([(0, 0), (10, 0), (10, 10), (0, 10)]))
    points, _ = simplify(scribble(247))  # a plain simplification of this one does cross
    assert len(points) >= 3 and not _crosses_itself(np.array(points))


def test_nothing_chosen_gives_no_outline():
    assert outline_from_masks([]) is None
    assert outline_from_masks([np.zeros(SHAPE, bool)]) is None


SQUARE = [(100, 100), (500, 100), (500, 300), (100, 300)]


def test_cut_keeps_untouched_corners_where_they_were():
    new, note = combine(SQUARE, [(400, 50), (600, 50), (600, 350), (400, 350)], SHAPE, keep=False)
    assert note.startswith("Cut")
    assert (100, 100) in new and (100, 300) in new and len(new) == 4
    assert max(x for x, _ in new) in (399, 400)


def test_keep_only_a_part():
    new, _ = combine(SQUARE, [(50, 50), (200, 50), (200, 350), (50, 350)], SHAPE, keep=True)
    inside = polygon_mask(new, SHAPE)
    assert inside[200, 150] and not inside[200, 300]


def test_cut_through_the_middle_keeps_the_largest_piece_and_says_so():
    new, note = combine(SQUARE, [(200, 50), (240, 50), (240, 350), (200, 350)], SHAPE, keep=False)
    inside = polygon_mask(new, SHAPE)
    assert inside[200, 400] and not inside[200, 150]
    assert "largest" in note


@pytest.mark.parametrize("tool, keep, why", [
    ([(200, 150), (300, 150), (300, 250)], False, "edge"),          # would be a hole
    ([(10, 10), (50, 10), (50, 50)], False, "overlap"),             # misses the area
    ([(0, 0), (639, 0), (639, 359), (0, 359)], False, "whole"),     # removes everything
    ([(10, 10), (50, 10), (50, 50)], True, "whole"),
])
def test_impossible_cuts_change_nothing(tool, keep, why):
    new, note = combine(SQUARE, tool, SHAPE, keep)
    assert new == SQUARE and why in note


def test_cut_just_short_of_the_edge_leaves_no_strip():
    # Stops 5 px short of the right and bottom edges of the area.
    new, _ = combine(SQUARE, [(300, 50), (495, 50), (495, 295), (300, 295)], SHAPE, keep=False)
    assert not polygon_mask(new, SHAPE)[:, 305:].any() and len(new) == 4


def test_cut_leaves_a_wide_strip_alone():
    new, _ = combine(SQUARE, [(300, 50), (470, 50), (470, 270), (300, 270)], SHAPE, keep=False)
    inside = polygon_mask(new, SHAPE)
    assert inside[200, 485] and inside[285, 400]


def test_cut_does_not_touch_what_was_already_narrow():
    area = [(100, 100), (300, 100), (300, 200), (500, 200), (500, 206), (300, 206), (300, 300), (100, 300)]
    new, _ = combine(area, [(50, 50), (150, 50), (150, 350), (50, 350)], SHAPE, keep=False)
    assert polygon_mask(new, SHAPE)[203, 450]


def test_finding_corners_and_edges():
    assert corner_at(SQUARE, (505, 104), 12) == 1
    assert corner_at(SQUARE, (300, 200), 12) is None
    assert edge_at(SQUARE, (300, 104), 12) == 1
    assert edge_at(SQUARE, (103, 200), 12) == 4  # the closing edge
    assert edge_at(SQUARE, (300, 200), 12) is None


# --- class map -> surfaces --------------------------------------------------

NAMES = {0: "wall", 3: "floor", 6: "road", 9: "grass", 11: "sidewalk", 13: "earth", 20: "car", 29: "field"}


def test_surfaces_are_named_split_and_cleaned():
    cm = np.zeros(SHAPE, np.uint8)
    cm[200:, :300] = 6
    cm[200:, 300:] = 9
    cm[200:, 500:] = 29              # "field" is lawn too: same surface as the grass
    cm[300:310, 100:110] = 13        # a speck inside the road joins it
    cm[100:105, 600:605] = 3         # an isolated speck is dropped
    cm[250:290, 200:260] = 20
    scan = surfaces_from_classes(cm, NAMES)
    assert [s.label for s in scan.surfaces] == ["lawn", "driveway/road"]
    road = scan.surfaces[1].mask
    assert road[305, 105] and not road[270, 230]
    assert scan.objects[270, 230] and scan.objects.sum() == 40 * 60
    assert not (scan.surfaces[0].mask & road).any()


def test_no_ground_gives_no_surfaces():
    assert surfaces_from_classes(np.zeros(SHAPE, np.uint8), NAMES).surfaces == []


def test_ground_names_exist_in_the_models_dataset():
    from pathlib import Path

    import ultralytics
    import yaml
    data = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "ade20k.yaml"
    known = set(yaml.safe_load(data.read_text(encoding="utf-8"))["names"].values())
    assert set(floor_finder.GROUND) | floor_finder.OBJECTS <= known


def test_bad_download_leaves_no_file(tmp_path, monkeypatch):
    fake = tmp_path / "server.bin"
    fake.write_bytes(b"not the model")
    monkeypatch.setattr(floor_finder, "MODEL_URL", fake.as_uri())
    with pytest.raises(RuntimeError, match="hash"):
        floor_finder.ensure_weights(tmp_path / "models")
    assert not (tmp_path / "models" / floor_finder.MODEL_NAME).exists()


def test_damaged_model_file_is_replaced(tmp_path, monkeypatch):
    good = tmp_path / "server.bin"
    good.write_bytes(b"the model")
    monkeypatch.setattr(floor_finder, "MODEL_URL", good.as_uri())
    monkeypatch.setattr(floor_finder, "MODEL_SHA256", hashlib.sha256(b"the model").hexdigest())
    (tmp_path / "models").mkdir()
    path = tmp_path / "models" / floor_finder.MODEL_NAME
    path.write_bytes(b"half of th")
    assert floor_finder.ensure_weights(tmp_path / "models").read_bytes() == b"the model"
    good.unlink()                       # a good file is used as it is, without the network
    assert floor_finder.ensure_weights(tmp_path / "models") == path


@pytest.fixture
def fake_yolo(monkeypatch):
    import torch
    import ultralytics
    calls = []

    class Fake:
        def __init__(self, path):
            calls.append(path)

        def predict(self, frame, **kw):
            calls.append((frame.shape, kw["device"]))
            cm = torch.zeros(frame.shape[:2], dtype=torch.uint8)
            cm[200:] = 9
            return [SimpleNamespace(semantic_mask=SimpleNamespace(data=cm), names=NAMES)]

    monkeypatch.setattr(ultralytics, "YOLO", Fake)
    monkeypatch.setattr(floor_finder, "ensure_weights", lambda folder: folder / "m.pt")
    return calls


def test_find_floor_returns_what_the_model_saw(fake_yolo, tmp_path):
    result = floor_finder.find_floor(np.zeros((*SHAPE, 3), np.uint8), tmp_path, "cpu")
    assert [s.label for s in result.surfaces] == ["lawn"]
    assert result.surfaces[0].mask[300, 300] and not result.surfaces[0].mask[100, 300]
    assert fake_yolo == [str(tmp_path / "m.pt"), ((*SHAPE, 3), "cpu")]


def test_find_floor_cancelled_during_download_never_loads_the_model(fake_yolo, tmp_path):
    with pytest.raises(InterruptedError):
        floor_finder.find_floor(np.zeros((*SHAPE, 3), np.uint8), tmp_path, "cpu", lambda: True)
    assert fake_yolo == []


# --- editor modes -----------------------------------------------------------

def scan(*masks, objects=None):
    return FloorScan([Surface("lawn", m) for m in masks], np.zeros(SHAPE, bool) if objects is None else objects)


@pytest.fixture
def editor():
    return AreaEditor((640, 360), 1.0, [], "Editing 'yard'", "")


def click(ed, *points, event=DOWN):
    for x, y in points:
        ed.mouse(event, x, y)
        if event == DOWN:
            ed.mouse(UP, x, y)


def test_drawing_by_hand_is_unchanged(editor):
    click(editor, (100, 100), (101, 101), (300, 100), (300, 300))  # a click near a corner still adds one
    assert editor.points == [(100, 100), (101, 101), (300, 100), (300, 300)]
    click(editor, (0, 0), event=RIGHT)
    editor.key(ord("u"))
    assert editor.points == [(100, 100), (101, 101)]
    editor.mouse(MOVE, 50, 50)
    assert editor.points == [(100, 100), (101, 101)]
    editor.key(ord("r"))
    assert editor.points == [] and editor.mode == DRAW
    assert editor.key(ord("s")) == "save"
    assert editor.key(ord("q")) == editor.key(ESC) == "quit"
    assert editor.key(255) is None


def test_pick_then_accept_then_undo_restores_the_old_outline(editor):
    editor.points[:] = SQUARE
    editor.show_surfaces(scan(box(20, 200, 620, 350)))
    click(editor, (300, 50))
    assert "No surface" in editor.message
    editor.key(ENTER)
    assert editor.mode == PICK          # nothing chosen yet
    click(editor, (300, 300))
    assert editor.outline is not None
    click(editor, (300, 300))           # a second click takes it back
    assert editor.outline is None
    click(editor, (300, 300))
    editor.key(ENTER)
    assert editor.mode == ADJUST and polygon_mask(editor.points, SHAPE)[300, 300]
    editor.key(ord("u"))
    assert editor.points == SQUARE


def test_leaving_pick_changes_nothing(editor):
    editor.points[:] = SQUARE
    editor.show_surfaces(scan(box(20, 200, 620, 350)))
    click(editor, (300, 300))
    assert editor.key(ESC) is None
    assert editor.points == SQUARE and editor.mode == DRAW


def test_surfaces_that_dont_touch_are_reported(editor):
    editor.show_surfaces(scan(box(20, 200, 120, 350), box(300, 200, 600, 350)))
    click(editor, (60, 300), (500, 300))
    assert "NOT all included: lawn (0% inside)" in editor.message and editor.missing() == [0]
    editor.key(ENTER)
    assert "NOT all included: lawn" in editor.message


def test_no_floor_stays_in_drawing(editor):
    editor.show_surfaces(scan())
    assert editor.mode == DRAW and "No floor" in editor.message


def test_adjusting_corners(editor):
    editor.points[:] = SQUARE
    editor.key(ord("e"))
    editor.mouse(DOWN, 104, 97)                         # drag a corner
    editor.mouse(MOVE, 80, 90, HELD)
    editor.mouse(MOVE, -5, 70, HELD)                    # clamped to the frame
    editor.mouse(UP, -5, 70)
    editor.mouse(MOVE, 300, 300)                        # released: no longer moves
    assert editor.points[0] == (0, 70)
    click(editor, (500, 200))                           # add on an edge
    assert editor.points[2] == (500, 200) and len(editor.points) == 5
    click(editor, (300, 200))                           # inside: nothing
    assert len(editor.points) == 5
    click(editor, (500, 200), event=RIGHT)              # delete
    assert editor.points == [(0, 70)] + SQUARE[1:]
    for _ in range(3):
        editor.key(ord("u"))
    assert editor.points == SQUARE
    click(editor, (100, 100), (500, 100), event=RIGHT)
    assert len(editor.points) == 3                      # never below a triangle


def test_corner_released_outside_the_picture_stays_put(editor):
    editor.points[:] = SQUARE
    editor.key(ord("e"))
    editor.mouse(DOWN, 500, 300)
    editor.mouse(MOVE, 630, 350, HELD)                  # then released outside: no event for that
    editor.mouse(MOVE, 300, 150)
    editor.mouse(MOVE, 310, 150, HELD)                  # a later press elsewhere doesn't pick it up
    assert editor.points[2] == (630, 350)


def test_clicking_a_corner_without_moving_it_costs_no_undo(editor):
    editor.points[:] = SQUARE
    editor.key(ord("e"))
    click(editor, (300, 100))                           # a new corner
    click(editor, (500, 300), (100, 300))               # idle clicks on corners
    editor.mouse(MOVE, 100, 300, HELD)
    editor.key(ord("u"))
    assert editor.points == SQUARE


def test_cut_points_near_the_frame_edge_snap_to_it_but_drawn_ones_dont():
    ed = AreaEditor((1920, 1080), 2 / 3, [(0, 540), (1919, 540), (1919, 1079), (0, 1079)], "t", "")
    ed.key(ord("e"))
    ed.key(ord("c"))
    click(ed, (900, 200), (1272, 200), (1272, 712), (900, 712))
    assert ed.tool_points == [(1350, 300), (1919, 300), (1919, 1079), (1350, 1079)]
    ed.key(ENTER)
    assert not polygon_mask(ed.points, (1080, 1920))[:, 1355:].any()
    ed.key(ord("r"))
    click(ed, (4, 4))
    assert ed.points == [(6, 6)]


def test_cut_and_keep_modes(editor):
    editor.points[:] = SQUARE
    editor.key(ord("c"))
    assert editor.mode == DRAW                          # only while adjusting
    editor.key(ord("e"))
    editor.key(ord("c"))
    assert editor.mode == CUT
    assert editor.key(ord("s")) is None                 # can't save half-way through a cut
    click(editor, (400, 50), (600, 50), (600, 350), (400, 350), (10, 10))
    editor.key(ord("u"))
    editor.key(ENTER)
    assert editor.mode == ADJUST and max(x for x, _ in editor.points) <= 400
    editor.key(ord("k"))
    assert editor.mode == KEEP
    click(editor, (50, 50), (200, 50), (200, 350), (50, 350))
    editor.key(ENTER)
    assert max(x for x, _ in editor.points) <= 201
    editor.key(ord("k"))
    assert editor.key(ESC) is None and editor.mode == ADJUST
    editor.key(ord("u"))
    editor.key(ord("u"))
    assert editor.points == SQUARE


def test_points_map_back_to_the_full_frame():
    ed = AreaEditor((1920, 1080), 1 / 3, [], "t", "")
    ed.show_surfaces(scan(box(0, 180, 640, 360)))
    click(ed, (300, 300))
    ed.key(ENTER)
    xs, ys = zip(*ed.points)
    assert max(xs) == 1919 and 535 <= min(ys) <= 545 and max(ys) == 1079


# --- the window loop --------------------------------------------------------

@pytest.fixture
def window(tmp_path, monkeypatch):
    cfg_path = make_user_config(tmp_path / "config.yaml")
    steps, mouse, shown = [], {}, []
    for name in ("namedWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda _n, img: shown.append(img))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _n, cb: mouse.__setitem__("cb", cb))
    idle = {"n": 0}

    def wait_key(ms):
        # 50 ms is the poll of the "finding the floor" wait; scripts act on the editor itself.
        if ms == 50 and not (steps and steps[0] == "esc-wait"):
            return -1
        while steps:
            step = steps.pop(0)
            if step == "esc-wait":
                return ESC
            if isinstance(step, tuple):
                mouse["cb"](DOWN, *step, 0, None)
                mouse["cb"](UP, *step, 0, None)
                continue
            return step
        idle["n"] += 1
        assert idle["n"] < 200, "scripted keys ran out"
        return -1

    monkeypatch.setattr(cv2, "waitKey", wait_key)

    def run(*script, size=SHAPE):
        steps.extend(script)
        return zone_tool.edit_area(cfg_path, np.full((*size, 3), 90, np.uint8), "yard", True,
                                   tmp_path / "ref.jpg", start_empty=True)

    run.mouse = mouse
    return cfg_path, run, shown


def test_find_choose_cut_and_save(window, monkeypatch):
    cfg_path, run, _ = window
    seen = {}

    def fake(frame, folder, device, cancelled):
        seen.update(folder=folder, thread=threading.current_thread().name)
        return scan(box(0, 200, 640, 360))

    monkeypatch.setattr(zone_tool, "find_floor", fake)
    assert run(ord("f"), (300, 300), ENTER, ord("c"), (400, 100), (639, 100), (639, 359), (400, 359), ENTER,
               ord("s")) is True
    area = load_config(cfg_path).areas[0]
    assert area.name == "yard" and area.alarm is True
    assert max(x for x, _ in area.points) == pytest.approx(400 / 639, abs=0.01)
    assert min(y for _, y in area.points) == pytest.approx(200 / 359, abs=0.01)
    assert seen["folder"] == cfg_path.resolve().parent / "models" and seen["thread"] == "floor-model"


def test_wide_frame_is_scanned_and_shown_at_display_size(window, monkeypatch):
    cfg_path, run, shown = window
    got = []

    def fake(frame, *_a):
        got.append(frame.shape)
        mask = np.zeros(frame.shape[:2], bool)
        mask[400:, 300:900] = True
        return FloorScan([Surface("lawn", mask)], np.zeros_like(mask))

    monkeypatch.setattr(zone_tool, "find_floor", fake)
    assert run(ord("f"), (600, 600), ENTER, -1, ord("s"), size=(1080, 1920)) is True
    assert got == [(720, 1280, 3)]
    xs, ys = zip(*load_config(cfg_path).areas[0].points)
    assert (min(xs), max(xs), min(ys)) == pytest.approx((300 / 1280, 900 / 1280, 400 / 720), abs=0.005)
    # The corner dots are where the surface is on the (smaller) picture.
    assert shown[-1].shape == (720, 1280, 3)
    b, g, red = (int(v) for v in shown[-1][400, 300])
    assert red > 200 and g < 80 and b < 80


def test_clicks_while_the_model_runs_are_ignored(window, monkeypatch):
    cfg_path, run, _ = window
    clicked = threading.Event()

    def fake(*_a):
        assert clicked.wait(5)
        return scan()

    monkeypatch.setattr(zone_tool, "find_floor", fake)
    scripted = cv2.waitKey

    def wait_key(ms):
        if ms == 50 and not clicked.is_set():
            run.mouse["cb"](DOWN, 20, 20, 0, None)
            clicked.set()
        return scripted(ms)

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    assert run(ord("f"), (100, 300), (500, 300), (500, 200), ord("s")) is True
    assert len(load_config(cfg_path).areas[0].points) == 3


def test_window_passes_the_button_state_on(window, monkeypatch):
    cfg_path, run, _ = window

    class Drag:  # acts when the script reaches it
        def __init__(self, *events):
            self.events = events

    def wait_key(ms, script=[(100, 300), (500, 300), (500, 200), ord("e"),
                             Drag((DOWN, 500, 200, HELD), (MOVE, 400, 100, HELD), (MOVE, 50, 50, 0)), ord("s")]):
        while script:
            step = script.pop(0)
            if isinstance(step, Drag):
                for e, x, y, flags in step.events:
                    run.mouse["cb"](e, x, y, flags, None)
            elif isinstance(step, tuple):
                run.mouse["cb"](DOWN, *step, HELD, None)
            else:
                return step
        return -1

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    assert run() is True
    assert load_config(cfg_path).areas[0].points[2] == pytest.approx((400 / 639, 100 / 359), abs=0.001)


@pytest.mark.parametrize("failure", [OSError("offline"), None])
def test_manual_drawing_works_when_the_model_fails_or_finds_nothing(window, monkeypatch, failure):
    cfg_path, run, _ = window

    def fake(*_a):
        if failure:
            raise failure
        return scan()

    monkeypatch.setattr(zone_tool, "find_floor", fake)
    assert run((100, 300), ord("f"), (500, 300), (500, 200), ord("s")) is True
    assert len(load_config(cfg_path).areas[0].points) == 3


def test_waiting_can_be_cancelled(window, monkeypatch):
    cfg_path, run, shown = window
    release, told = threading.Event(), []

    def hangs(_frame, _folder, _device, cancelled):
        release.wait(5)
        told.append(cancelled())
        raise InterruptedError

    monkeypatch.setattr(zone_tool, "find_floor", hangs)
    before = cfg_path.read_text()
    assert run(ord("f"), "esc-wait", ord("q")) is False
    release.set()
    for t in threading.enumerate():
        if t.name == "floor-model":
            t.join(5)
    assert told == [True] and cfg_path.read_text() == before


@pytest.mark.parametrize("width", [640, 1280])
def test_help_fits_the_window(width):
    from yardwatch.area_editor import HELP
    for text in HELP.values():
        rows = zone_tool.wrap(text, width - 18, " | ")
        assert " | ".join(rows) == text
        assert all(cv2.getTextSize(r, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] <= width - 18 for r in rows)
