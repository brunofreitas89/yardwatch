import numpy as np
import pytest
import supervision as sv

from types import SimpleNamespace

from yardwatch.zone import AreaSet, PerimeterZone, to_normalized, to_pixels

FRAME_WH = (1000, 500)
# Rectangle x in [200, 800], y in [200, 450] in pixels of a 1000x500 frame.
ZONE_PX = [(200, 200), (800, 200), (800, 450), (200, 450)]


@pytest.fixture
def zone():
    return PerimeterZone(to_normalized(ZONE_PX, FRAME_WH))


def boxes(*xyxy):
    return sv.Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        class_id=np.zeros(len(xyxy), dtype=int),
        confidence=np.full(len(xyxy), 0.9, dtype=np.float32),
    )


def test_fully_inside(zone):
    assert zone.contains(boxes([400, 250, 460, 400]), FRAME_WH).tolist() == [True]


def test_fully_outside(zone):
    assert zone.contains(boxes([20, 20, 80, 150]), FRAME_WH).tolist() == [False]


def test_straddling_edge_feet_inside_counts(zone):
    # Head and torso above the zone's top edge (y=200), feet at y=300 inside.
    assert zone.contains(boxes([480, 50, 540, 300]), FRAME_WH).tolist() == [True]


def test_straddling_edge_feet_outside_does_not_count(zone):
    # Body overlaps the zone in the image, but feet (y=480) are below it:
    # someone walking past on the sidewalk in front of the yard.
    assert zone.contains(boxes([480, 260, 540, 480]), FRAME_WH).tolist() == [False]


def test_straddling_side_edge_uses_bottom_center(zone):
    # Box spans the left edge x=200; bottom-centre x=230 is inside.
    inside = boxes([160, 250, 300, 400])
    # Box spans the left edge; bottom-centre x=170 is outside.
    outside = boxes([100, 250, 240, 400])
    assert zone.contains(inside, FRAME_WH).tolist() == [True]
    assert zone.contains(outside, FRAME_WH).tolist() == [False]


def test_mixed_batch(zone):
    det = boxes([400, 250, 460, 400], [20, 20, 80, 150], [480, 260, 540, 480])
    assert zone.contains(det, FRAME_WH).tolist() == [True, False, False]


def test_box_beyond_polygon_extent_is_outside(zone):
    # Feet far right/bottom of the frame, beyond the polygon's bounding box.
    assert zone.contains(boxes([900, 300, 990, 499]), FRAME_WH).tolist() == [False]


def test_empty_detections(zone):
    assert zone.contains(sv.Detections.empty(), FRAME_WH).shape == (0,)


def test_zone_scales_with_resolution(zone):
    # Same normalized zone at double resolution: scaled box still inside.
    assert zone.contains(boxes([800, 500, 920, 800]), (2000, 1000)).tolist() == [True]


def test_normalized_roundtrip():
    back = to_pixels(to_normalized(ZONE_PX, FRAME_WH), FRAME_WH)
    assert back.tolist() == [list(p) for p in ZONE_PX]


def test_requires_three_points():
    with pytest.raises(ValueError):
        PerimeterZone([(0.1, 0.1), (0.5, 0.5)])


def _area(name, alarm, px):
    return SimpleNamespace(name=name, alarm=alarm, points=to_normalized(px, FRAME_WH))


def test_areaset_names_and_alarm_union():
    porch = _area("porch", False, [(200, 200), (400, 200), (400, 450), (200, 450)])
    yard = _area("yard", True, ZONE_PX)  # contains the porch
    street = _area("street", False, [(0, 460), (999, 460), (999, 499), (0, 499)])
    areas = AreaSet([porch, yard, street])
    det = boxes([250, 250, 300, 400], [600, 250, 660, 400], [480, 300, 540, 480], [20, 20, 80, 150])
    labels, in_alarm = areas.locate(det, FRAME_WH)
    # porch is listed first, so it wins where porch and yard overlap
    assert labels == ["porch", "yard", "street", None]
    # ...but the porch person is still inside the alarm area (yard)
    assert in_alarm.tolist() == [True, True, False, False]


def test_areaset_empty_detections():
    areas = AreaSet([_area("yard", True, ZONE_PX)])
    labels, in_alarm = areas.locate(sv.Detections.empty(), FRAME_WH)
    assert labels == [] and in_alarm.shape == (0,)
    assert areas.has_alarm_area
    assert not AreaSet([_area("p", False, ZONE_PX)]).has_alarm_area


@pytest.mark.parametrize("bottom", [718.0, 719.0, 719.6, 720.0])
def test_person_cut_off_by_the_bottom_of_the_frame_counts(bottom):
    # The detector clips boxes to the frame, so feet below the picture give y = height.
    zone = PerimeterZone([(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)])
    person = sv.Detections(xyxy=np.array([[600.0, 300.0, 700.0, bottom]]))
    assert zone.contains(person, (1280, 720)).tolist() == [True]
    assert person.xyxy[0, 3] == bottom  # the caller's boxes are left alone


def test_area_drawn_almost_to_the_bottom_reaches_it():
    cut_off = sv.Detections(xyxy=np.array([[600.0, 300.0, 700.0, 720.0]]))
    nearly = PerimeterZone([(0.0, 0.5), (1.0, 0.5), (1.0, 0.983), (0.0, 0.993)])
    assert nearly.contains(cut_off, (1280, 720)).tolist() == [True]
    assert nearly.polygon((1280, 720))[:, 1].max() == 719  # the preview shows the same
    # An area that deliberately stops higher up is left as drawn.
    higher = PerimeterZone([(0.0, 0.5), (1.0, 0.5), (1.0, 0.95), (0.0, 0.95)])
    assert higher.contains(cut_off, (1280, 720)).tolist() == [False]
