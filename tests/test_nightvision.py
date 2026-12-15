"""Night vision: dark/bright switching, and that the camera's own frames stay untouched."""

import logging
import threading

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from yardwatch import check, nightvision
from yardwatch.config import NightVisionConfig, load_config
from yardwatch.nightvision import DarkSwitch, NightVision, brightness

from conftest import make_user_config


def flat(value: int) -> np.ndarray:
    return np.full((90, 160, 3), value, np.uint8)


# -- config ------------------------------------------------------------------------

def test_config_defaults_modes_and_gap():
    assert NightVisionConfig().mode == "auto"
    for raw, mode in [("on", "on"), ("off", "off"), (True, "on"), (False, "off")]:
        assert NightVisionConfig(mode=raw).mode == mode
    with pytest.raises(ValidationError):
        NightVisionConfig(mode="sometimes")
    with pytest.raises(ValidationError):
        NightVisionConfig(dark_below=60, bright_above=60)


def test_old_config_without_section_still_loads(tmp_path):
    p = make_user_config(tmp_path / "config.yaml")
    p.write_text(p.read_text().split("\nnight_vision:")[0] + "\n")
    assert "\nnight_vision:" not in p.read_text()
    assert load_config(p).night_vision == NightVisionConfig()


def test_example_file_matches_the_defaults(tmp_path):
    assert load_config(make_user_config(tmp_path / "config.yaml")).night_vision == NightVisionConfig()


# -- switching -----------------------------------------------------------------------

def test_switch_needs_hold_time_and_has_a_gap():
    s = DarkSwitch(dark_below=45, bright_above=60, hold_seconds=5)
    assert not s.update(0, 20)
    assert not s.update(4.9, 20)
    assert s.update(5.0, 20)
    # Between the thresholds nothing changes, however long it lasts.
    assert all(s.update(t, 52) for t in range(6, 60))
    # A passing car's headlights: bright, but shorter than the hold time.
    assert s.update(60, 120) and s.update(63, 120) and s.update(64, 30) and s.update(68, 120)
    assert s.update(72, 120)
    assert not s.update(73, 120)


def test_flicker_around_one_threshold_never_switches():
    s = DarkSwitch(45, 60, 5)
    assert not any(s.update(t * 0.1, 44 if t % 2 else 46) for t in range(1000))


# -- frames ---------------------------------------------------------------------------

def test_daylight_passes_the_same_frame_through():
    nv = NightVision(NightVisionConfig(enhance_detection=True))
    img = flat(120)
    for t in range(20):
        v = nv.view(img, t, detecting=True, showing=True)
        assert v.detect is img and v.show is img
    assert nv.status == "" and nv.log_mode == "auto:off"


def test_dark_is_lifted_without_touching_the_original(caplog):
    caplog.set_level(logging.INFO)
    img = np.random.default_rng(0).integers(0, 40, (90, 160, 3)).astype(np.uint8)
    before = img.copy()
    img.setflags(write=False)  # any in-place edit would raise, and then fail below
    nv = NightVision(NightVisionConfig(hold_seconds=1, enhance_detection=True))
    for t in range(3):
        v = nv.view(img, t, detecting=True, showing=True)
    assert nv.active and "auto" in nv.status and nv.log_mode == "auto:on"
    assert brightness(v.show) > brightness(img) + 15 
    assert brightness(img) + 8 < brightness(v.detect) < brightness(v.show)
    assert not np.shares_memory(v.show, img) and not np.shares_memory(v.detect, img)
    assert np.array_equal(img, before)
    assert "night vision ON" in caplog.text and "failed" not in caplog.text


def test_detection_gets_the_original_unless_asked():
    img = flat(15)
    nv = NightVision(NightVisionConfig(mode="on", enhance_detection=False))
    v = nv.view(img, 0, detecting=True, showing=True)
    assert v.detect is img and v.show is not img


def test_no_work_when_nobody_uses_the_result(monkeypatch):
    nv = NightVision(NightVisionConfig(mode="on", enhance_detection=True))
    monkeypatch.setattr(nightvision, "lift", lambda *a: pytest.fail("not needed"))
    img = flat(15)
    assert nv.view(img, 0, detecting=False, showing=False).detect is img


def test_off_never_enhances():
    nv = NightVision(NightVisionConfig(mode="off"))
    img = flat(3)
    assert all(nv.view(img, t, True, True).show is img for t in range(20))


def test_failure_falls_back_to_the_camera_picture(monkeypatch, caplog):
    nv = NightVision(NightVisionConfig(mode="on", enhance_detection=True))

    def boom(*_a):
        raise cv2.error("no")

    monkeypatch.setattr(nightvision, "lift", boom)
    img = flat(15)
    for t in range(3):
        v = nv.view(img, t, True, True)
        assert v.detect is img and v.show is img
    assert "FAILED" in nv.status
    assert caplog.text.count("night vision failed") == 1


@pytest.mark.parametrize("value", [0, 1, 254, 255])
def test_extreme_frames_do_not_crash(value):
    nv = NightVision(NightVisionConfig(mode="on", enhance_detection=True))
    nv.view(flat(value), 0, True, True)
    assert "FAILED" not in nv.status


# -- in the app ------------------------------------------------------------------------

def test_app_shows_enhanced_but_records_and_snapshots_the_original(tmp_path, monkeypatch, caplog):
    """A live-style source at night: the recorder and the snapshot get the
    camera's pixels, the preview gets the lifted ones."""
    import supervision as sv

    from yardwatch import annotate, app, detector, recorder
    from yardwatch.source import Frame

    rng = np.random.default_rng(1)
    originals = [rng.integers(0, 30, (120, 160, 3)).astype(np.uint8) for _ in range(60)]
    reference = [o.copy() for o in originals]
    fed, detected, drawn = [], [], []

    class FakeRecorder(recorder.NullRecorder):
        live = True

        def feed(self, image):
            fed.append(image)  # keeps the reference, like SegmentRecorder does

    class FakeSource:
        is_live = True

        def frames(self, stop):
            for i, img in enumerate(originals):
                recorder_.feed(img)
                yield Frame(i, img, i / 10)

        def close(self): ...

    class FakeDetector:
        def __init__(self, *a): ...

        def detect(self, image):
            detected.append(image)
            return sv.Detections(xyxy=np.array([[60, 40, 90, 100]], float), class_id=np.zeros(1, int),
                                 confidence=np.ones(1), tracker_id=np.array([1]))

    recorder_ = FakeRecorder()
    monkeypatch.setattr(app, "build_recorder", lambda *a: recorder_)
    monkeypatch.setattr(app, "open_source", lambda *a, **k: FakeSource())
    monkeypatch.setattr(detector, "PersonDetector", FakeDetector)
    real_draw = annotate.FrameAnnotator.draw

    def draw(self, frame, *a):
        drawn.append((frame, a[-1]))
        return real_draw(self, frame, *a)

    monkeypatch.setattr(annotate.FrameAnnotator, "draw", draw)
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *_a: -1)
    caplog.set_level(logging.INFO)

    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    cfg.night_vision = NightVisionConfig(hold_seconds=1, enhance_detection=True)
    assert app.run(cfg, show=True, mute=True, stop=threading.Event()) == 0

    assert len(fed) == 60 and all(np.array_equal(f, r) for f, r in zip(fed, reference))
    assert brightness(detected[0]) < 20 and brightness(detected[-1]) > 30  # switched on part-way
    assert brightness(drawn[-1][0]) > 40 and "NIGHT VISION" in drawn[-1][1]
    snapshots = [d for d in drawn if d[1].startswith("people in alarm area")]
    assert snapshots and all(any(f is o for o in originals) for f, _ in snapshots)
    assert "night vision ON" in caplog.text


# -- yardwatch-check -------------------------------------------------------------------

@pytest.mark.parametrize("value,status,word", [(120, check.PASS, ""), (30, check.PASS, ""), (12, check.WARN, "too dark")])
def test_check_warns_when_too_dark(tmp_path, value, status, word):
    video = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for _ in range(5):
        vw.write(np.full((96, 160, 3), value, np.uint8))
    vw.release()
    cfg = load_config(make_user_config(tmp_path / "config.yaml"))
    r = check.check_camera(check.parse_source(str(video)), cfg)
    assert r.status == status and word in r.detail
