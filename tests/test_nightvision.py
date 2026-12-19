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
    assert not any(s.update(t, 20) for t in (1, 2, 3, 4, 4.9))
    assert s.update(5.0, 20)
    # Between the thresholds nothing changes, however long it lasts.
    assert all(s.update(t, 52) for t in range(6, 60))
    # A passing car's headlights: bright, but shorter than the hold time.
    assert all(s.update(t, 120) for t in range(60, 64)) and s.update(64, 30)
    assert all(s.update(t, 120) for t in range(65, 70))
    assert not s.update(70, 120)


def test_flicker_around_one_threshold_never_switches():
    s = DarkSwitch(45, 60, 5)
    assert not any(s.update(t * 0.1, 44 if t % 2 else 46) for t in range(1000))


def test_dropout_does_not_count_towards_the_hold_time():
    s = DarkSwitch(45, 60, 5)
    assert not s.update(0, 120)
    assert not s.update(1, 0)  # one black frame, then nothing for 30 s
    assert not s.update(31, 0)  # black start-up frame after reconnecting
    assert not any(s.update(31 + t, 120) for t in range(1, 20))
    # The same in the other direction: one bright frame either side of a gap at night.
    s = DarkSwitch(45, 60, 5)
    assert [s.update(t, 20) for t in range(6)][-1]
    assert s.update(6, 120) and s.update(36, 120) and s.update(37, 20)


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


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_detector_gets_the_original_as_soon_as_a_light_comes_on(mode):
    night, lit = (np.random.default_rng(0).integers(0, top, (720, 1280, 3)).astype(np.uint8)
                  for top in (40, 220))
    nv = NightVision(NightVisionConfig(mode=mode, enhance_detection=True))
    for t in range(7):
        v = nv.view(night, t, True, True)
    assert nv.active and v.detect is not night
    v = nv.view(lit, 7, True, True)
    assert nv.active and v.detect is lit and np.array_equal(v.show, lit)


def test_flickering_light_is_not_made_worse():
    nv = NightVision(NightVisionConfig(mode="auto", enhance_detection=True))
    for t in range(7):
        nv.view(flat(20), t, True, True)
    # Flickers across bright_above at 5 Hz for a minute: the mode holds, and the
    # preview's brightness jumps less than the camera's own picture does.
    for i in range(300):
        dim, lit = nv.view(flat(40), 7 + i * 0.2, True, True), nv.view(flat(80), 7.1 + i * 0.2, True, True)
        assert nv.active
        assert 0 <= brightness(lit.show) - brightness(dim.show) < 40
    # Right at the threshold there is no step in brightness either.
    below, above = nv.view(flat(60), 68, True, True), nv.view(flat(61), 68.1, True, True)
    assert abs(brightness(above.show) - brightness(below.show)) <= 2
    assert abs(brightness(above.detect) - brightness(below.detect)) <= 2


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

def test_app_shows_enhanced_but_keeps_the_original_as_evidence(tmp_path, monkeypatch, caplog):
    """A live-style source at night: the recorder, snapshot and thumbnails
    get the camera's pixels, the preview gets the lifted ones."""
    import supervision as sv

    from yardwatch import annotate, app, detector, recorder, visits
    from yardwatch.source import Frame

    rng = np.random.default_rng(1)
    originals = [rng.integers(0, 30, (120, 160, 3)).astype(np.uint8) for _ in range(60)]
    reference = [o.copy() for o in originals]
    fed, detected, drawn, cropped = [], [], [], []

    class FakeRecorder(recorder.NullRecorder):
        live = True

        def feed(self, image):
            fed.append(image)  # keeps the reference, like SegmentRecorder does

    class FakeSource:
        is_live = True

        def frames(self, stop, idle=None):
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

    def draw(self, frame, *a, **k):
        drawn.append((frame, a[-1]))
        return real_draw(self, frame, *a, **k)

    monkeypatch.setattr(annotate.FrameAnnotator, "draw", draw)
    real_crop = visits.VisitTracker._keep_best_crop

    def keep_best_crop(self, visit, frame, *a):
        cropped.append(frame)  # what the visit's thumbnail is cut from
        return real_crop(self, visit, frame, *a)

    monkeypatch.setattr(visits.VisitTracker, "_keep_best_crop", keep_best_crop)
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
    assert len(cropped) > 10 and all(any(f is o for o in originals) for f in cropped)
    assert list(tmp_path.rglob("thumbs/*.jpg"))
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
