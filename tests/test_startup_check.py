"""The start-of-run area check, driven with scripted keys/clicks (no GUI, no camera)."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from yardwatch import startup, zone_tool
from yardwatch.config import load_config

from conftest import make_user_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    make_user_config(cfg_path)
    video = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for i in range(10):
        vw.write(np.full((360, 640, 3), 40 + i, np.uint8))
    vw.release()

    keys: list[int] = []
    mouse = {}
    shown = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(name))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, cb: mouse.__setitem__("cb", cb))

    idle = {"n": 0}

    def wait_key(_ms):
        if keys:
            return keys.pop(0)
        idle["n"] += 1
        if idle["n"] > 200:  # fail instead of hanging if the script runs dry
            raise RuntimeError("scripted keys ran out")
        return -1

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    return cfg_path, video, keys, mouse, shown


def test_keep_starts_watching_and_changes_nothing(setup):
    cfg_path, video, keys, _, shown = setup
    before = cfg_path.read_text()
    keys += [-1, 13]  # one idle frame, then Enter
    assert startup.check_areas(cfg_path, str(video), cfg_path.parent / "ref.jpg") is True
    assert cfg_path.read_text() == before
    assert startup.WINDOW in shown


def test_quit_does_not_start(setup):
    cfg_path, video, keys, *_ = setup
    keys += [ord("q")]
    assert startup.check_areas(cfg_path, str(video), cfg_path.parent / "ref.jpg") is False


def test_redraw_alarm_area_then_keep(setup, monkeypatch):
    cfg_path, video, keys, mouse, _ = setup
    ref = cfg_path.parent / "ref.jpg"
    old = load_config(cfg_path).areas[0]

    # 'e' opens the editor. Clicks are fed through the captured mouse callback
    # the first time the editor polls for a key.
    real_wait = cv2.waitKey

    def wait_key(ms):
        if "cb" in mouse and not mouse.get("done"):
            for x, y in [(100, 300), (500, 300), (500, 200), (100, 200)]:
                mouse["cb"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            mouse["done"] = True
            return ord("s")
        return real_wait(ms)

    keys += [ord("e")]
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    keys_after = [13]
    # After the editor saves and returns, Enter starts watching.
    orig_edit = startup.edit_area

    def edit_then_enter(*a, **k):
        r = orig_edit(*a, **k)
        keys.extend(keys_after)
        return r

    monkeypatch.setattr(startup, "edit_area", edit_then_enter)
    assert startup.check_areas(cfg_path, str(video), ref) is True

    new = load_config(cfg_path).areas[0]
    assert new.name == old.name and new.alarm is True
    assert len(new.points) == 4 and new.points != old.points
    assert new.points[0] == pytest.approx((100 / 640, 300 / 360), abs=0.01)
    assert ref.exists()


def test_redraw_cancelled_keeps_old_area(setup, monkeypatch):
    cfg_path, video, keys, *_ = setup
    before = cfg_path.read_text()
    keys += [ord("e"), -1, ord("q"), -1, 13]  # open editor, quit it, keep (window refreshes eat a poll each)
    assert startup.check_areas(cfg_path, str(video), cfg_path.parent / "ref.jpg") is True
    assert cfg_path.read_text() == before


def test_cli_flags():
    from yardwatch.app import parse_args
    assert parse_args(["--show"]).no_check is False
    assert parse_args(["--show", "--no-check"]).no_check is True
    assert parse_args(["--check"]).check is True
    with pytest.raises(SystemExit):
        parse_args(["--check", "--no-check"])
