import shutil
import time
from datetime import datetime
from pathlib import Path

import pytest

from yardwatch.alarm import AfplayAlarm, AlarmEvent, CompositeAlarm, Alarm
from yardwatch.config import delete_area, load_config, save_area
from yardwatch.source import parse_source

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_config_is_valid():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.model.inference_every_n_frames >= 1
    assert cfg.alarm.sound_file.is_absolute()


def test_save_area_preserves_comments_and_other_areas(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    shutil.copy(ROOT / "config.yaml", cfg_path)
    before = {a.name: a for a in load_config(cfg_path).areas}
    pts = [(0.1, 0.5), (0.9, 0.5), (0.9, 0.99), (0.1, 0.99)]
    save_area(cfg_path, "porch", pts)
    text = cfg_path.read_text()
    assert "# Named areas, drawn with" in text
    assert "# Video source" in text
    areas = {a.name: a for a in load_config(cfg_path).areas}
    assert areas["porch"].points == pts and areas["porch"].alarm is False
    for name, a in before.items():
        assert areas[name] == a


def test_save_area_updates_existing_and_keeps_alarm_flag(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    shutil.copy(ROOT / "config.yaml", cfg_path)
    pts = [(0.2, 0.2), (0.4, 0.2), (0.3, 0.4)]
    save_area(cfg_path, "porch", pts, alarm=True)
    save_area(cfg_path, "porch", pts[::-1])  # alarm=None keeps the flag
    porch = next(a for a in load_config(cfg_path).areas if a.name == "porch")
    assert porch.alarm is True and porch.points == pts[::-1]
    assert delete_area(cfg_path, "porch")
    assert not delete_area(cfg_path, "porch")
    assert all(a.name != "porch" for a in load_config(cfg_path).areas)


def test_legacy_zone_config_migrates_to_alarm_area(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("source: 0\nzone:\n  points: [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]\n")
    areas = load_config(cfg_path).areas
    assert [(a.name, a.alarm) for a in areas] == [("yard", True)]
    save_area(cfg_path, "porch", [(0.2, 0.2), (0.4, 0.2), (0.3, 0.4)])
    assert "zone:" not in cfg_path.read_text()
    assert [a.name for a in load_config(cfg_path).areas] == ["yard", "porch"]


def test_save_area_rejects_out_of_range(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    shutil.copy(ROOT / "config.yaml", cfg_path)
    before = cfg_path.read_text()
    with pytest.raises(Exception):
        save_area(cfg_path, "bad", [(0.1, 0.1), (1.5, 0.1), (0.5, 0.5)])
    assert cfg_path.read_text() == before


def test_duplicate_area_names_rejected():
    from yardwatch.config import AppConfig

    area = {"name": "a", "alarm": False, "points": [[0, 0], [1, 0], [0, 1]]}
    with pytest.raises(Exception):
        AppConfig.model_validate({"areas": [area, area]})


@pytest.mark.parametrize(
    "value,kind",
    [(0, "device"), ("1", "device"), ("rtsp://u:p@10.0.0.2/s", "stream"), ("clip.mp4", "file")],
)
def test_parse_source(value, kind):
    assert parse_source(value).kind == kind


def test_rtsp_credentials_redacted():
    assert "secret" not in parse_source("rtsp://admin:secret@10.0.0.2/s").describe()


class FakePlayerAlarm(AfplayAlarm):
    """Uses `sleep` instead of afplay so the loop can be tested silently."""

    launches = 0

    def _command(self):
        type(self).launches += 1
        return ["sleep", "0.05"]


def _event():
    return AlarmEvent(datetime.now(), 1)


def test_alarm_loops_until_duration_then_stops():
    FakePlayerAlarm.launches = 0
    alarm = FakePlayerAlarm(Path("x.wav"), duration_seconds=0.4)
    alarm.trigger(_event())
    alarm.trigger(_event())  # re-trigger while active is a no-op
    time.sleep(0.8)
    assert not alarm.is_active
    assert FakePlayerAlarm.launches >= 3  # relaunched as each 'clip' ended


def test_alarm_stop_is_immediate():
    alarm = FakePlayerAlarm(Path("x.wav"), duration_seconds=30)
    alarm.trigger(_event())
    assert alarm.is_active
    t0 = time.monotonic()
    alarm.stop()
    assert not alarm.is_active
    assert time.monotonic() - t0 < 1.0


def test_alarm_extend_pushes_deadline():
    alarm = FakePlayerAlarm(Path("x.wav"), duration_seconds=0.3)
    alarm.trigger(_event())
    time.sleep(0.2)
    alarm.extend(0.5)  # now ends ~0.7s after start instead of 0.3s
    time.sleep(0.3)
    assert alarm.is_active
    time.sleep(0.5)
    assert not alarm.is_active


def test_alarm_extend_never_shortens():
    alarm = FakePlayerAlarm(Path("x.wav"), duration_seconds=1.0)
    alarm.trigger(_event())
    alarm.extend(0.1)
    time.sleep(0.4)
    assert alarm.is_active
    alarm.stop()


def test_alarm_extend_after_finish_restarts_sound():
    # Covers the race where the sound ended just before an extension arrived.
    alarm = FakePlayerAlarm(Path("x.wav"), duration_seconds=0.1)
    alarm.trigger(_event())
    time.sleep(0.4)
    assert not alarm.is_active
    alarm.extend(0.5)
    assert alarm.is_active
    alarm.stop()
    assert not alarm.is_active


def test_cap_must_cover_duration(tmp_path):
    from yardwatch.config import AlarmConfig

    with pytest.raises(Exception):
        AlarmConfig(duration_seconds=30, max_duration_seconds=10)
    AlarmConfig(duration_seconds=30, max_duration_seconds=0)  # 0 = no cap


def test_composite_isolates_failing_sink():
    calls = []

    class Broken(Alarm):
        def trigger(self, event):
            raise RuntimeError("boom")

        def stop(self):
            raise RuntimeError("boom")

    class Recorder(Alarm):
        def trigger(self, event):
            calls.append("trigger")

        def stop(self):
            calls.append("stop")

        def extend(self, seconds):
            calls.append("extend")

    class BrokenExtend(Broken):
        def extend(self, seconds):
            raise RuntimeError("boom")

    c = CompositeAlarm([BrokenExtend(), Recorder()])
    c.trigger(_event())
    c.extend(5)
    c.stop()
    assert calls == ["trigger", "extend", "stop"]


def test_deleting_last_area_keeps_yaml_valid(tmp_path):
    # Regression: ruamel wrote an empty commented list as invalid YAML.
    cfg_path = tmp_path / "config.yaml"
    shutil.copy(ROOT / "config.yaml", cfg_path)
    for a in load_config(cfg_path).areas:
        assert delete_area(cfg_path, a.name)
    cfg = load_config(cfg_path)
    assert cfg.areas == [] and cfg.trigger.frames_to_trigger >= 1
    assert "areas: []" in cfg_path.read_text()
    save_area(cfg_path, "yard", [(0.1, 0.1), (0.5, 0.1), (0.3, 0.5)], alarm=True)
    assert [(a.name, a.alarm) for a in load_config(cfg_path).areas] == [("yard", True)]
    assert "# Video source" in cfg_path.read_text()
