"""Configuration: YAML file -> validated pydantic models.

Relative paths in the config are resolved against the config file's directory,
so the app behaves the same no matter which directory it is launched from.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedSeq
from ruamel.yaml.error import MarkedYAMLError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaptureConfig(_Strict):
    # Only applied to local camera devices (ignored for RTSP / files).
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    # Only used for rtsp:// sources. TCP is far more reliable than UDP over Wi-Fi.
    rtsp_transport: Literal["tcp", "udp"] = "tcp"
    open_timeout_seconds: float = Field(10.0, gt=0)
    read_timeout_seconds: float = Field(10.0, gt=0)
    reconnect_initial_backoff_seconds: float = Field(1.0, gt=0)
    reconnect_max_backoff_seconds: float = Field(30.0, gt=0)


class ModelConfig(_Strict):
    path: str = "models/yolo26n.pt"
    confidence: float = Field(0.45, ge=0.0, le=1.0)
    imgsz: int = Field(640, gt=0)
    # "auto" = MPS if available, else CPU. Can also be "mps" or "cpu".
    device: Literal["auto", "mps", "cpu"] = "auto"
    inference_every_n_frames: int = Field(3, ge=1)


class AreaConfig(_Strict):
    # Short name used in logs and reports, e.g. "porch", "driveway", "sidewalk".
    name: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\- ]+$")
    # True: a person standing here sounds the alarm. False: only logged.
    alarm: bool = False
    # Polygon vertices, normalized to 0..1 of frame width/height.
    points: list[tuple[float, float]] = Field(min_length=3)

    @field_validator("points")
    @classmethod
    def _check_points(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        for x, y in v:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"area point ({x}, {y}) is not normalized to 0..1")
        return v


class TrackingConfig(_Strict):
    # Seconds a person can be out of sight before their visit is closed.
    visit_end_seconds: float = Field(5.0, gt=0)
    # Checks a new track must be seen in before it counts as a visit
    # (filters one-off false detections).
    min_visit_checks: int = Field(3, ge=1)
    # Checks in a row a person must be in a new area before their path records it
    # (stops feet flickering on an area edge from logging enter/exit noise).
    area_debounce_checks: int = Field(2, ge=1)


class RecordingConfig(_Strict):
    enabled: bool = True
    folder: Path = Path("recordings")
    # Seconds of footage kept from before a person was first detected.
    pre_roll_seconds: float = Field(5.0, ge=0)
    # Seconds kept after the last person left the frame.
    post_roll_seconds: float = Field(10.0, ge=0)
    # Long incidents are split into clips of at most this length.
    max_clip_seconds: float = Field(600.0, gt=0)
    audio: bool = True
    # macOS audio input name (see README: `ffmpeg -f avfoundation -list_devices true -i ""`).
    audio_device: str = "HD Pro Webcam C920"
    fps: int = Field(30, ge=1, le=60)
    video_bitrate: str = "4M"
    segment_seconds: float = Field(4.0, gt=0)
    # Rolling buffer kept on disk while nobody is around.
    buffer_seconds: float = Field(60.0, gt=0)
    retention_days: float = Field(14.0, gt=0)
    max_total_gb: float = Field(20.0, gt=0)

    @model_validator(mode="after")
    def _check_buffer(self) -> "RecordingConfig":
        if self.buffer_seconds < self.pre_roll_seconds + 2 * self.segment_seconds:
            raise ValueError("recording.buffer_seconds must cover pre_roll_seconds + 2 segments")
        return self


class EventsConfig(_Strict):
    # Daily JSONL activity logs (one event per line) for review and reports.
    folder: Path = Path("events")


class MovementConfig(_Strict):
    # Save where people walk (positions on the floor over time) and show trails.
    enabled: bool = True
    folder: Path = Path("movement")
    # Tracks older than this are deleted.
    retention_days: float = Field(30.0, gt=0)
    # Seconds between saved positions of one person.
    sample_seconds: float = Field(0.2, ge=0)
    # How much of each person's path the preview shows (0 = no trails).
    trail_seconds: float = Field(10.0, ge=0)


class PeopleConfig(_Strict):
    # Recognise people who come back, by their looks.
    enabled: bool = True
    # Also compare faces, when one is large and clear enough.
    faces: bool = True
    folder: Path = Path("people")
    # Visits, vectors and pictures older than this are deleted.
    retention_days: float = Field(30.0, gt=0)


class TriggerConfig(_Strict):
    frames_to_trigger: int = Field(5, ge=1)
    miss_tolerance: int = Field(0, ge=0)
    cooldown_seconds: float = Field(60.0, ge=0)


class RemoteSirenConfig(_Strict):
    # The computer with the speaker, as printed by pi/install.sh.
    host: str = ""
    port: int = Field(1883, ge=1, le=65535)
    username: str = "yardwatch"
    password: SecretStr = SecretStr("")
    # 0 (silent) to 1 (as loud as its speaker goes).
    volume: float = Field(1.0, ge=0.0, le=1.0)


class AlarmConfig(_Strict):
    # Where the siren sounds: this Mac, the computer in `remote`, or both.
    play_on: Literal["local", "remote", "both"] = "local"
    remote: RemoteSirenConfig = RemoteSirenConfig()
    sound_file: Path = Path("sounds/alarm.wav")
    # Keep sounding until the zone has been clear for this long.
    duration_seconds: float = Field(30.0, gt=0)
    # Hard cap for one incident even if a person is still detected (0 = no cap).
    max_duration_seconds: float = Field(300.0, ge=0)
    # afplay -v volume multiplier (1.0 = file's own level).
    volume: float = Field(1.0, gt=0)
    # Temporarily set macOS output volume to 100% (and unmute) while sounding.
    force_system_volume: bool = True

    @model_validator(mode="after")
    def _check_cap(self) -> "AlarmConfig":
        if self.max_duration_seconds and self.max_duration_seconds < self.duration_seconds:
            raise ValueError("alarm.max_duration_seconds must be 0 or >= alarm.duration_seconds")
        if self.play_on != "local" and not (self.remote.host and self.remote.password.get_secret_value()):
            raise ValueError(f"alarm.play_on: {self.play_on} needs alarm.remote.host and alarm.remote.password "
                             "(pi/install.sh prints them)")
        return self


DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


class ScheduleRange(_Strict):
    """Armed from `from` to `to`, local time. Past midnight if `to` is earlier."""

    from_: str = Field(alias="from", pattern=r"^([01]?\d|2[0-3]):[0-5]\d$")
    to: str = Field(pattern=r"^(([01]?\d|2[0-3]):[0-5]\d|24:00)$")
    # Days the range starts on. Left out = every day.
    days: list[Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]] = Field(list(DAYS), min_length=1)

    @field_validator("days", mode="before")
    @classmethod
    def _lowercase(cls, v):
        return [d.lower() if isinstance(d, str) else d for d in v] if isinstance(v, list) else v

    @model_validator(mode="after")
    def _not_empty(self) -> "ScheduleRange":
        if self.from_.zfill(5) == self.to.zfill(5):
            raise ValueError('a range can\'t start and end at the same time; for a whole day use "00:00" to "24:00"')
        return self


class ArmingConfig(_Strict):
    # Armed inside these ranges, disarmed outside them. Empty = always armed.
    schedule: list[ScheduleRange] = Field(default_factory=list)
    # Remembers an arm/disarm made by hand (see arming.py).
    state_file: Path = Path("state/arming.json")


class SnapshotConfig(_Strict):
    folder: Path = Path("snapshots")
    jpeg_quality: int = Field(90, ge=1, le=100)


class LoggingConfig(_Strict):
    folder: Path = Path("logs")
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_bytes: int = Field(5_000_000, gt=0)
    backup_count: int = Field(5, ge=0)
    fps_log_interval_seconds: float = Field(30.0, gt=0)


class NightVisionConfig(_Strict):
    # auto = on when the picture is dark, off again when it's bright.
    mode: Literal["auto", "on", "off"] = "auto"
    # Also give the enhanced picture to the person detector, not just the preview.
    enhance_detection: bool = True
    # Average picture brightness, 0 (black) to 255. The gap between the two, and
    # the hold time, stop it flickering on and off at dusk.
    dark_below: float = Field(45.0, ge=0, le=255)
    bright_above: float = Field(60.0, ge=0, le=255)
    hold_seconds: float = Field(5.0, ge=0)

    @field_validator("mode", mode="before")
    @classmethod
    def _yaml_bool(cls, v: object) -> object:
        # Some YAML tools turn a bare on/off into true/false.
        return {True: "on", False: "off"}[v] if isinstance(v, bool) else v

    @model_validator(mode="after")
    def _check_gap(self) -> "NightVisionConfig":
        if self.bright_above <= self.dark_below:
            raise ValueError("night_vision.bright_above must be higher than dark_below")
        return self


class AppConfig(_Strict):
    # Error messages must not quote values: `source` and `alarm.remote` have passwords.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # Device index (0), rtsp:// URL, or a video file path.
    source: int | str = 0
    show_preview: bool = False
    capture: CaptureConfig = CaptureConfig()
    model: ModelConfig = ModelConfig()
    areas: list[AreaConfig] = Field(default_factory=list)
    trigger: TriggerConfig = TriggerConfig()
    alarm: AlarmConfig = AlarmConfig()
    snapshots: SnapshotConfig = SnapshotConfig()
    logging: LoggingConfig = LoggingConfig()
    tracking: TrackingConfig = TrackingConfig()
    recording: RecordingConfig = RecordingConfig()
    events: EventsConfig = EventsConfig()
    arming: ArmingConfig = ArmingConfig()
    movement: MovementConfig = MovementConfig()
    night_vision: NightVisionConfig = NightVisionConfig()
    people: PeopleConfig = PeopleConfig()

    @field_validator("areas")
    @classmethod
    def _unique_names(cls, v: list[AreaConfig]) -> list[AreaConfig]:
        names = [a.name for a in v]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate area names: {sorted(dupes)}")
        return v

    def resolve_paths(self, base_dir: Path) -> "AppConfig":
        """Return a copy with relative filesystem paths anchored at base_dir."""

        def anchor(p: Path) -> Path:
            p = p.expanduser()
            return p if p.is_absolute() else (base_dir / p).resolve()

        data = self.model_copy(deep=True)
        data.alarm.sound_file = anchor(data.alarm.sound_file)
        data.snapshots.folder = anchor(data.snapshots.folder)
        data.logging.folder = anchor(data.logging.folder)
        data.recording.folder = anchor(data.recording.folder)
        data.events.folder = anchor(data.events.folder)
        data.arming.state_file = anchor(data.arming.state_file)
        data.movement.folder = anchor(data.movement.folder)
        data.people.folder = anchor(data.people.folder)
        model_path = Path(data.model.path).expanduser()
        # A bare name like "yolo26n.pt" is left alone so ultralytics can resolve it.
        if not model_path.is_absolute() and model_path.parent != Path("."):
            data.model.path = str((base_dir / model_path).resolve())
        if isinstance(data.source, str) and "://" not in data.source and not data.source.isdigit():
            data.source = str(anchor(Path(data.source)))
        return data


def _yaml() -> YAML:
    y = YAML()  # round-trip mode: preserves comments and ordering
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    return y


EXAMPLE_NAME = "config.example.yaml"


def ensure_config(path: Path) -> bool:
    """Create the user's config from the stock example if it doesn't exist yet.

    config.yaml is untracked (see .gitignore), so `git pull` only ever updates
    config.example.yaml and never the user's areas or settings. Returns True if
    the file was created.
    """
    path = Path(path)
    example = path.with_name(EXAMPLE_NAME)
    if path.exists() or not example.exists():
        return False
    shutil.copyfile(example, path)
    print(
        f"Created {path} from {example.name}. It's yours to edit; git won't touch it.\n"
        "Next: draw your alarm area with `uv run yardwatch-zone`.",
        file=sys.stderr,
    )
    return True


def missing_settings(path: Path) -> list[str]:
    """Settings in config.example.yaml that the user's config doesn't set
    (they run on their defaults). Dotted names, e.g. 'recording.fps'."""
    path = Path(path)
    example = path.with_name(EXAMPLE_NAME)
    if not (path.exists() and example.exists()) or path.resolve() == example.resolve():
        return []
    y = _yaml()
    mine = _migrate_legacy_zone(y.load(path.read_text()) or {})
    stock = y.load(example.read_text()) or {}

    def walk(a, b, prefix: str) -> list[str]:
        out = []
        for key, value in a.items():
            name = f"{prefix}{key}"
            if key not in b:
                out.append(name)
            elif isinstance(value, dict) and isinstance(b[key], dict):
                out += walk(value, b[key], name + ".")
        return out

    return walk(stock, mine, "")


def load_config(path: Path) -> AppConfig:
    path = Path(path)
    ensure_config(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        raw = _migrate_legacy_zone(_yaml().load(path.read_text()) or {})
    except MarkedYAMLError as e:
        # Its own message quotes the line, and that may be the one with a password.
        problem = (e.problem or "not valid YAML").split(" with value ")[0]  # duplicate keys
        where = f", line {e.problem_mark.line + 1}" if e.problem_mark else ""
        raise ValueError(f"{path.name}{where}: {problem}") from None
    cfg = AppConfig.model_validate(_to_plain(raw))
    return cfg.resolve_paths(path.parent.resolve())


def _migrate_legacy_zone(data):
    """Older configs had a single `zone: {points: [...]}`; treat it as alarm area "yard"."""
    if "zone" in data and "areas" not in data:
        zone = data.pop("zone") or {}
        points = list(zone.get("points") or [])
        data["areas"] = [{"name": "yard", "alarm": True, "points": points}] if points else []
    return data


def _point_seq(points: list[tuple[float, float]]) -> CommentedSeq:
    seq = CommentedSeq()
    for x, yv in points:
        pt = CommentedSeq([round(float(x), 4), round(float(yv), 4)])
        pt.fa.set_flow_style()
        seq.append(pt)
    return seq


AREAS_HELP = (
    "Named areas, drawn with: uv run yardwatch-zone --area NAME [--alarm]\n"
    "alarm: true sounds the alarm; alarm: false is only logged.\n"
    "If areas overlap, the first one listed wins for the path log."
)


def _empty_areas(data) -> None:
    """ruamel writes an empty commented list as invalid YAML (and mangles the
    next key), so move the help text above the key and write `areas: []`."""
    data.ca.items.pop("areas", None)
    empty = CommentedSeq()
    empty.fa.set_flow_style()
    data["areas"] = empty
    data.yaml_set_comment_before_after_key("areas", before=AREAS_HELP)


def _write_validated(path: Path, y: YAML, data) -> None:
    # Validate before writing so a bad save can never corrupt the config.
    AppConfig.model_validate(_to_plain(data))
    with path.open("w") as f:
        y.dump(data, f)


def save_area(path: Path, name: str, points: list[tuple[float, float]], alarm: bool | None = None) -> None:
    """Create or replace one named area in the YAML file, keeping comments intact.

    `alarm=None` keeps an existing area's alarm flag (new areas default to False).
    """
    path = Path(path)
    y = _yaml()
    data = _migrate_legacy_zone(y.load(path.read_text()) or {})
    areas = data.get("areas")
    if areas is None:
        areas = CommentedSeq()
        data["areas"] = areas
    if hasattr(areas, "fa") and areas.fa.flow_style():
        areas.fa.set_block_style()
    for area in areas:
        if area["name"] == name:
            area["points"] = _point_seq(points)
            if alarm is not None:
                area["alarm"] = alarm
            break
    else:
        areas.append({"name": name, "alarm": bool(alarm), "points": _point_seq(points)})
    _write_validated(path, y, data)


def delete_area(path: Path, name: str) -> bool:
    path = Path(path)
    y = _yaml()
    data = _migrate_legacy_zone(y.load(path.read_text()) or {})
    areas = data.get("areas") or []
    for i, area in enumerate(areas):
        if area["name"] == name:
            del areas[i]
            if not areas:
                _empty_areas(data)
            _write_validated(path, y, data)
            return True
    return False


def save_zone_points(path: Path, points: list[tuple[float, float]]) -> None:
    """Backward-compatible helper: set the points of alarm area "yard"."""
    save_area(path, "yard", points, alarm=True)


def _to_plain(obj):
    """Convert ruamel's commented containers into plain dict/list."""
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj
