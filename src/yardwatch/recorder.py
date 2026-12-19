"""Video (+ audio) recording of incidents, built on ffmpeg.

Live sources are recorded continuously into short rolling segments (MPEG-TS)
in a buffer folder. When people show up, the segments covering
[first seen - pre_roll, last seen + post_roll] are joined (stream copy, no
re-encode) into one MP4. Old segments are pruned, so only ~buffer_seconds of
footage sits on disk while nobody is around.

  * Local camera ("pipe"): frames from our own capture are written to ffmpeg's
    stdin at a fixed frame rate (latest frame repeated or skipped as needed,
    so the video timeline is real time) and muxed with a macOS microphone.
  * RTSP ("pull"): ffmpeg reads the stream itself and copies video + audio.
  * Video files: the clip is cut straight from the source file.

Segment start/end times come from ffmpeg's own segment list (CSV), not from
file names. Our own camera frames start the list at a known moment. A network
stream doesn't: connecting takes time, the stream has its own delay, and the
camera's clock runs a little faster or slower than ours, which adds up to
seconds a day. So there ffmpeg prints the list, and the moment each line arrives
says when that piece ended on our clock. The same stream reaches the detector at
the same time, so clips line up with the detection timestamps either way.
"""

from __future__ import annotations

import functools
import logging
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .config import RecordingConfig
from .events import EventLog, WallClock, iso
from .source import redact_text, repeated

log = logging.getLogger(__name__)

NO_FRAME_SESSION_END_SECONDS = 3.0
EARLY_EXIT_SECONDS = 5.0
# Network streams: give up on a connection that writes nothing for this long
# (ffmpeg itself would wait for ever), or that keeps writing but closes no piece
# (sound without a picture).
STALL_SECONDS = 10.0
START_SECONDS = 20.0
NO_SEGMENT_SECONDS = 60.0
MAX_BACKOFF_SECONDS = 5.0
# A stream's clock can jump back, e.g. after its server has hung for a while. ffmpeg
# then squeezes all pictures into one moment until the old time is reached again, and
# closes no piece. Smaller jumps are over before connecting again would help.
CLOCK_JUMP_SECONDS = 5.0
CLOCK_JUMP = re.compile(r"Non-monoton\w+ DTS.*?previous: (-?\d+), current: (-?\d+)")
MPEGTS_TICKS = 90000
# Lines of the segment list looked at to find the stream's delay. The smallest
# delay is the true one; a busy moment only ever adds to it.
TIMING_WINDOW = 8
FIRST_PIECE = "seg_000000.ts"


@functools.cache
def _input_queue_supported() -> bool:
    """Whether ffmpeg takes -thread_queue_size before an input.

    Up to ffmpeg 8 it enlarges the input packet queue (the small default can drop
    live audio). ffmpeg 9 made it output-only and refuses to start if it's given
    for an input. Ask ffmpeg itself rather than parsing version strings.
    """
    try:
        return subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-thread_queue_size", "64", "-f", "lavfi", "-i", "anullsrc",
             "-t", "0.05", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _input_queue(size: int) -> list[str]:
    return ["-thread_queue_size", str(size)] if _input_queue_supported() else []


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@dataclass(frozen=True)
class Segment:
    path: Path
    start: float  # source clock (time.monotonic for live)
    end: float
    session: int


@dataclass
class _Session:
    number: int
    folder: Path
    proc: subprocess.Popen
    started: float  # monotonic when ffmpeg was launched
    base: float | None  # monotonic time of video t=0
    audio: bool
    size: tuple[int, int] | None = None
    frames_written: int = 0
    csv_offset: int = 0
    segments: list[Segment] = field(default_factory=list)
    stderr_tail: deque = field(default_factory=lambda: deque(maxlen=20))
    clock_jump: threading.Event = field(default_factory=threading.Event)
    # Network streams only: (name, start, end, our clock when the line arrived)
    lines: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    lines_reader: threading.Thread | None = None
    lines_seen: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=TIMING_WINDOW))


class _Recorder:
    """Interface used by ClipManager."""

    live = True

    def feed(self, image: np.ndarray) -> None: ...

    def covers(self, end: float) -> bool:
        return True

    def clip(self, start: float, end: float, out: Path) -> list[Path]:
        return []

    def prune(self, keep_from: float) -> None: ...

    def close(self) -> None: ...

    @property
    def closed(self) -> bool:
        return True

    @property
    def down_since(self) -> float | None:
        """Since when nothing is being recorded although it should be, or None."""
        return None

    def span(self, path: Path) -> tuple[float, float] | None:
        """What a clip just written really covers, if that is known."""
        return None


class NullRecorder(_Recorder):
    pass


class FileClipRecorder(_Recorder):
    """Test mode: cut clips straight out of the source video file."""

    live = False

    def __init__(self, source_file: Path) -> None:
        self.source = Path(source_file)

    def clip(self, start: float, end: float, out: Path) -> list[Path]:
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.1, end - start):.3f}",
            "-i", str(self.source),
            "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-movflags", "+faststart", str(out),
        ]
        return [out] if _run_ffmpeg(cmd) else []


class SegmentRecorder(_Recorder):
    def __init__(
        self,
        cfg: RecordingConfig,
        buffer_dir: Path,
        mode: str = "pipe",
        url: str | None = None,
        rtsp_transport: str = "tcp",
        audio_input: list[str] | None = None,
    ) -> None:
        """
        mode="pipe": encode frames given to feed(); audio from `audio_input`
            (ffmpeg input args, default: macOS mic cfg.audio_device) if cfg.audio.
        mode="pull": ffmpeg records `url` itself (RTSP), copying its streams.
        """
        self.cfg = cfg
        self.mode = mode
        self.url = url
        self.rtsp_transport = rtsp_transport
        self.buffer_dir = Path(buffer_dir)
        shutil.rmtree(self.buffer_dir, ignore_errors=True)  # stale buffer from a crash
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.audio_input = audio_input or ["-f", "avfoundation", "-i", f":{cfg.audio_device}"]
        self.audio_ok = cfg.audio

        self._lock = threading.RLock()  # sessions / segment lists
        self._frame_lock = threading.Lock()  # latest-frame handoff only; never held long
        self._latest: np.ndarray | None = None
        self._latest_at = 0.0
        self._closing = threading.Event()
        self._sessions: list[_Session] = []
        self._current: _Session | None = None
        self._session_counter = 0
        self._failures = 0  # in a row
        self._down_since: float | None = time.monotonic() if mode == "pull" else None
        self._spans: dict[Path, tuple[float, float]] = {}
        target = self._pipe_loop if mode == "pipe" else self._pull_loop
        self._thread = threading.Thread(target=target, name=f"recorder-{mode}", daemon=True)
        self._thread.start()

    # -- public ----------------------------------------------------------------

    def feed(self, image: np.ndarray) -> None:
        if self.mode != "pipe":
            return
        with self._frame_lock:
            self._latest = image
            self._latest_at = time.monotonic()

    def segments(self) -> list[Segment]:
        with self._lock:
            for s in self._sessions:
                self._read_segment_list(s)
            return [seg for s in self._sessions for seg in s.segments]

    def covers(self, end: float) -> bool:
        return any(seg.end >= end for seg in self.segments())

    @property
    def closed(self) -> bool:
        return self._closing.is_set() and not self._thread.is_alive()

    @property
    def down_since(self) -> float | None:
        return self._down_since

    def span(self, path: Path) -> tuple[float, float] | None:
        return self._spans.pop(path, None)

    def clip(self, start: float, end: float, out: Path) -> list[Path]:
        chosen = [s for s in self.segments() if s.end > start and s.start < end]
        if not chosen:
            log.warning("no recorded footage for %.1f..%.1f", start, end)
            return []
        by_session: dict[int, list[Segment]] = {}
        for seg in chosen:
            by_session.setdefault(seg.session, []).append(seg)
        outputs = []
        groups = list(by_session.values())
        for n, segs in enumerate(groups, 1):
            if self.mode == "pull" and segs[0].path.name == FIRST_PIECE:
                # ffmpeg counts this one from when it connected, but it only has
                # pictures from the next keyframe on.
                if length := _length(segs[0].path):
                    segs[0] = replace(segs[0], start=max(segs[0].start, segs[0].end - length))
            target = out if len(groups) == 1 else out.with_name(f"{out.stem}_part{n}{out.suffix}")
            first, last = max(start, segs[0].start), min(end, segs[-1].end)
            if self._concat(segs, first, last, target):
                outputs.append(target)
                self._spans[target] = (first, last)
        return outputs

    def prune(self, keep_from: float) -> None:
        with self._lock:
            for s in list(self._sessions):
                self._read_segment_list(s)
                keep = []
                for seg in s.segments:
                    if seg.end < keep_from:
                        seg.path.unlink(missing_ok=True)
                    else:
                        keep.append(seg)
                s.segments = keep
                if s is not self._current and not keep and s.proc.poll() is not None:
                    shutil.rmtree(s.folder, ignore_errors=True)
                    self._sessions.remove(s)

    def close(self) -> None:
        self._closing.set()
        self._thread.join(timeout=15)
        with self._lock:
            if self._current is not None:
                self._end_session(self._current)

    # -- ffmpeg sessions ---------------------------------------------------------

    def _start_session(self, size: tuple[int, int] | None) -> _Session:
        self._session_counter += 1
        folder = self.buffer_dir / f"session{self._session_counter:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        seg_args = [
            "-f", "segment", "-segment_time", str(cfg.segment_seconds),
            "-reset_timestamps", "1",
            "-segment_list", "segments.csv" if self.mode == "pipe" else "pipe:1",
            "-segment_list_type", "csv",
            "seg_%06d.ts",
        ]
        if self.mode == "pipe":
            w, h = size
            audio = self.audio_ok
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-framerate", str(cfg.fps), *_input_queue(512), "-i", "pipe:0"]
            if audio:
                cmd += [*_input_queue(1024), *self.audio_input]
                # No -shortest: in ffmpeg 8 it buffers up to 10 s (shortest_buf_duration),
                # which delays every segment. The session is ended with SIGINT instead.
                cmd += ["-map", "0:v", "-map", "1:a",
                        "-af", "aresample=async=1", "-c:a", "aac", "-b:a", "128k"]
            cmd += ["-c:v", "h264_videotoolbox", "-b:v", cfg.video_bitrate, "-realtime", "1",
                    "-pix_fmt", "yuv420p", "-g", str(cfg.fps),
                    "-force_key_frames", "expr:gte(t,n_forced*1)", *seg_args]
            stdin = subprocess.PIPE
        else:
            audio = cfg.audio
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y"]
            if str(self.url).lower().startswith(("rtsp://", "rtsps://")):
                cmd += ["-rtsp_transport", self.rtsp_transport]
            cmd += ["-i", str(self.url), "-map", "0:v:0", *(["-map", "0:a?"] if audio else []),
                    # Written as it comes: ffmpeg otherwise saves up 256 kB, which a
                    # quiet picture at night takes many seconds to fill. That would
                    # look like a stall to _watch_pull.
                    "-c", "copy", "-segment_format_options", "flush_packets=1", *seg_args]
            stdin = subprocess.DEVNULL
        proc = subprocess.Popen(cmd, cwd=folder, stdin=stdin,
                                stdout=subprocess.DEVNULL if self.mode == "pipe" else subprocess.PIPE,
                                stderr=subprocess.PIPE)
        now = time.monotonic()
        session = _Session(
            number=self._session_counter, folder=folder, proc=proc, started=now,
            base=None, audio=audio, size=size,
        )
        if self.mode == "pull":
            session.lines_reader = threading.Thread(target=_stamp_lines, args=(proc, session.lines), daemon=True)
            session.lines_reader.start()
        threading.Thread(target=_drain, args=(proc, session.stderr_tail, session.clock_jump), daemon=True).start()
        self._sessions.append(session)
        self._current = session
        log.log(logging.INFO if self._failures < 3 else logging.DEBUG,
                "recording session %d started (%s%s)", session.number, self.mode,
                ", with audio" if audio and self.mode == "pipe" else "")
        return session

    def _stop_ffmpeg(self, s: _Session) -> None:
        if s.proc.stdin:
            try:
                s.proc.stdin.close()
            except OSError:
                pass
        # SIGINT makes ffmpeg finish cleanly: last segment closed, list updated.
        # (The microphone input never ends on its own, so EOF alone isn't enough.)
        if s.proc.poll() is None:
            s.proc.send_signal(signal.SIGINT)
        try:
            s.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            s.proc.kill()
            s.proc.wait()

    def _end_session(self, s: _Session) -> None:
        self._stop_ffmpeg(s)
        if s.lines_reader is not None:
            s.lines_reader.join(timeout=2)
        self._read_segment_list(s)
        if self._current is s:
            self._current = None

    def _check_exit(self, s: _Session) -> bool:
        """Returns True if the session's ffmpeg has died (and handles it)."""
        if s.proc.poll() is None:
            return False
        if s.lines_reader is not None:
            s.lines_reader.join(timeout=2)
        tail = " | ".join(s.stderr_tail)
        early = time.monotonic() - s.started < EARLY_EXIT_SECONDS
        if self.mode == "pipe" and s.audio and early:
            self.audio_ok = False
            log.error(
                "recording with audio failed; continuing WITHOUT audio. Check the "
                "microphone name (recording.audio_device) and macOS Privacy & Security > "
                "Microphone for your terminal app. ffmpeg: %s", tail,
            )
        else:
            self._failures = self._failures + 1 if early else 1
            log.log(repeated(self._failures), "recording ffmpeg exited (code %s): %s", s.proc.returncode, tail)
        self._read_segment_list(s)
        self._current = None
        return True

    def _pipe_loop(self) -> None:
        period = 1.0 / self.cfg.fps
        while not self._closing.is_set():
            with self._frame_lock:
                img, got_at = self._latest, self._latest_at
            s = self._current
            if img is None or time.monotonic() - got_at > NO_FRAME_SESSION_END_SECONDS:
                if s is not None:
                    log.warning("no camera frames; pausing recording")
                    with self._lock:
                        self._end_session(s)
                time.sleep(0.1)
                continue
            size = (img.shape[1], img.shape[0])
            if s is not None and s.size != size:
                with self._lock:
                    self._end_session(s)
                s = None
            if s is None:
                with self._lock:
                    s = self._start_session(size)
            if self._check_exit(s):
                time.sleep(1.0)
                continue
            try:
                s.proc.stdin.write(np.ascontiguousarray(img).tobytes())
            except (BrokenPipeError, OSError, ValueError):
                self._check_exit(s) or time.sleep(0.1)
                continue
            if s.base is None:
                s.base = time.monotonic()
            s.frames_written += 1
            delay = s.base + s.frames_written * period - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def _pull_loop(self) -> None:
        backoff = 1.0
        while not self._closing.is_set():
            try:
                with self._lock:
                    s = self._start_session(None)
                if self._watch_pull(s):
                    backoff = 1.0
            except Exception as e:  # e.g. the disk is full: must live on to record again later
                self._failures += 1
                self._down_since = self._down_since or time.monotonic()
                log.log(repeated(self._failures), "recording failed: %s; trying again", redact_text(str(e)))
                if self._current is not None:
                    self._current.proc.kill()
                    self._current = None
            if self._closing.wait(backoff):
                break
            backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)

    def _watch_pull(self, s: _Session) -> bool:
        """Wait until a session is over, ending it if the stream has stalled.
        Returns whether it ever recorded anything."""
        written = progress = None  # what is on disk, and when that last changed
        closed, closed_at = 0, s.started
        while not self._closing.wait(0.5):
            now = time.monotonic()
            with self._lock:
                if self._check_exit(s):
                    self._down_since = self._down_since or progress or now
                    break
                self._read_segment_list(s)
                count = s.lines_seen
            if count != closed:
                closed, closed_at = count, now
            on_disk = _newest_piece(s.folder)
            if on_disk is not None and on_disk != written:
                written, progress, self._down_since = on_disk, now, None
                self._failures = 0
            quiet = now - (progress or s.started)
            if s.clock_jump.is_set():
                problem = "the stream's clock jumped back"
            elif quiet > (STALL_SECONDS if progress else START_SECONDS):
                problem = f"no data from the stream for {quiet:.0f}s"
            elif now - closed_at > max(NO_SEGMENT_SECONDS, 3 * self.cfg.segment_seconds):
                problem = f"sound but no picture from the stream for {now - closed_at:.0f}s"
            else:
                continue
            log.error("recording: %s; connecting again", problem)
            self._down_since = self._down_since or progress or s.started
            # Can take seconds, so before taking the lock: the detection loop needs it.
            self._stop_ffmpeg(s)
            with self._lock:
                self._end_session(s)
            break
        return progress is not None

    def _read_segment_list(self, s: _Session) -> None:
        if self.mode == "pull":
            self._read_stamped_lines(s)
            return
        csv = s.folder / "segments.csv"
        if s.base is None or not csv.exists():
            return
        with csv.open() as f:
            f.seek(s.csv_offset)
            data = f.read()
        complete, _, _partial = data.rpartition("\n")
        if not complete and not data.endswith("\n"):
            return
        s.csv_offset += len(complete) + 1 if complete else 0
        for line in complete.splitlines():
            try:
                name, start, end = line.strip().split(",")[:3]
                s.segments.append(Segment(s.folder / name, s.base + float(start), s.base + float(end), s.number))
            except ValueError:
                continue

    def _read_stamped_lines(self, s: _Session) -> None:
        while True:
            try:
                name, start, end, arrived = s.lines.get_nowait()
            except queue.Empty:
                return
            s.lines_seen += 1
            s.recent.append((name, start, end, arrived))
            base = min(at - until for _, _, until, at in s.recent)
            s.base = base
            s.segments.append(Segment(s.folder / name, base + start, base + end, s.number))
            # The delay may now be known better than when the last few were added.
            # Only those: further back the camera's clock has drifted.
            times = {s.folder / n: (a, b) for n, a, b, _ in s.recent}
            for i in range(max(0, len(s.segments) - TIMING_WINDOW), len(s.segments)):
                seg = s.segments[i]
                if seg.path in times:
                    a, b = times[seg.path]
                    if base + a < seg.start:
                        s.segments[i] = Segment(seg.path, base + a, base + b, s.number)

    def _concat(self, segs: list[Segment], start: float, end: float, out: Path) -> bool:
        out.parent.mkdir(parents=True, exist_ok=True)
        listing = self.buffer_dir / f"concat_{out.stem}.txt"
        listing.write_text("".join(f"file '{seg.path}'\n" for seg in segs))
        # A copied clip can only start on a keyframe. Given any other moment, ffmpeg
        # skips to the next one, which can cost all of the pre-roll: go back instead.
        offset, cut = _keyframe_before(segs[0].path, max(0.0, start - segs[0].start))
        start = segs[0].start + offset
        # Reads the first piece from its beginning and drops what comes before the cut.
        # Seeking in the input instead (-ss before -i) fails on some small pieces, and
        # ffmpeg then reports success and writes a clip without a picture.
        skip = ["-ss", f"{cut:.3f}"] if cut > 0 else []
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0", "-c", "copy",
            *skip, "-t", f"{max(0.1, end - start):.3f}", "-movflags", "+faststart", str(out),
        ]
        ok = _run_ffmpeg(cmd)
        listing.unlink(missing_ok=True)
        return ok


def _drain(proc: subprocess.Popen, tail: deque, clock_jump: threading.Event) -> None:
    for raw in proc.stderr:
        line = raw.decode(errors="replace").strip()
        if line:
            tail.append(redact_text(line))  # ffmpeg quotes the URL, password included
            if (m := CLOCK_JUMP.search(line)) and int(m[1]) - int(m[2]) > CLOCK_JUMP_SECONDS * MPEGTS_TICKS:
                clock_jump.set()


def _stamp_lines(proc: subprocess.Popen, lines: queue.SimpleQueue) -> None:
    """Note when each line of the segment list arrives. On its own thread, because
    the moment matters."""
    for raw in proc.stdout:
        arrived = time.monotonic()
        try:
            name, start, end = raw.decode(errors="replace").strip().split(",")[:3]
            lines.put((name, float(start), float(end), arrived))
        except ValueError:
            continue


def _newest_piece(folder: Path) -> tuple[str, int] | None:
    """Name and size of the file being written; None while there is no data."""
    try:
        newest = max((p for p in folder.glob("seg_*.ts")), key=lambda p: p.name, default=None)
        size = newest.stat().st_size if newest else 0
    except OSError:
        return None
    return (newest.name, size) if size else None


def _length(piece: Path) -> float | None:
    """Seconds of footage in a piece; None if that can't be told."""
    try:
        return float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(piece)],
            capture_output=True, text=True, timeout=30,
        ).stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _keyframe_before(piece: Path, offset: float) -> tuple[float, float]:
    """The last keyframe at or before `offset` seconds into a piece, and where to cut
    to keep it. That is a little earlier if the camera sends frames out of order,
    because ffmpeg goes by when a frame is decoded, not shown. Every piece starts
    with a keyframe, so 0 is always safe."""
    if offset <= 0:
        return 0.0, 0.0
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "packet=pts_time,dts_time,flags:format=start_time", "-of", "csv=p=1", str(piece)],
            capture_output=True, text=True, timeout=30,
        ).stdout
        keys, origin = [], 0.0
        for line in out.splitlines():
            kind, *values = line.split(",")
            if kind == "packet" and "K" in values[2]:
                keys.append((float(values[0]), float(values[1])))
            elif kind == "format":
                origin = float(values[0])
        shown, decoded = max((k for k in keys if k[0] - origin <= offset + 0.02), default=(origin, origin))
        return shown - origin, max(0.0, decoded - origin - 0.001)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0, 0.0


def _run_ffmpeg(cmd: list[str]) -> bool:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.error("ffmpeg failed: %s", e)
        return False
    if r.returncode != 0:
        log.error("ffmpeg failed (%s): %s", r.returncode, r.stderr.strip()[-500:])
        return False
    return True


# -- incidents -------------------------------------------------------------------


@dataclass
class _Incident:
    id: str
    start: float
    last_seen: float
    visits: list[str] = field(default_factory=list)
    part: int = 1


@dataclass
class _ClipJob:
    incident: _Incident
    start: float
    end: float


class ClipManager:
    """Decides when footage is kept and turns incidents into clip files.

    An incident starts when a visit is active (someone is in view) and ends
    post_roll_seconds after the last person left. Clips are written by a
    worker thread so the detection loop never waits on ffmpeg.
    """

    def __init__(
        self,
        recorder: _Recorder,
        cfg: RecordingConfig,
        wall: WallClock,
        events: EventLog,
        folder: Path,
    ) -> None:
        self.recorder = recorder
        self.cfg = cfg
        self.wall = wall
        self.events = events
        self.folder = Path(folder)
        self._incident: _Incident | None = None
        self._jobs: queue.Queue[_ClipJob | None] = queue.Queue()
        self._pending_starts: list[float] = []
        self._last_prune = -1e9
        self.clips_saved = 0
        self._worker = threading.Thread(target=self._work, name="clip-writer", daemon=True)
        self._worker.start()

    @property
    def current_id(self) -> str | None:
        return self._incident.id if self._incident else None

    def update(self, ts: float, present: bool, visit_ids: list[str]) -> None:
        inc = self._incident
        if present:
            if inc is None:
                start = ts - self.cfg.pre_roll_seconds
                if not self.recorder.live:
                    start = max(0.0, start)
                inc = self._incident = _Incident(
                    id=f"i{self.wall(ts):%Y%m%d-%H%M%S}", start=start, last_seen=ts
                )
                log.info("incident %s started; recording", inc.id)
            inc.last_seen = ts
            for v in visit_ids:
                if v not in inc.visits:
                    inc.visits.append(v)
        if inc is not None:
            if not present and ts - inc.last_seen >= self.cfg.post_roll_seconds:
                self._finish(inc, inc.last_seen + self.cfg.post_roll_seconds)
                self._incident = None
            elif ts - inc.start >= self.cfg.max_clip_seconds:
                self._finish(inc, ts)
                self._incident = _Incident(
                    id=inc.id, start=ts, last_seen=inc.last_seen, visits=list(inc.visits), part=inc.part + 1
                )
        if ts - self._last_prune >= 2.0 and self.recorder.live:
            self._last_prune = ts
            keep_from = ts - self.cfg.buffer_seconds
            starts = list(self._pending_starts) + ([self._incident.start] if self._incident else [])
            if starts:
                keep_from = min(keep_from, min(starts))
            self.recorder.prune(keep_from - self.cfg.segment_seconds)

    def close(self, ts: float) -> None:
        """End any open incident at `ts`, stop the recorder, write remaining clips."""
        if self._incident is not None:
            self._finish(self._incident, min(ts, self._incident.last_seen + self.cfg.post_roll_seconds))
            self._incident = None
        self.recorder.close()
        self._jobs.put(None)
        self._worker.join(timeout=120)

    def _finish(self, inc: _Incident, end: float) -> None:
        self._pending_starts.append(inc.start)
        self._jobs.put(_ClipJob(inc, inc.start, end))

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._write(job)
            except Exception:
                log.exception("failed to write clip for %s", job.incident.id)
            finally:
                if job.start in self._pending_starts:
                    self._pending_starts.remove(job.start)

    def _write(self, job: _ClipJob) -> None:
        # Live: wait until the segment containing `end` has been closed by ffmpeg.
        deadline = time.monotonic() + self.cfg.segment_seconds * 3 + 10
        while not self.recorder.covers(job.end) and not self.recorder.closed:
            if time.monotonic() > deadline:
                log.warning("clip %s: footage after %.1f not available; saving what exists", job.incident.id, job.end)
                break
            time.sleep(0.25)
        inc = job.incident
        start_dt, end_dt = self.wall(job.start), self.wall(job.end)
        name = inc.id if inc.part == 1 else f"{inc.id}_{inc.part}"
        out = self.folder / f"{start_dt:%Y-%m-%d}" / f"{name}.mp4"
        paths = self.recorder.clip(job.start, job.end, out)
        for path in paths:
            self.clips_saved += 1
            # Less than asked for if recording was interrupted.
            start, end = self.recorder.span(path) or (job.start, job.end)
            self.events.emit(
                "clip_saved", end_dt, incident=inc.id, part=inc.part, clip=str(path),
                start=iso(self.wall(start)), end=iso(self.wall(end)),
                duration_s=round(end - start, 1), visits=inc.visits,
            )
            log.info("saved clip %s (%.0fs)", path, end - start)


# -- retention -------------------------------------------------------------------


def prune_recordings(folder: Path, retention_days: float, max_total_gb: float, now: datetime | None = None) -> int:
    """Delete day folders older than retention_days, then the oldest files until
    the total is under max_total_gb. Never touches the live buffer. Returns the
    number of files deleted."""
    folder = Path(folder)
    if not folder.exists():
        return 0
    now = now or datetime.now()
    cutoff = (now - timedelta(days=retention_days)).date()
    deleted = 0
    day_dirs = []
    for d in folder.iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        if d.name == "tests":  # walk-test / yardwatch-check clips: same rules, own budget
            deleted += prune_recordings(d, retention_days, max_total_gb, now)
            continue
        try:
            day = datetime.strptime(d.name, "%Y-%m-%d").date()
        except ValueError:
            continue
        if day < cutoff:
            deleted += sum(1 for p in d.rglob("*") if p.is_file())
            shutil.rmtree(d, ignore_errors=True)
        else:
            day_dirs.append(d)
    files = sorted(
        (p for d in day_dirs for p in d.rglob("*") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    budget = max_total_gb * 1024**3
    total = sum(p.stat().st_size for p in files)
    for p in files:
        if total <= budget:
            break
        total -= p.stat().st_size
        p.unlink(missing_ok=True)
        deleted += 1
    if deleted:
        log.info("retention: deleted %d old recording files", deleted)
    return deleted
