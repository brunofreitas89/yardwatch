# yardwatch: front-yard person intrusion alarm

Watches your front yard through a webcam or RTSP camera. When a **person's feet**
stay inside a perimeter zone you draw, it plays a loud alarm on the Mac and saves
an annotated snapshot. It ignores cats, trees, shadows and headlights, because it
only reacts to YOLO's `person` class. It also ignores people walking past outside
the zone: it checks where a person stands (the bottom-centre of their box), not
whether their body overlaps the zone in the picture.

It also keeps a record of who came by:

- **Video clips (with sound)** whenever a person is anywhere in view, including
  5s before they appeared and 10s after they left.
- **Visits:** each person gets an ID while they're in view, along with the path
  they took through the named areas you draw (e.g. street → yard → porch) and
  the time they spent in each.
- **Movement:** the line each person walked, for path pictures, heatmaps and
  (once you calibrate the floor) metres walked.
- **A daily report** in Markdown, built from a JSON-lines activity log, ready to
  paste into an LLM for review.

Stack: [ultralytics](https://github.com/ultralytics/ultralytics) YOLO26n (on
Apple MPS) · [supervision](https://github.com/roboflow/supervision) `PolygonZone`
· OpenCV · macOS `afplay`.

## Setup

Requires macOS on Apple Silicon and [uv](https://docs.astral.sh/uv/).

```bash
cd cam_sec_system
uv sync                 # creates .venv with Python 3.12 and the pinned packages
```

Without uv: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .`

The model weights (`models/yolo26n.pt`, about 5 MB) download automatically on first run.

### Your config file

The repo ships `config.example.yaml`. The first time you run any yardwatch
command, it's copied to `config.yaml`. That file is yours: your areas and
settings live there, and it's in `.gitignore`, so `git pull` never overwrites
it. See [Updating](#updating).

### Alarm sound

A generated siren ships at `sounds/alarm.wav`, with `yelp` and `hilo` variants
next to it. Regenerate or customise it with `scripts/make_alarm_sound.py`, or
point `alarm.sound_file` at your own WAV/MP3. See [sounds/README.md](sounds/README.md).

### Camera permission (macOS)

macOS only lets apps it has approved use the camera. The approval goes to the app
you run the command from: Terminal, iTerm, VS Code and so on.

1. Run `uv run yardwatch-check --permissions` once. macOS should ask for camera
   and microphone access. Click **Allow** for both.
2. If you're never asked, or the camera fails to open: open **System Settings →
   Privacy & Security → Camera**, turn on your terminal app, then **quit and
   reopen** the terminal app.

If you'll run it in the background, for example from a `launchd` job, the
process that starts it needs the permission instead.

### Microphone permission (for audio in clips)

Clips record sound from the webcam's microphone (`recording.audio_device`, by
default `"HD Pro Webcam C920"`). macOS asks for **Microphone** access the first
time, the same way it does for the camera (`yardwatch-check --permissions`
asks for both at once). If access is denied or the device
name is wrong, yardwatch logs an error and **keeps recording video without
sound**. To list the device names:

```bash
ffmpeg -f avfoundation -list_devices true -i ""
```

Set `recording.audio: false` to record video only.

> **Legal note.** Recording audio of people (passers-by, neighbours, delivery
> drivers) is restricted in many places, even on your own property. Examples
> are US states with "two-party consent" and much of the EU. Check the rules
> where you live before turning it on.

## 1. Draw the areas

You draw one or more **named areas** on the camera image:

- **Alarm areas** (`alarm: true`): a person standing here sounds the siren.
- **Logged areas** (`alarm: false`): only recorded in each person's path, e.g.
  `street`, `driveway`, `porch`.

```bash
uv run yardwatch-zone                          # edit the alarm area ("yard")
uv run yardwatch-zone --area street            # add/edit a logged-only area
uv run yardwatch-zone --area porch --alarm     # an area that also sounds the alarm
uv run yardwatch-zone --list                   # list areas
uv run yardwatch-zone --delete street          # remove one
```

Each command grabs a frame from the configured source and opens it in a window.
Your other areas are shown faintly for reference.

| Input | Action |
|---|---|
| Left click | add a point |
| `u` / right click | undo last point |
| `r` | reset |
| `f` | find the floor for you (below) |
| `e` | adjust the corners (below) |
| `s` | save |
| `q` / `Esc` | quit |

### Let it find the floor

Instead of clicking every corner, press `f`. After a second or so the ground
surfaces in the picture (lawn, driveway, path, paving, indoor floor, ...) are
tinted and named.

1. **Choose:** click a surface to choose it, click again to take it back. Choose
   as many as you like; the yellow line shows the outline you'd get. `Enter`
   accepts it, `Esc` goes back without changing anything.
2. **Trim** it to the part you want watched:

| Input | Action |
|---|---|
| Drag a corner | move it |
| Click on the outline | add a corner there |
| Right click a corner | delete it |
| `c` | cut a part away: click around it, then `Enter` |
| `k` | keep only a part: click around it, then `Enter` |
| `u` | undo |
| `e` | go back to adding corners by clicking |

3. `s` saves, as usual. `e` gives you the same trimming tools on an outline you
   drew by hand.

Good to know:

- **The names are guesses.** One driveway can show up as two or three pieces
  ("driveway/road" and "bare ground"). Click each piece; they're joined. The
  street in front may be included too: cut it off.
- **Parked cars, tables, people:** the area test uses a person's feet, so gaps
  inside the floor are filled, and the ground an object stands on is included
  where there's chosen floor on both sides of it. The upper part of a car isn't
  included: feet that seem to be "on the roof" belong to someone further away.
  Flower beds and ponds completely surrounded by floor are included as well,
  because an area can't have holes. To leave one out, cut from the edge to it.
- **Cutting up to the edge:** a click close to the edge of the picture counts as
  on the edge, and a very thin strip left beside a cut is removed with it.
- **Surfaces that don't touch:** small gaps are joined. If the gap is bigger,
  only the largest piece is used. The editor names any surface you chose that
  isn't (fully) inside the outline and marks it "[NOT IN]". Draw that one as a
  second area (`--area side --alarm`).
- **Use daylight.** It looks at one picture, so a dark or blurred one gives poor
  results.
- The first use downloads a 36 MB model to `models/`. If that fails or no floor
  is found, carry on clicking corners. The model is unloaded straight after, so
  it costs nothing while watching.

Saving writes the area to `areas:` in `config.yaml`, keeping your comments. It
also writes `zone_reference.jpg`, a picture with all areas drawn on it.

**Overlapping areas:** for the path log, a person is placed in the *first*
listed area that contains their feet. So list small areas (porch) before large
ones (yard). The alarm checks every alarm area regardless of order.

Points are stored as fractions of the frame (0–1), so areas stay correct if
you change resolution.

**Draw areas on the ground.** The check uses where a person's feet are, so
outline the patch of lawn or path that counts as "inside" (stop at the property
line, not the sidewalk).

An outline that comes within 2% of the bottom of the picture is treated as reaching
it, so someone close to the camera whose feet are cut off still counts as inside.

To draw it on a recorded video instead: `uv run yardwatch-zone --source clip.mp4`.

## 2. Check everything works

```bash
uv run yardwatch-check --permissions   # just trigger the camera + microphone prompts
uv run yardwatch-check                 # full readiness test
uv run yardwatch-check --alarm loud    # ...and play the siren at real volume
```

The full check tests each part once, the way a real run uses it, and prints
**PASS / WARN / FAIL** with a fix for anything that isn't right:

| Step | What it checks |
|---|---|
| Config and areas | `config.yaml` is valid and has an alarm area; lists settings from `config.example.yaml` you don't have yet |
| Camera | opens, resolution, frame rate, picture not black or too dark to detect people reliably |
| Microphone | records 3s (clap or talk) and checks it isn't silent. macOS records silence when access is off |
| ffmpeg | installed, with the Mac's hardware encoder |
| Person detection | the model finds the people in a sample photo; speed on MPS |
| Recording | a 5s clip with video and sound, saved in `recordings/tests/` for you to watch |
| Alarm sound | plays the siren for 2s, quietly or at real volume (it asks), and asks if you heard it |
| Disk, folders, sleep | free space, writable folders, whether the Mac will sleep or is on battery |
| Armed | whether the siren is armed, and why; the next scheduled change |

It exits with code 1 if anything failed, so you can script it.

### Walk test: the end-to-end check

```bash
uv run yardwatch --show --walk-test
```

Runs the real thing (area check, camera, tracking, recording) while you walk
out and into the yard. The differences:

- **A short chirp instead of the siren.**
- **Kept apart:** events are marked `"test": true` and left out of reports.
  Clips go to `recordings/tests/` and snapshots to `snapshots/tests/`.
- **Stops by itself** after the first alarm, plus the clip's post-roll, and
  prints a timeline:

```
Walk test timeline
  14:02:01  person #3 seen in street  [v20261215-140201-3]
  14:02:04  #3 entered yard (alarm area)
  14:02:05  ALARM (people in alarm area: 1; snapshot snapshots/tests/...jpg)
  14:02:16  alarm ended after 11.2s
  14:02:26  clip saved: recordings/tests/2026-12-15/i20261215-140156.mp4 (30.1s)

PASS: you were detected in the alarm area and the alarm fired.
```

This is the only check that proves your outline is in the right place for
where the camera points, so run it after each time the camera moves.

## 3. Run

```bash
uv run yardwatch                # headless (default)
uv run yardwatch --show         # preview window: boxes, zone, current state; q/Esc quits
uv run yardwatch --mute         # no sound; still logs and saves snapshots
uv run yardwatch --no-record    # don't record clips this run
```

### Area check at start

With `--show`, yardwatch first opens a **live camera view with your areas drawn
on top**. If the camera has been moved, you'll see the outlines no longer sit
where they should. Nudge the camera back, or redraw:

| Key | Action |
|---|---|
| `Enter` / `Space` / `K` | keep the areas and start watching |
| `E` | draw a new alarm area on the current frame (the old outline is shown for reference); `F` finds the floor, `S` saves, `Q` goes back |
| `1`–`9` | draw a new version of area N (listed on screen) |
| `Q` / `Esc` | quit without watching |

After a redraw you're back at the live check, so you can confirm before pressing
Enter. Skip the check with `--no-check`. Use `--check` to get it without the
preview window, e.g. headless watching after a quick look.

Stop it with **Ctrl+C**. That stops any alarm that's playing and releases the
camera. Press Ctrl+C a second time to force-quit.

### Arm and disarm

**Armed**, a person in an alarm area sounds the siren. **Disarmed**, the siren
never sounds, but people are still detected, recorded, logged and reported.
Unless you choose otherwise, it's armed.

- **In the preview window:** press `A`. A strip at the top shows the state:
  green for ARMED, amber for DISARMED. While disarmed, alarm-area outlines are grey.
- **From any terminal**, e.g. when running headless (from this folder):

```bash
uv run yardwatch-alarm           # armed or disarmed, and why
uv run yardwatch-alarm disarm
uv run yardwatch-alarm arm
```

A running yardwatch follows within a second. Disarming stops a siren that's
sounding. Arming while someone is already in the area sounds it after the
usual debounce.

Good to know:
- Your choice is kept in `state/arming.json` and **survives a restart**. Starting
  while disarmed logs a warning, and `yardwatch-check` warns too.
- If that file can't be read or is damaged, yardwatch logs an error and stays **armed**.
  Arm or disarm again to replace the file.
- A walk test always tests the alarm, even when disarmed.
- Runs on a video file don't read or change the real state. They start armed
  (or, with `--video-start`, however the [schedule](#schedule) says), and `A`
  works for that run only.

### Schedule

To be armed only at certain times, add ranges to `config.yaml` and restart yardwatch:

```yaml
arming:
  schedule:
    - {from: "23:00", to: "06:00"}                                        # every night
    - {from: "09:00", to: "17:00", days: [mon, tue, wed, thu, fri]}       # and at work
```

Inside any range it's armed; the rest of the time it's disarmed. With no ranges
(the default) it's always armed. A range may cross midnight, and `days` are the
days it **starts** on: `days: [fri]` with 23:00 to 06:00 ends on Saturday
morning. For a whole day use `"00:00"` to `"24:00"`.

**Switching by hand** holds until the next scheduled change, then the schedule
takes over. With the nightly range above:

| You do this | Result |
|---|---|
| disarm at 01:00 | off for the rest of the night, armed again at 23:00 |
| arm at 15:00 | armed through to 06:00 |
| disarm at 15:00 | nothing changes (already disarmed); it still arms at 23:00 |

`yardwatch-alarm`, the preview and `yardwatch-check` all show when the next change is.

**Clock changes:** times are the Mac's local time. On the nights the clocks
change, a range that starts or ends in the repeated or skipped hour is
stretched, never cut short, so it may stay armed up to an hour longer.

**Trying it on a video:** the schedule is ignored for video files, so that the
same file always gives the same result, unless you say when the video starts:

```bash
uv run yardwatch --source clip.mp4 --mute --video-start "2026-12-15 22:59"
```

Events from that run are logged under that date, so use a date you don't need a
report for.

### What triggers it

The program moves through four states:

```
IDLE ─person in zone─▶ ARMED_CANDIDATE ─N checks in a row─▶ ALARMING ─zone clear for duration─▶ COOLDOWN ─cooldown─▶ IDLE
```

- **One check** = one YOLO inference. Inference runs on every `model.inference_every_n_frames`-th frame.
- **`trigger.frames_to_trigger`** = how many checks in a row must see a person's
  feet in the zone. One empty check resets the count, unless
  `trigger.miss_tolerance` is above 0.
- **ALARMING** loops the sound and saves one snapshot to `snapshots/`. **It keeps
  sounding while anyone is still in the zone.** Every check that sees a person
  pushes the end time out, and the alarm stops only once the zone has been clear
  for `alarm.duration_seconds`. Someone who lingers, or steps out and comes back,
  hears it continuously.
- **`alarm.max_duration_seconds`** (default 300) caps one incident. That way a
  false positive that never moves (a statue, a coat on a chair) can't sound
  forever. After the cap the program goes through cooldown and has to pass the
  debounce again. Set it to 0 for no cap.
- **COOLDOWN** lasts `trigger.cooldown_seconds`. It starts when the alarm ends, and nothing triggers during it.

In the preview, alarm-area outlines change colour with the state: yellow for
IDLE, orange for ARMED_CANDIDATE, red for ALARMING, blue for COOLDOWN. Logged-only
areas are cyan. People in an alarm area get red boxes, everyone else gets green
boxes, and each box is labelled with the person's track ID (`#7`). The dot marks
the feet point used for the check. `REC` in the status bar means a clip is being
recorded. The coloured lines are the last 10 seconds of each person's path
(`movement.trail_seconds`).

### Loudness

By default (`alarm.force_system_volume: true`), the Mac's output volume is set to
100% and unmuted while the alarm plays, then put back. Without that, a muted Mac
would sound a silent alarm. `alarm.volume` is passed to `afplay -v`.

## 4. Test on a video file

Run the whole pipeline on a recording instead of the camera:

```bash
uv run yardwatch --source path/to/clip.mp4 --show --mute
```

For a video file, every frame is processed in order, so the same file always
gives the same result. Debounce and cooldown use the **video's own timeline**,
so the result is the same however fast your Mac processes it. The alarm sound,
when not muted, still plays in real time.

To record a test clip with the webcam:

```bash
ffmpeg -f avfoundation -framerate 30 -video_size 1280x720 -i "0" -t 30 clip.mp4
```

## Recordings, visits and the daily report

### Clips

When a person appears anywhere in view, yardwatch saves a clip:

- **What's in it:** from `recording.pre_roll_seconds` (5s) before they were
  first seen until `recording.post_roll_seconds` (10s) after the last person was
  seen. If someone comes back within the post-roll, it's the same clip.
- **Long incidents** are split every `recording.max_clip_seconds` (10 min).
- **Format:** H.264 video, using the Mac's hardware encoder, plus AAC audio.
- **Location:** `recordings/YYYY-MM-DD/i<date>-<time>.mp4`, with a thumbnail
  per visit in `recordings/YYYY-MM-DD/thumbs/`.
- **How it captures the moments before detection:** a rolling 60-second buffer
  of 4-second pieces lives in `recordings/.buffer/`. When an incident ends, the
  pieces covering it are joined without re-encoding. While nobody is around,
  only that minute of footage exists on disk.
- **Deleting old clips** happens automatically when clips are older than
  `recording.retention_days` (14) or the folder is over
  `recording.max_total_gb` (20 GB). Oldest go first.
- **Other sources:** with an **RTSP camera**, ffmpeg records the stream
  directly, including the camera's own audio if it has any. With a **video
  file** (test mode), clips are cut from the file.

Recording needs `ffmpeg` (`brew install ffmpeg`). Without it, yardwatch logs an
error and keeps running without clips.

### Visits

Every person gets a track ID while they're in view (ByteTrack, through
ultralytics). A **visit** runs from the first sighting until they've been out of
sight for `tracking.visit_end_seconds` (5s). Each visit records:

- start and end time, and duration
- path through your named areas, and time spent in each
- time spent in an alarm area, and whether they were there while the siren was sounding
- the best thumbnail of the person, and the clip(s) they appear in

**Limits:**
- IDs last for one visit. Someone who leaves and comes back later gets a new
  visit ID. Recognising the same person across visits, and naming them, is the
  planned next step (face recognition).
- If two people cross paths, the tracker can occasionally swap or restart an ID.

### Activity log

`events/YYYY-MM-DD.jsonl` has one JSON object per line. Every line has `ts`
(local time, ISO 8601) and `type`. The types are:

| Type | Main fields |
|---|---|
| `run_start` / `run_stop` | source, areas / triggers, visits, clips |
| `visit_start` | visit, track, area |
| `area_enter` / `area_exit` | visit, area |
| `visit_end` | visit, start, end, duration_s, path, area_seconds, alarm_area_s, alarm, alarm_area_while_disarmed, thumbnail, incidents |
| `arm_state` | armed, cause (`manual`, `schedule`, ...), by, until; `cause_only` marks a new cause without a switch (the schedule taking over from a manual choice), `carried_over` the repeat at the start of each day. `run_start` has these fields too |
| `alarm_start` / `alarm_end` | visits, people, snapshot, incident / duration_s |
| `clip_saved` | incident, clip, start, end, duration_s, visits |

### Daily report (for you or an LLM)

```bash
uv run yardwatch-report                          # today, printed as Markdown
uv run yardwatch-report --date yesterday
uv run yardwatch-report --days 7 --out week.md   # the last 7 days to a file
```

The report has a short summary, tables of alarms and visits with their paths
and clip/thumbnail paths, and a "How to read this" section for an LLM reviewer.
Leave that section out with `--no-legend`. The summary also says when the siren
was armed and disarmed, and lists people who were in an alarm area while it was
disarmed, so that doesn't look like a missed alarm.

Example row:

| Start | Visit | Duration | Path | Time in areas | Alarm | Clip |
|---|---|---|---|---|---|---|
| 14:02:06 | v20261214-140206-2 | 41s | street → yard → porch | street 3s, yard 30s, porch 8s | yes | recordings/2026-12-14/i20261214-140201.mp4 |

The report gains a **Walked** column once the [floor is calibrated](#metres-calibrate-the-floor).

## Movement: paths, heatmaps and metres

While yardwatch runs, it saves where each visit's feet were, 5 times a second,
in `movement/tracks.db` (SQLite). It stays on your Mac and is in `.gitignore`.

```bash
uv run yardwatch-map                                  # today
uv run yardwatch-map --date 2026-12-14 --days 7       # a range ending on that day
uv run yardwatch-map --export csv                     # also the raw tracks (or json)
```

This writes to `movement/maps/` (or `--out FOLDER`), and works while yardwatch
is running:

- `paths-<date>-view<N>.png`: a line per visit, from the dot to the ring
- `heatmap-<date>-view<N>.png`: where people spent time, from blue to red. The
  scale is logarithmic, so people walking by still show up next to somebody who
  stood around for an hour
- `tracks-<date>.csv` / `.json`: every position, as a fraction of the frame and
  in metres where known

A visit belongs to the day it started on. Walk tests are left out unless you add
`--include-tests`. The picture behind the lines is renewed each run, as soon as
nobody has been in view for a second (a dark picture doesn't replace a bright
one). Use your own with `--background photo.jpg`.

### Metres: calibrate the floor

Measure a rectangle on the ground, such as paving, a parking space or four
markers you lay out. Then click its corners in the camera picture:

```bash
uv run yardwatch-calibrate --width 2.4 --length 5
```

Click around the rectangle in order: corner 1 to 2 is the width, 2 to 3 the
length. A green grid appears on the ground. If it lies flat and its squares look
right, press `s`. `u` undoes a corner, `x` swaps the two sides, `r` starts over,
`q` quits.

- **Use a big rectangle**, in the middle of where people walk. Positions further
  away than twice its longer side are not measured.
- To check it, do a walk test along a known distance, then run
  `uv run yardwatch-map --include-tests`.
- It also applies to tracks already recorded from the same camera position.

**Distances are never guessed.** They read:

| In the report | Meaning |
|---|---|
| `12 m` | measured |
| `at least 12 m` | part of the walk couldn't be measured: too far away, near the horizon, feet out of the picture, or out of sight for a while |
| `12 m (unconfirmed)` | not certain (yet) that the camera was where it was calibrated, so this may be wrong; see below |
| `unknown` | not calibrated, or nothing could be measured |

A total is only as good as its worst visit: one "at least" makes it "at least".

### If the camera moves

Old paths and measurements don't fit a moved camera, so everything is kept per
**view**: one source in one position. When a run starts, every minute, and when
it stops, yardwatch compares the picture with the views it knows.

**A distance is only confirmed if the view was recognised both before and after
the visit, and by every check in between.** Until then it reads "(unconfirmed)",
so that is normal for a visit of the last minute. After a crash, the first check
of the next run counts as the one after.

- **Recognised:** it carries on with that view and its calibration. This also
  works if the camera was nudged back to an earlier position.
- **Moved** (the same scene, shifted): it logs a warning and starts a new view,
  uncalibrated until you run `yardwatch-calibrate` again.
- **Can't tell:** the picture has nothing in common with the known ones. That
  can be the first night, a switch to infrared, something in the way, or a camera
  pointed somewhere else entirely. It logs a warning, stays with the last view,
  and leaves distances unconfirmed.

`yardwatch-map` draws each view separately, and unconfirmed visits apart from the
others (`...-unconfirmed.png`).

Night sorts itself out if the light changes slowly during one run: yardwatch then
learns what the view looks like in the dark, and recognises it the next night. If
it only ever runs at night, or the camera switches to infrared, tell it once,
while it is dark:

```bash
uv run yardwatch-calibrate --not-moved      # the camera is where it was
uv run yardwatch-calibrate --not-moved 1    # the same, and it is still view 1
uv run yardwatch-calibrate --new-view       # it moved: calibrate again
uv run yardwatch-calibrate --list           # show the views
```

`--not-moved` confirms the visits since yardwatch last saw the camera move. Your
word counts more than the pictures: it also takes back a wrongly started view,
by making it part of the earlier one again, which can't be undone.

What this can't notice: shifts under 1.5% of the picture width, and a camera that
is moved and put back between two checks. The top and bottom sixth of the picture
are ignored, because many cameras write the time there; larger text than that can
make a dark view unrecognisable. Only image features are stored to recognise a
view, not extra pictures.

### Accuracy and limits

- **Standing still counts as 0 m.** The box around a person wobbles, so a move
  only counts if it's at least 40 cm on the ground and 4% of the picture height.
  Towards or away from a camera 3 m up, 4% is about 1 m at a distance of 10 m.
  In simulations of 10 minutes standing still, a wobble of up to 4 pixels (at
  720p) gave 0 m. A wobble of 6 pixels gave up to 10 m at 8 m from the camera,
  and 30 m at 14 m.
- **Walking** (simulated, 1.3 m/s): straight walks came out within 12%. Turns are
  cut a little short, so pacing up and down reads low: about 3% for 5 m each way,
  6% for 3 m, 10% for 2 m and 30% for 1 m. Tight circles (1 m radius) read 17%
  low. These aren't marked as "at least". Real cameras may do worse.
- **Feet cut off by the edge of the picture:** those positions are marked and
  not used in paths, heatmaps or distances.
- **Feet hidden behind something** (a car, a hedge, another person): yardwatch
  can't tell. The bottom of the box is then too high, so the person seems to
  stand further away than they do. Sudden jumps are not counted as walking, but
  smaller ones are, without a warning. Aim the camera so the ground is visible.
- **Sloped or stepped ground** isn't the flat floor you calibrated, so metres
  are off there. So are those of someone jumping or climbing.
- If the tracker swaps two people, their paths swap too.
- If two yardwatch runs start in the same second, they can give a visit the same
  ID. Only the first one's path is kept, and its distance reads "unknown".

### Privacy and deleting

Tracks older than `movement.retention_days` (30) are deleted at the start of a
run and every hour. Pictures and exports you made in `movement/maps/` are not.
To delete everything, stop yardwatch and delete the `movement/` folder. To stop
recording movement, set `movement.enabled: false`. This is a record of people's
movements, so the rules about filming people where you live apply to it as well.

### For developers

`yardwatch.tracks.TrackStore` is the Python API for tracks and distances, keyed
by the visit IDs used in events and reports. Its module docstring documents the
API and how to add a database migration.

```python
from datetime import date
from pathlib import Path
from yardwatch.tracks import TrackStore

with TrackStore(Path("movement")) as store:
    for track in store.tracks(date(2026, 12, 15)):
        d = track.distance()  # d.status: complete, partial, unconfirmed or unknown
        print(track.visit_id, track.start, d.status, d.metres, d.describe())
    print(store.total_distance(["v20261215-140201-3", "v20261215-181010-9"]).metres)
```

## Night vision

**What it can't do:** see in the dark. A webcam like the C920 has no infrared
light or infrared sensor. Software can only brighten what the camera already
caught. If the yard is black to the camera, people in it will be missed.

**What fixes night-time is hardware:**

- **A light on the yard.** A motion-sensor floodlight or a porch light left on
  is the cheapest improvement.
- **An infrared camera.** An outdoor IP camera with built-in infrared LEDs sees
  in full darkness. See [Switching to an RTSP camera](#switching-to-an-rtsp-camera).
  Put it outside: infrared light reflects off window glass.

**What it does:** when the picture is dark, yardwatch softens the sensor noise
and brightens the picture, a little for person detection and more for the
preview. It's on by default and switches itself.

```yaml
night_vision:
  mode: auto               # auto | on | off
  enhance_detection: true  # false = only the preview is brightened
  dark_below: 45           # average brightness, 0 (black) to 255 (white)
  bright_above: 60
  hold_seconds: 5
```

- **Switching:** on after the picture has been below `dark_below` for
  `hold_seconds`, off after it has been above `bright_above` for as long. The
  gap and the wait stop it flipping at dusk or when a car passes. If the
  camera drops out, the wait starts again.
- **Seeing which mode is active:** the preview's status bar shows
  `NIGHT VISION (auto)`. The log has a line at each switch, and every `stats`
  line ends with `night_vision=auto:on` or `auto:off`.
- **Daylight:** with `auto` switched off by daylight, frames go through
  untouched, so detection is exactly as before.
- **A light comes on at night:** detection gets the camera's own picture as soon
  as it's brighter than `bright_above`, without waiting for `hold_seconds`. The
  same goes for `mode: on` in daylight. Only the preview may still be
  brightened a little.
- **Evidence:** clips, snapshots and thumbnails always show what the camera saw,
  never the brightened picture.

### How much it helps

A little. Measured with `yolo26n` at the stock confidence (0.45) on real night
footage, not darkened daylight:

| Test | Off | On |
|---|---|---|
| Labelled people found, street cameras at night (1,319 images, 4,219 people, many small or far away) | 35.5% | 38.7% |
| Detections that match no labelled person, same images | 82 | 93 |
| Person-free parts of night images with a false person (2,500) | 4 | 4 |
| Checks that saw someone in dark video of people walking, running or standing (300 clips, all checks pooled) | 44% | 49% |
| Checks that reported more than one person, same video | 1.36% | 1.54% |
| Walking clips only: share of checks that saw someone, averaged per clip | 54% | 59% |

**False alarms: expect no improvement, and possibly slightly more.** Detections
that match nobody went up from 82 to 93, and checks reporting more than one
person from 1.36% to 1.54%. Some of those may be real people that weren't
labelled, or a second person in the clip, but some are mistakes. The
person-free test showed no increase, but it used still pictures. An alarm needs
several checks in a row, and false alarms over a whole night weren't measured.

How dark it is matters far more than the enhancement. In the dark video clips,
with night vision on:

| Average brightness | Clips | Average share of checks that saw the person |
|---|---|---|
| 20 to 45 | 68 | 91% |
| 10 to 20 | 78 | 79% |
| 5 to 10 | 94 | 39% |
| under 5 | 58 | 15% |

So `yardwatch-check` warns when the picture is below 20. Brightness is only a
rough guide: a small, distant or half-hidden person can be missed in any light.

**How far to trust this:**

- The footage is real, but it isn't from a C920 or your yard. The street
  cameras are better than a webcam, and people in the video are fairly close.
- The test data wasn't fully separate from the data used to choose the settings.
  The street images had been scored once before the last setting (the limit on
  brightening) was changed, and the person-free parts were drawn from all the
  images, including ones used for tuning. The clips were meant to be different
  from the tuning clips, but the saved results don't record which were used.
- The video is only 426 pixels wide, and the noise blur is skipped on pictures
  that small. The blur a 720p webcam gets was tested on still images, never on
  video.

Do a
[walk test](#walk-test-the-end-to-end-check) after dark to find out what your
camera sees.

Also tried, and not used:

- **Local contrast (CLAHE):** added to a near-identical version of the current
  method, it found fewer people (37.3% instead of 38.5%) but also made fewer
  unmatched detections (77 instead of 94; 82 with no enhancement). Finding
  people was given priority.
- **Stronger brightening** found fewer people in the dark video.
- **Averaging several frames** to remove noise found walking and running people
  less often than the current method.

Data: [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) (Jia et al., ICCV 2021,
non-commercial use) and [ARID](https://xuyu0010.github.io/arid) (Xu et al.,
CC BY 4.0). Neither is included here.

## Keeping the Mac awake

```bash
caffeinate -i uv run yardwatch
```

`caffeinate -i` stops the Mac from going to sleep when idle while yardwatch is
running. Notes:

- **Lid closed:** a MacBook sleeps when the lid closes, unless it's on power with
  an external display connected (clamshell mode). Keep the lid open.
- **Display:** add `-d` (`caffeinate -di`) if you also want the screen kept on.
  The program doesn't need it.

## Switching to an RTSP camera

In `config.yaml`:

```yaml
source: "rtsp://user:password@192.168.1.50:554/stream1"
```

The exact path (`/stream1`, `/h264Preview_01_main`, ...) depends on the camera
model; check its manual. Then redraw the areas (`uv run yardwatch-zone`), because
the view is different.

- RTSP runs over TCP by default (`capture.rtsp_transport`), which is more reliable over Wi-Fi.
- Passwords are hidden in the logs.
- If the stream drops, yardwatch reconnects. It waits 1 s, then 2 s, 4 s and so
  on, up to 30 s between tries. Every reconnect is logged.
- An IR-capable outdoor IP camera is the real fix for night-time. A webcam
  behind window glass sees reflections and has no night vision.

## Program logs

- **Console:** human-readable.
- **`logs/yardwatch.log`:** one `key=value` line per event; the file rotates at
  5 MB and the last 5 files are kept.
- **What's logged:** state changes, triggers (with the snapshot path),
  connects/reconnects, and a `stats` line every 30 s with frame rate, inference
  rate and average inference time.

```bash
grep 'msg="trigger' logs/yardwatch.log
```

## Tests

```bash
uv run pytest
```

Covered without a camera:

- the state machine: debounce, miss tolerance, cooldown, no re-trigger, alarm extension
- zone membership: inside, outside, straddling the edge, overlapping named areas
- config round-trip: saving and deleting areas, migrating the old single-zone config
- the alarm loop, using a fake player command
- visits: confirmation, path, debounced area changes, time per area, timeouts
- clip timing: pre/post-roll, merging, splitting, pruning; retention; the report
- a real ffmpeg recording with a synthetic tone in place of the microphone
- the startup area check and the editor, driven by scripted keys and clicks
- floor detection: masks to outlines, cutting and corner edits, and failed or cancelled downloads (with a fake model)
- config bootstrap from the example; the settings-you're-missing list
- `yardwatch-check` steps (recording uses synthetic frames and a tone)
- night vision: switching, daylight left untouched, recorder and snapshots get the original frames
- the walk test end to end on a generated video, and its timeline
- arm/disarm: the main loop with a fake camera and siren, damaged state files, the preview key
- the schedule: ranges over midnight, weekdays, clock changes, manual choices on top of it
- movement: distances for still and walking people of known length, the
  database, its migrations and retention, a killed process, a moved camera, the
  calibration window, maps and exports

## Project layout

```
config.example.yaml         stock settings, copied to config.yaml on first run
config.yaml                 your settings and areas (not in git)
src/yardwatch/
  app.py                    main loop, CLI (yardwatch)
  zone_tool.py              area editor window (yardwatch-zone)
  area_editor.py            what the editor's clicks and keys do, without the window
  floor_finder.py           finds ground surfaces in a frame (used by the editor only)
  polygon.py                masks → small outlines, cutting, corner edits
  startup.py                live keep-or-redraw area check before watching
  report.py                 Markdown activity report (yardwatch-report)
  check.py                  readiness and permission check (yardwatch-check)
  config.py                 pydantic config models, comment-preserving save
  source.py                 camera / RTSP / file sources, reconnect, latest-frame reader
  detector.py               YOLO + ByteTrack → supervision Detections with track IDs
  trackers/bytetrack.yaml   tracker settings (longer lost-track buffer)
  nightvision.py            dark-picture switch and brightening (detection, preview)
  zone.py                   named areas → sv.PolygonZone (BOTTOM_CENTER)
  visits.py                 track IDs → visits, paths, thumbnails, events
  events.py                 JSONL activity log
  movement.py               records positions, live trails
  views.py                  recognises whether the camera still points the same way
  tracks.py                 movement database and its Python API
  floor.py                  feet position, floor calibration maths, distance walked
  calibrate.py              floor calibration window (yardwatch-calibrate)
  movement_map.py           path pictures, heatmaps, exports (yardwatch-map)
  recorder.py               ffmpeg rolling-segment recorder, clips, retention
  state.py                  IDLE/ARMED_CANDIDATE/ALARMING/COOLDOWN state machine
  arming.py                 armed/disarmed state and command (yardwatch-alarm)
  schedule.py               weekly arming schedule, next change
  alarm.py                  Alarm interface, AfplayAlarm, CompositeAlarm, LogAlarm
  annotate.py               preview / snapshot drawing
  logging_setup.py          console + rotating key=value file log
scripts/make_alarm_sound.py siren generator
tests/                      pytest suite (no camera or microphone needed)
```

### Adding another alarm (Telegram, relay siren, ...)

Subclass `yardwatch.alarm.Alarm`. Implement `trigger(event)`, which must return
quickly, so do slow network work in a thread, and `stop()`. Then add it in
`build_alarm()` in `app.py`. `AlarmEvent` carries the time, the number of people
in the zone, and the snapshot path. `CompositeAlarm` keeps one failing sink from
affecting the others.

## Updating

```bash
git pull
uv sync
uv run yardwatch-check
```

`git pull` only updates `config.example.yaml`, never your `config.yaml`. If a
new version adds settings, they run on their defaults, and `yardwatch-check`
lists them so you can copy any you want to change from the example.

## Dependencies and licence

Versions are pinned in `pyproject.toml` / `uv.lock`. `requirements.txt` is
generated with:

```bash
uv export --no-hashes --no-dev --no-emit-project -o requirements.txt
```

**Licence:** yardwatch is released under the [GNU AGPL-3.0](LICENSE), the same
licence as Ultralytics YOLO, which it builds on. If you run a modified version
as a network service, the AGPL requires you to offer its source to its users.
