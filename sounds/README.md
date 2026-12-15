# Alarm sound

`alarm.wav` is a generated siren, the fast "yelp" style. Copies of the styles ship with it:

| File | Sound |
|---|---|
| `alarm.wav` | **yelp** (the one in use) |
| `alarm_yelp.wav` | **yelp**: fast urgent sweep, 700–1600 Hz |
| `alarm_hilo.wav` | **hilo**: European two-tone, 650/950 Hz |

The slow **wail** (600–1400 Hz) isn't shipped; generate it with `--style wail`.

To use another one, point `alarm.sound_file` in `config.yaml` at it. To change a
siren (pitch, speed, length), edit and rerun the generator:

```bash
uv run python scripts/make_alarm_sound.py --style yelp -o sounds/alarm.wav
```

You can also use your own file. Any format `afplay` can play works: WAV, MP3,
AIFF, M4A/AAC, CAF. A short clip is fine, because it loops until
`alarm.duration_seconds` runs out.

**Careful when previewing.** These files are mastered close to maximum
loudness. Turn the Mac's volume down first, or pass a low `-v`:

```bash
afplay -v 0.1 sounds/alarm.wav
```
