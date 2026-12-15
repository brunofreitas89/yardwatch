"""Generate a loud, loopable siren WAV for yardwatch (numpy + stdlib only).

    uv run python scripts/make_alarm_sound.py                    # -> sounds/alarm.wav
    uv run python scripts/make_alarm_sound.py --style yelp       # faster police-style yelp
    uv run python scripts/make_alarm_sound.py --style wail --seconds 6 -o sounds/wail.wav

Styles:
  wail  slow rising/falling sweep (classic air-raid / burglar siren)
  yelp  fast sweep, more urgent
  hilo  two-tone alternating (European style)

The file is a whole number of siren cycles with 5 ms fades at each end, so it
loops without clicks when afplay restarts it.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44_100
STYLES = {
    # name: (low Hz, high Hz, cycle seconds)
    "wail": (600.0, 1400.0, 2.0),
    "yelp": (700.0, 1600.0, 0.35),
    "hilo": (650.0, 950.0, 1.0),
}


def frequency_curve(style: str, t: np.ndarray) -> np.ndarray:
    low, high, period = STYLES[style]
    phase = (t % period) / period
    if style == "hilo":
        return np.where(phase < 0.5, high, low)
    # Rise for 70% of the cycle, fall for 30%: sounds more like a real siren.
    shape = np.where(phase < 0.7, phase / 0.7, (1 - phase) / 0.3)
    return low + (high - low) * shape


def make_siren(style: str, seconds: float) -> np.ndarray:
    period = STYLES[style][2]
    cycles = max(1, round(seconds / period))
    n = int(round(cycles * period * SAMPLE_RATE))
    t = np.arange(n) / SAMPLE_RATE
    freq = frequency_curve(style, t)
    # Integrate frequency -> phase, so sweeps are smooth (no clicks).
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    # Fundamental + odd harmonics = buzzy, piercing tone, then soft-clip for loudness.
    raw = np.sin(phase) + 0.45 * np.sin(3 * phase) + 0.2 * np.sin(5 * phase)
    signal = np.tanh(2.5 * raw)
    signal /= np.max(np.abs(signal))
    fade = int(0.005 * SAMPLE_RATE)  # avoid a click each time afplay restarts the file
    ramp = np.linspace(0.0, 1.0, fade)
    signal[:fade] *= ramp
    signal[-fade:] *= ramp[::-1]
    return (signal * 0.97 * 32767).astype(np.int16)  # ~-0.3 dBFS, no clipping


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--style", choices=STYLES, default="wail")
    p.add_argument("--seconds", type=float, default=4.0, help="approximate clip length (it loops)")
    p.add_argument("-o", "--output", type=Path, default=Path(__file__).resolve().parents[1] / "sounds" / "alarm.wav")
    args = p.parse_args()

    samples = make_siren(args.style, args.seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    print(f"wrote {args.output} ({len(samples) / SAMPLE_RATE:.2f}s, style={args.style})")


if __name__ == "__main__":
    main()
