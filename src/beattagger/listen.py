"""Render the music with a click track so beats / downbeats / 8-counts can be checked by ear."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import audio

SR = audio.SR

# (frequency Hz, gain, length s) per click type
CLICKS = {
    "one": (1760.0, 0.9, 0.09),     # count 1 of the 8-count
    "five": (1175.0, 0.6, 0.07),    # count 5
    "bar": (1175.0, 0.6, 0.07),     # downbeat (bars mode)
    "beat": (700.0, 0.3, 0.04),     # other beats
    "odd": (440.0, 0.7, 0.12),      # beats of an irregular bar
    "shift": (2637.0, 0.8, 0.25),   # phrase shift marker (long high ping)
}


def _click(freq: float, gain: float, length: float) -> np.ndarray:
    t = np.arange(int(SR * length)) / SR
    env = np.exp(-t / (length / 5)) * np.minimum(1.0, t * SR / 40)
    return (gain * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def click_events(phrasing=None, *, beats: np.ndarray, downbeats: np.ndarray | None = None,
                 mode: str = "counts") -> list[tuple[float, str]]:
    """mode: counts (1 / 5 / beat / irregular, from the phrasing model), bars (raw allin1 downbeats), beats."""
    ev: list[tuple[float, str]] = []
    if mode == "beats" or (mode == "counts" and phrasing is None and downbeats is None):
        return [(t, "beat") for t in beats]
    if mode == "bars" or phrasing is None:
        db = set(np.round(np.asarray(downbeats), 3))
        return [(t, "bar" if round(t, 3) in db else "beat") for t in beats]
    bars = phrasing.bars
    odd_beats = set()
    for i in bars.irregular():
        odd_beats.update(range(bars.starts[i], bars.starts[i] + bars.lengths[i]))
    for j, t in enumerate(bars.beat_times):
        c = phrasing.counts[j]
        kind = "odd" if j in odd_beats else "one" if c == 1 else "five" if c == 5 else "beat"
        ev.append((float(t), kind))
    for s in phrasing.shifts:
        ev.append((s.time, "shift"))
    return ev


def render(path: Path, events: list[tuple[float, str]], *, start: float = 0.0, duration: float | None = None,
           music_gain: float = 0.6, click_gain: float = 1.0, clicks_only_side: bool = False) -> np.ndarray:
    music = audio.decode(path, start=start, duration=duration) * music_gain
    out = music.copy()
    bank = {k: _click(*v) for k, v in CLICKS.items()}
    for t, kind in events:
        i = int(round((t - start) * SR))
        c = bank[kind] * click_gain
        if i < 0 or i >= len(out):
            continue
        seg = c[: len(out) - i]
        if clicks_only_side:  # clicks in the right ear only, music in both
            out[i:i + len(seg), 1] += seg
        else:
            out[i:i + len(seg)] += seg[:, None]
    peak = np.abs(out).max()
    if peak > 0.99:
        out *= 0.99 / peak
    return out


def play(samples: np.ndarray, title: str = "beattagger") -> None:
    player = shutil.which("ffplay")
    if not player:
        raise SystemExit("ffplay not found; use --out FILE to write the result instead")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        audio.encode(samples, Path(f.name))
        # ffplay window: space = pause, left/right = seek 10s, q = quit
        subprocess.run([player, "-hide_banner", "-loglevel", "error", "-autoexit",
                        "-window_title", title, "-showmode", "1", f.name])
