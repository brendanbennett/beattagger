"""Learned 8-count model: a small dilated-conv network over beat-synchronous features, trained on hand marks.

For every beat it predicts the dancer's count (1..8). A Viterbi over the 8 counts then picks the most likely
sequence where each beat normally advances the count by one and any other step (a phrase shift, an
irregular bar, a grid glitch) costs `net_jump_cost`. Bars, 1/5 states and shifts follow from the counts.

Per-beat inputs (see `beat_inputs`):
  chroma    bass and "other" (piano, horns) constant-Q chroma, separately for the on-beat half and the "and"
            half of each beat, so the tumbao's anticipated roots are visible. Shape-normalised, with the
            energies as separate inputs. Training transposes all of them together (12x augmentation).
  onsets    per-stem onset strength at the four 16ths of the beat (drums split into low/mid/high)
  loudness  per-stem RMS, z-scored per track
  models    the fine-tuned salsa Beat This!'s beat and downbeat activations (its downbeats are the 1s and 5s),
            absolute and relative to neighbours. Nets trained before 2026-12-02 used allin1's and stock Beat
            This!'s instead; a net's info["model_acts"] says which (LEGACY_ACTS when it's missing).
  tempo     log ratio of this beat's length to the median (flags grid glitches)

Inference is pure numpy (the weights live in models/phrase_net.npz); training (`phrase_train.py`) needs torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import beat_sync
from .meter import Bars, beat_downbeat_prob

FPS = 100
FEATURES_VERSION = 2   # needs constant-Q chroma (analysis.FEATURES_VERSION >= 2)
N_CHROMA = 4           # (bass, other) x (on-beat half, "and" half), 12 bins each, first in the input vector
DILATIONS = (1, 2, 4, 8, 16, 32)
MODEL_ACTS = ("bs_beat", "bs_downbeat")                                    # what new nets are trained on
LEGACY_ACTS = ("act_beat", "act_downbeat", "bt_beat", "bt_downbeat")       # allin1 + stock Beat This!


def has_features(track) -> bool:
    return track.meta.get("features_version", 1) >= FEATURES_VERSION and "fr_chroma" in track.arrays


def _half_beat_chroma(chroma: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """(2 stems, 12, T) frame chroma -> (n, 2 stems, 2 halves, 12) mean chroma per half beat."""
    T = chroma.shape[-1]
    n = len(beats)
    period = np.append(np.diff(beats), np.median(np.diff(beats)) if n > 1 else 0.5)
    edges = np.stack([beats, beats + period / 2, beats + period], axis=1)       # (n, 3)
    fr = np.clip(np.round(edges * FPS).astype(int), 0, T)
    cs = np.concatenate([np.zeros((2, 12, 1), np.float32), np.cumsum(chroma.astype(np.float32), axis=-1)], axis=-1)
    out = np.zeros((n, 2, 2, 12), np.float32)
    for h in range(2):
        a, b = fr[:, h], fr[:, h + 1]
        length = np.maximum(b - a, 1)
        out[:, :, h, :] = ((cs[..., b] - cs[..., a]) / length).transpose(2, 0, 1)
    return out


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - np.median(x, axis=0)) / (np.std(x, axis=0) + 1e-6)


def _model_acts(track, beats: np.ndarray, keys=MODEL_ACTS) -> np.ndarray:
    a = track.arrays
    cols = []
    for key in keys:
        act = a.get(key)
        p = beat_downbeat_prob(beats, act) if act is not None else np.zeros(len(beats))
        cols.append(p)
        if key.endswith("downbeat"):
            n = len(p)
            local_max = np.array([p[max(0, j - 8): j + 9].max() for j in range(n)]) if n else p
            cols.append(p / (local_max + 1e-3))
    return np.stack(cols, axis=1)


def beat_inputs(track, beats: np.ndarray, acts=MODEL_ACTS) -> np.ndarray:
    """(n beats, D) float32 network input for these beat times. `acts`: the activation arrays to include (a
    net's `acts`, so older nets get the inputs they were trained on)."""
    beats = np.asarray(beats, dtype=float)
    a = track.arrays
    n = len(beats)
    f = beat_sync(a, beats)
    ch = _half_beat_chroma(np.asarray(a["fr_chroma"], np.float32), beats)        # (n, 2, 2, 12)
    energy = ch.sum(-1)                                                           # (n, 2, 2)
    shape = ch / (energy[..., None] + 0.05)
    log_e = _zscore(np.log(energy.reshape(n, 4) + 1e-3))
    onsets = np.clip(f["f_onsets"].transpose(1, 0, 2).reshape(n, -1), 0, 2)      # (n, 6*4)
    rms = _zscore(np.log(f["f_rms"].T + 1e-4))                                     # (n, 4)
    ibi = np.append(np.diff(beats), np.median(np.diff(beats)))
    tempo = np.log(ibi / np.median(ibi))[:, None]
    x = np.concatenate([shape.reshape(n, N_CHROMA * 12), log_e, onsets, rms, _model_acts(track, beats, acts),
                        np.clip(tempo, -1, 1)], axis=1)
    return np.nan_to_num(x).astype(np.float32)


def transpose(x: np.ndarray, k: int) -> np.ndarray:
    """Roll every chroma block of (..., D) inputs by k semitones."""
    if k % 12 == 0:
        return x
    x = x.copy()
    c = x[..., : N_CHROMA * 12].reshape(x.shape[:-1] + (N_CHROMA, 12))
    x[..., : N_CHROMA * 12] = np.roll(c, k, axis=-1).reshape(x.shape[:-1] + (N_CHROMA * 12,))
    return x


# ---------------------------------------------------------------------------------------------------------
# numpy forward pass (mirrors phrase_train.Net)


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, d: int) -> np.ndarray:
    """'same' dilated conv over time. x (n, Cin), w (Cout, Cin, k) torch layout."""
    k = w.shape[-1]
    pad = d * (k - 1) // 2
    xp = np.pad(x, ((pad, pad), (0, 0)))
    n = len(x)
    out = np.broadcast_to(b, (n, len(b))).copy()
    for j in range(k):
        out += xp[j * d: j * d + n] @ w[:, :, j].T
    return out


@dataclass
class PhraseNet:
    weights: dict[str, np.ndarray]
    mean: np.ndarray
    std: np.ndarray
    info: dict

    @classmethod
    def load(cls, path: Path) -> "PhraseNet":
        import json
        with np.load(path) as z:
            w = {k: z[k] for k in z.files}
        mean, std = w.pop("_mean"), w.pop("_std")
        info = json.loads(bytes(w.pop("_info")).decode())
        return cls(w, mean, std, info)

    @property
    def acts(self) -> tuple[str, ...]:
        return tuple(self.info.get("model_acts", LEGACY_ACTS))

    def log_probs(self, x: np.ndarray) -> np.ndarray:
        """(n, D) inputs -> (n, 8) log P(count = 1..8)."""
        w = self.weights
        h = (x - self.mean) / self.std
        h = h @ w["inp.weight"].T + w["inp.bias"]
        for i, d in enumerate(self.info.get("dilations", DILATIONS)):
            r = np.maximum(h, 0)
            r = np.maximum(_conv(r, w[f"blocks.{i}.conv.weight"], w[f"blocks.{i}.conv.bias"], d), 0)
            h = h + r @ w[f"blocks.{i}.mix.weight"][:, :, 0].T + w[f"blocks.{i}.mix.bias"]
        z = np.maximum(h, 0) @ w["out.weight"].T + w["out.bias"]
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


_cache: dict[str, tuple[float, PhraseNet]] = {}


def load_model(models_dir: Path) -> PhraseNet | None:
    f = models_dir / "phrase_net.npz"
    if not f.exists():
        return None
    m = f.stat().st_mtime
    hit = _cache.get(str(f))
    if hit is None or hit[0] != m:
        _cache[str(f)] = (m, PhraseNet.load(f))
    return _cache[str(f)][1]


# ---------------------------------------------------------------------------------------------------------
# decoding


def decode_counts(logp: np.ndarray, jump_cost: float, forbid: int | None = None) -> tuple[np.ndarray, float]:
    """Viterbi over counts 1..8. Advancing by one is free; any other step costs `jump_cost`.
    `forbid`=i disallows a jump into beat i. Returns (counts 1..8, total cost)."""
    n = len(logp)
    if n == 0:
        return np.zeros(0, int), 0.0
    prev_of = np.roll(np.arange(8), 1)       # the state that advances into s
    cost = -logp[0].copy()
    back = np.zeros((n, 8), dtype=np.int8)
    for i in range(1, n):
        stay = cost[prev_of]                 # advanced normally
        j = int(np.argmin(cost))
        jump = cost[j] + (jump_cost if i != forbid else 1e18)
        use_jump = jump < stay
        back[i] = np.where(use_jump, j, prev_of)
        cost = np.where(use_jump, jump, stay) - logp[i]
    states = np.zeros(n, dtype=int)
    states[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return states + 1, float(cost.min())


def bars_from_counts(beats: np.ndarray, counts: np.ndarray, logp: np.ndarray) -> Bars:
    n = len(counts)
    starts = np.flatnonzero(np.isin(counts, (1, 5)))
    if len(starts) == 0 or starts[0] != 0:
        starts = np.insert(starts, 0, 0)
    lengths = np.diff(np.append(starts, n))
    db = np.exp(logp[:, 0]) + np.exp(logp[:, 4]) if n else np.zeros(0)
    return Bars(starts.astype(int), lengths.astype(int), np.asarray(beats, float), db)
