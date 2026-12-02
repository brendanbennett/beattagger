"""Beat re-tracking at a consistent tempo octave.

allin1 (trained on pop) often tracks fast salsa at half or quarter speed and can switch between octaves
mid-song. Here we:
  1. pick one tempo octave for the whole track from the periodicity of allin1's beat activation
     (the fastest periodicity that is still well supported, capped at `max_bpm`), then double it while it is
     below `floor_bpm`: on fast salsa both models often fire only every other beat, so the activation has
     no periodicity at the real tempo at all and only a prior can recover it,
  2. follow local tempo drift around that octave with a windowed autocorrelation,
  3. place beats with a dynamic-programming tracker (Ellis 2007) on beat activation + stem onsets.
Pure numpy, so it runs anywhere from the cached analysis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 100


@dataclass
class BeatGrid:
    beats: np.ndarray
    bpm: float           # quarter-note tempo of the grid (grid_tempo)
    source: str          # "retrack" or "allin1"
    factor: float = 1.0  # grid tempo / allin1 tempo, e.g. 2.0 when allin1 tracked half notes


def typical_ibi(ibi: np.ndarray) -> float:
    """Mean beat interval, ignoring intervals more than 25% off the median (extra or missing beats).
    Beat times are 20 ms frames, so the mean is needed for precision; the median alone jumps a frame at a time
    (176.5, 187.5, 200 bpm...)."""
    m = float(np.median(ibi))
    ok = np.abs(ibi / m - 1) < 0.25
    return float(ibi[ok].mean()) if ok.any() else m


def grid_tempo(beats: np.ndarray) -> float:
    return 60 / typical_ibi(np.diff(beats)) if len(beats) > 1 else float("nan")


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / (np.percentile(x, 99) + 1e-9)


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return ac / (ac[0] + 1e-9)


def _windowed_ac(x: np.ndarray, max_lag: int, win: int = 1200, hop: int = 600) -> np.ndarray:
    """Mean of local autocorrelations (robust to tempo drift and sections without drums)."""
    acs = [_autocorr(x[s:s + win], max_lag) for s in range(0, max(1, len(x) - win + 1), hop)]
    return np.mean(acs, axis=0)


def _peak_near(ac: np.ndarray, lag: float, tol: float = 0.08) -> tuple[float, float]:
    lo, hi = int(np.floor(lag * (1 - tol))), int(np.ceil(lag * (1 + tol)))
    lo, hi = max(lo, 1), min(hi, len(ac) - 1)
    if hi <= lo:
        return lag, 0.0
    i = lo + int(np.argmax(ac[lo:hi + 1]))
    return float(i), float(ac[i])


def choose_period(act_beat: np.ndarray, *, max_bpm: float = 320.0, min_bpm: float = 50.0,
                  octave_ratio: float = 0.5, floor_bpm: float = 0.0) -> tuple[float, dict]:
    """Global beat period (frames). Starts from the strongest periodicity, then moves to the double tempo
    as long as that is still supported by at least `octave_ratio` of the slower one's autocorrelation,
    and after that keeps doubling (unsupported) while the tempo is below `floor_bpm`."""
    max_lag = int(FPS * 60 / min_bpm)
    ac = _windowed_ac(_norm(act_beat), max_lag)
    lo = int(FPS * 60 / max_bpm)
    region = ac[lo:]
    # local maxima only
    peaks = [lo + i for i in range(1, len(region) - 1) if region[i] >= region[i - 1] and region[i] >= region[i + 1]]
    if not peaks:
        return FPS * 60 / 120.0, {"ac": ac}
    best = max(peaks, key=lambda i: ac[i])
    period, strength = float(best), float(ac[best])
    trail = [(period, strength)]
    while period / 2 >= lo:
        p2, s2 = _peak_near(ac, period / 2)
        if s2 >= octave_ratio * strength and s2 > 0.05:
            period, strength = p2, s2
            trail.append((period, strength))
        else:
            break
    while floor_bpm and FPS * 60 / period < floor_bpm and period / 2 >= lo:
        period /= 2
        trail.append((period, float("nan")))
    return period, {"ac": ac, "trail": trail}


def local_periods(novelty: np.ndarray, period: float, win: int = 1200, hop: int = 300,
                  tol: float = 0.12) -> np.ndarray:
    """Per-frame beat period, following drift within +-tol of the global period."""
    T = len(novelty)
    max_lag = int(period * (1 + tol)) + 2
    centers, values = [], []
    for s in range(0, max(1, T - win + 1), hop):
        ac = _autocorr(novelty[s:s + win], max_lag)
        lag, strength = _peak_near(ac, period, tol)
        # refine with parabolic interpolation
        i = int(lag)
        if 1 <= i < len(ac) - 1:
            a, b, c = ac[i - 1], ac[i], ac[i + 1]
            d = (a - c) / (2 * (a - 2 * b + c) + 1e-12)
            lag = i + float(np.clip(d, -0.5, 0.5))
        if strength > 0.05:
            centers.append(s + win / 2)
            values.append(lag)
    if not values:
        return np.full(T, period)
    v = np.array(values)
    # median-smooth to remove octave slips / outliers
    k = 3
    sm = np.array([np.median(v[max(0, i - k): i + k + 1]) for i in range(len(v))])
    return np.interp(np.arange(T), centers, sm)


def dp_track(novelty: np.ndarray, periods: np.ndarray, tightness: float = 300.0) -> np.ndarray:
    """Ellis-style dynamic programming beat tracker with a time-varying target period (frames)."""
    T = len(novelty)
    score = novelty.astype(float).copy()
    back = np.full(T, -1, dtype=int)
    for t in range(T):
        P = periods[t]
        lo, hi = int(t - 1.5 * P), int(t - 0.67 * P)
        if hi < 0:
            continue
        lo = max(lo, 0)
        prev = np.arange(lo, hi + 1)
        pen = -tightness * np.log((t - prev) / P) ** 2
        cand = score[prev] + pen
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] += cand[j]
            back[t] = prev[j]
    # end on the best-scoring frame in the last period
    tail = int(max(1, periods[-1]))
    t = T - tail + int(np.argmax(score[T - tail:]))
    beats = [t]
    while back[t] >= 0:
        t = back[t]
        beats.append(t)
    return np.array(beats[::-1], dtype=float) / FPS


def _align(beats: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Onset envelopes peak slightly after the attack: shift the grid by the median offset to allin1's beats
    (which are trained on annotated beat positions), using only reference beats close to a grid beat."""
    if len(beats) < 4 or len(ref) < 4:
        return beats
    ibi = float(np.median(np.diff(beats)))
    j = np.clip(np.searchsorted(beats, ref), 1, len(beats) - 1)
    near = np.where(np.abs(ref - beats[j - 1]) < np.abs(ref - beats[j]), beats[j - 1], beats[j])
    d = ref - near
    d = d[np.abs(d) < 0.2 * ibi]
    if len(d) < 8:
        return beats
    return beats + float(np.median(d))


# Which stems mark the beat itself. In salsa the bass (tumbao) and piano (montuno) play on the "ands",
# while cowbell / bongo / conga hits (mid and high drum bands) sit on the beat, so they get the weight.
ONSET_ROWS = ("bass", "drums_low", "drums_mid", "drums_high", "other", "vocals")
DEFAULT_ROW_WEIGHTS = {"drums_mid": 1.0, "drums_high": 1.0, "drums_low": 0.3}


def pulse_envelope(onsets: np.ndarray, row_weights: dict | None = None) -> np.ndarray:
    w = row_weights or DEFAULT_ROW_WEIGHTS
    env = np.zeros(onsets.shape[-1])
    for name, wt in w.items():
        if name in ONSET_ROWS and ONSET_ROWS.index(name) < len(onsets):
            env += wt * _norm(onsets[ONSET_ROWS.index(name)])
    return np.clip(env / max(sum(abs(v) for v in w.values()), 1e-9), 0, None)


def track_beats(arrays: dict, model_beats: np.ndarray, *, act_beat: np.ndarray | None = None,
                max_bpm: float = 320.0, octave_ratio: float = 0.5, floor_bpm: float = 0.0,
                onset_weight: float = 0.5, tempo_factor: float | None = None,
                source: str = "retrack", row_weights: dict | None = None) -> BeatGrid:
    """`model_beats` / `act_beat`: the beat model's own beats and activation (allin1's by default).
    source "allin1" (or "raw") returns the model's beats unchanged."""
    allin1_beats = np.asarray(model_beats, dtype=float)
    a_bpm = 60 / np.median(np.diff(allin1_beats)) if len(allin1_beats) > 1 else float("nan")
    act = act_beat if act_beat is not None else arrays.get("act_beat")
    if source in ("allin1", "raw") or act is None:
        return BeatGrid(allin1_beats, grid_tempo(allin1_beats), "allin1")
    act = np.asarray(act, dtype=float)
    if tempo_factor:  # manual override: a multiple of allin1's tempo
        period = FPS * 60 / (a_bpm * tempo_factor)
    else:
        period, _ = choose_period(act, max_bpm=max_bpm, octave_ratio=octave_ratio, floor_bpm=floor_bpm)
    nov = _norm(act)
    on = arrays.get("fr_onsets")
    if on is not None and onset_weight:
        nov = nov + onset_weight * pulse_envelope(np.asarray(on, dtype=float), row_weights)[: len(nov)]
    periods = local_periods(nov, period)
    beats = dp_track(nov, periods)
    beats = _align(beats, allin1_beats)
    bpm = grid_tempo(beats)
    return BeatGrid(beats, float(bpm), "retrack", float(bpm / a_bpm) if a_bpm == a_bpm else 1.0)
