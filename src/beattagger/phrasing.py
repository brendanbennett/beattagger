"""Salsa 8-count phrasing: which bar is the dancers' "1" vs "5", and where the music shifts.

Model
-----
Every bar gets a hidden state: 0 = first bar of the 8-count (counts 1-4), 1 = second bar (counts 5-8).
Normally states alternate. Repeating a state (or any irregular bar from the meter tracker) is a phrase shift,
which costs `shift_cost`. Each bar also gets a "this bar starts a phrase" score from several cues:

  section   allin1's section-boundary activation at the bar start (sections start on a "1")
  novelty   change in rhythm/harmony features from the 4 bars before to the 4 bars after
  tonic     how much the start of the bar sounds like the home chord (montunos: I on the 1, V on the 5)
  vocal     a vocal entry at the bar start
  downbeat  allin1's downbeat confidence (weight 0 by default)
  pattern   whether the bar's rhythm/harmony looks like the nearby bars labelled "1" or those labelled "5"
            (2-bar clave/montuno/tumbao patterns). Computed iteratively from the previous decode, so it can
            only say "consistent with neighbours" - it locates shifts but doesn't choose the global phase.

All cues are robust z-scored, weighted and summed, then a Viterbi decode picks the states.
Weights live in `PhraseParams` and can be tuned on your labels with `beattagger tune`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from . import config
from .beats import BeatGrid, track_beats
from .features import beat_sync
from .meter import Bars, track_bars
from .store import MissingAnalysis, Track

CUES = ("section", "novelty", "tonic", "vocal", "downbeat", "pattern")


@dataclass
class PhraseParams:
    w_section: float = 1.0
    w_novelty: float = 0.5
    w_tonic: float = 0.6
    w_vocal: float = 0.3
    w_downbeat: float = 0.0
    w_pattern: float = 1.0
    shift_cost: float = 6.0          # penalty for a phrase shift after a normal 4-beat bar
    irregular_shift_cost: float = 0.0  # extra penalty for re-phrasing after a 2/3/5/6-beat bar
    short_bar_cost: float = 16.0     # meter tracker: penalty for a 2- or 3-beat bar
    long_bar_cost: float = 18.0      # meter tracker: penalty for a 5- or 6-beat bar
    pattern_window: int = 8          # bars each side used to build the local "1" and "5" templates
    iterations: int = 3
    beat_source: str = "auto"        # "retrack" (one consistent tempo octave), "allin1"/"raw" (the beat model's own
                                     # beats), or "auto": raw for the fine-tuned salsa model (it follows tempo changes
                                     # and fast tempos that the re-tracker's single octave can't), retrack otherwise
    beat_clean: bool = True          # raw beats: drop spurious extra beats / fill skipped ones in fills and transitions
                                     # that break the surrounding tempo for under ~5 s (beats.regularise)
    max_bpm: float = 320.0           # fastest quarter-note tempo the re-tracker will choose
    octave_ratio: float = 0.5        # how well a double tempo must be supported to be preferred
    floor_bpm: float = 125.0         # keep doubling the re-tracked tempo while it is slower than this
    onset_weight: float = 1.0        # on-beat drum onsets vs. beat activation in the re-tracker
    bar_offset: int = 0              # move every downbeat by N beats ...
    bar_offset_fast: int = 1         # ... or by this many when allin1 tracked at half speed (fast salsa): its
                                     # "downbeat" lands on the conga accent on 8, one beat before the 1
    method: str = "auto"             # "net" (learned counts, phrase_net.py), "cues" (this module's model), or
                                     # "auto": net when models/phrase_net.npz exists and the track has v2 features
    net_jump_cost: float | None = None  # net decoder: cost of any count step other than +1 (shift / odd bar);
                                        # None = the value `train-phrase` picked by cross-validation

    @classmethod
    def load(cls, path: Path | None) -> "PhraseParams":
        if path and path.exists():
            data = json.loads(path.read_text())
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in names})
        return cls()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    def weights(self) -> np.ndarray:
        return np.array([getattr(self, f"w_{c}") for c in CUES])


@dataclass
class Shift:
    bar: int            # index of the bar where the new phrasing starts
    time: float
    expected: int       # count the dancer would be on without the shift
    actual: int         # count the music actually restarts on
    strength: float     # log-likelihood margin vs. the best decode without this shift

    @property
    def kind(self) -> str:
        d = (self.actual - self.expected) % 8
        return {4: "1 bar", 2: "half bar", 6: "half bar"}.get(d, f"{d} beats")


@dataclass
class Phrasing:
    bars: Bars
    states: np.ndarray        # per bar: 0 -> counts 1-4, 1 -> counts 5-8
    counts: np.ndarray        # per beat: dancer count 1..8
    shifts: list[Shift]
    cues: dict[str, np.ndarray]
    score: np.ndarray         # combined per-bar "starts a phrase" score
    phase_margin: float       # how strongly the global 1/5 choice is preferred over its mirror image
    params: PhraseParams = field(default_factory=PhraseParams)
    grid: BeatGrid | None = None

    def count_at(self, t: float) -> int:
        j = int(np.argmin(np.abs(self.bars.beat_times - t)))
        return int(self.counts[j])

    def ones(self) -> np.ndarray:
        """Times of every count "1"."""
        return self.bars.beat_times[self.counts == 1]

    def summary(self, labels: dict | None = None) -> str:
        """Compact text for the PHRASING tag. With the track's `labels`, hand marks overrule the model."""
        shifts = self.shifts if labels is None else marked_shifts(self, labels)
        if not shifts:
            return "steady"
        return "shifts: " + ", ".join(f"{fmt_time(s.time)} ({s.kind})" for s in shifts)


def marked_shifts(ph: Phrasing, labels: dict) -> list[Shift]:
    """The track's shifts with hand marks (Mark page) overruling the model: the marked shifts up to where the marks
    are reviewed, then the model's after that (none if the marks are reviewed to the end). Shifts out of free-tempo
    stretches marked unmetered don't count, as in eval."""
    from .annotation import compute_counts, in_regions, regions_of, shift_mask
    ann = labels.get("annotation") or {}
    if not ann.get("beats"):
        return ph.shifts
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    counts = compute_counts([int(b[1]) for b in ann["beats"]])
    until = float(ann.get("reviewed_until") or 0)
    regions = regions_of(ann)
    hit = shift_mask(beats, counts, regions) & (beats <= until + 1e-6) & ~in_regions(beats, regions)
    marked = [Shift(bar=-1, time=float(beats[i]), expected=int(counts[i - 1] % 8 + 1), actual=int(counts[i]),
                    strength=float("inf")) for i in np.flatnonzero(hit) if i > 0]
    full = until >= beats[-1] - 1
    return marked + ([] if full else [s for s in ph.shifts if s.time > until])


def fmt_time(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


# ---------------------------------------------------------------------------------------------------------
# features


def _robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-9:
        mad = x.std() + 1e-9
    return np.clip((x - med) / mad, -3, 3)


def _unit(v: np.ndarray, axis=-1) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + 1e-9)


def bar_vectors(a: dict, bars: Bars) -> np.ndarray:
    """One feature vector per bar: rhythm pattern per stem + harmony per half bar + loudness."""
    on, ch, rms = a.get("f_onsets"), a.get("f_chroma"), a.get("f_rms")
    n = len(bars)
    if on is None:
        return np.zeros((n, 1))
    vecs = []
    for i in range(n):
        s = bars.starts[i]
        idx = np.arange(s, s + 4)
        idx = idx[idx < on.shape[1]]
        pad = 4 - len(idx)
        o = on[:, idx, :]  # stems, beats, sub
        o = np.pad(o, ((0, 0), (0, pad), (0, 0)))
        o = _unit(o.reshape(o.shape[0], -1)).ravel()
        c = ch[:, idx, :]
        c = np.pad(c, ((0, 0), (0, pad), (0, 0)))
        c = np.stack([c[:, :2].mean(1), c[:, 2:].mean(1)], axis=1)  # [bass/other, half, 12]
        c = _unit(c).ravel()
        r = np.log1p(rms[:, idx].mean(1) * 100) if len(idx) else np.zeros(rms.shape[0])
        vecs.append(np.concatenate([o, 0.7 * c, 0.3 * _unit(r)]))
    return _unit(np.array(vecs))


_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_sum: np.ndarray) -> tuple[int, bool]:
    best, key = -2.0, (0, True)
    for tonic in range(12):
        for major, prof in ((True, _MAJOR), (False, _MINOR)):
            r = np.corrcoef(chroma_sum, np.roll(prof, tonic))[0, 1]
            if r > best:
                best, key = r, (tonic, major)
    return key


def compute_cues(track: Track, feats: dict, bars: Bars, vecs: np.ndarray) -> dict[str, np.ndarray]:
    n = len(bars)
    a = {**track.arrays, **feats}
    beats = bars.beat_times
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    cues: dict[str, np.ndarray] = {}

    # section boundary activation
    seg = a.get("act_segment")
    if seg is not None:
        seg = np.asarray(seg, dtype=float)
        w = int(round(period * 0.5 * 100))
        cues["section"] = np.array([
            seg[max(0, int(t * 100) - w): int(t * 100) + w + 1].max(initial=0) for t in bars.times
        ])
    else:
        cues["section"] = np.zeros(n)

    # checkerboard novelty on the bar self-similarity matrix
    S = vecs @ vecs.T
    K = 4
    nov = np.zeros(n)
    for i in range(n):
        p, f = np.arange(max(0, i - K), i), np.arange(i, min(n, i + K))
        if len(p) and len(f):
            nov[i] = (S[np.ix_(p, p)].mean() + S[np.ix_(f, f)].mean()) / 2 - S[np.ix_(p, f)].mean()
    cues["novelty"] = nov

    # tonic chord at the start of the bar
    ch = a.get("f_chroma")
    if ch is not None and ch.shape[1]:
        tonic, major = estimate_key(ch[1].sum(0) + 0.5 * ch[0].sum(0))
        triad = np.zeros(12)
        triad[[tonic, (tonic + (4 if major else 3)) % 12, (tonic + 7) % 12]] = [1.0, 0.6, 0.8]
        triad = _unit(triad)
        ton = np.zeros(n)
        for i in range(n):
            s = bars.starts[i]
            c = ch[1, s:s + 2].mean(0) + 0.7 * ch[0, s:s + 2].mean(0)
            ton[i] = _unit(c) @ triad
        cues["tonic"] = ton
        track.meta.setdefault("_key", (int(tonic), bool(major)))
    else:
        cues["tonic"] = np.zeros(n)

    # vocal entry
    rms = a.get("f_rms")
    if rms is not None:
        v = np.log(rms[3] + 1e-4)
        voc = np.zeros(n)
        for i in range(1, n):
            s = bars.starts[i]
            voc[i] = max(0.0, v[s:s + 2].mean() - v[max(0, s - 2):s].mean())
        cues["vocal"] = voc
    else:
        cues["vocal"] = np.zeros(n)

    cues["downbeat"] = bars.downbeat_prob[bars.starts]
    return {k: _robust_z(v) for k, v in cues.items()}


def pattern_cue(vecs: np.ndarray, states: np.ndarray, regular: np.ndarray, W: int) -> np.ndarray:
    n = len(vecs)
    out = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - W), min(n, i + W + 1)
        idx = np.array([j for j in range(lo, hi) if j != i and regular[j]])
        if len(idx) < 4:
            continue
        A = idx[states[idx] == 0]
        B = idx[states[idx] == 1]
        if len(A) == 0 or len(B) == 0:
            continue
        ta, tb = _unit(vecs[A].mean(0)), _unit(vecs[B].mean(0))
        out[i] = vecs[i] @ ta - vecs[i] @ tb
    return _robust_z(out)


# ---------------------------------------------------------------------------------------------------------
# decoding


def _viterbi(score: np.ndarray, regular: np.ndarray, p: PhraseParams, forbid: int | None = None):
    """Returns (states, total cost). `forbid`=i disallows a shift into bar i (for measuring shift strength)."""
    n = len(score)
    emit = np.stack([-score / 2, score / 2], axis=1)  # cost of state 0 ("1") / state 1 ("5")
    cost = emit[0].copy()
    back = np.zeros((n, 2), dtype=np.int8)
    INF = 1e18
    for i in range(1, n):
        new = np.zeros(2)
        for s in (0, 1):
            if regular[i - 1] or i - 1 == 0:
                trans = np.array([0.0, 0.0])
                trans[s] = p.shift_cost if i != forbid else INF       # same state again = shift
                trans[1 - s] = 0.0
                if i - 1 == 0 and not regular[0]:                     # pickup bar: free
                    trans[:] = 0.0
            else:  # after an irregular bar, either state is fine (one of them is a re-phrase)
                trans = np.array([p.irregular_shift_cost, p.irregular_shift_cost])
            c = cost + trans
            back[i, s] = int(np.argmin(c))
            new[s] = c.min() + emit[i, s]
        cost = new
    states = np.zeros(n, dtype=int)
    states[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return states, float(cost.min())


def _counts(bars: Bars, states: np.ndarray) -> np.ndarray:
    counts = np.zeros(len(bars.beat_times), dtype=int)
    for i in range(len(bars)):
        s, L = bars.starts[i], bars.lengths[i]
        regular = L == 4 or i == len(bars) - 1
        if i == 0 and L < 4 and len(bars) > 1:  # pickup: count backwards into the next bar's "1"/"5"
            base = (4 * states[1] - L) % 8 + 1
        elif regular or i == 0:
            base = 1 + 4 * states[i]
        else:  # irregular bar: keep counting from the previous bar
            base = counts[s - 1] % 8 + 1 if s > 0 else 1
        counts[s:s + L] = (base - 1 + np.arange(L)) % 8 + 1
    return counts


def analyse_phrasing(track: Track, params: PhraseParams | None = None, *, downbeat_offset: int | None = None,
                     allow_irregular: bool = True, net=None) -> Phrasing:
    """`net`: a phrase_net.PhraseNet to use instead of the saved one (cross-validation)."""
    p = params or PhraseParams()
    a = track.arrays
    labels = track.labels
    if downbeat_offset is None:
        downbeat_offset = int(labels.get("downbeat_offset", 0))

    grid = beat_grid(track, p)
    if p.method != "cues":
        from . import phrase_net
        net = net or phrase_net.load_model(config.home() / "models")
        if net is not None and phrase_net.has_features(track):
            return _net_phrasing(track, p, grid, net, downbeat_offset)
        if p.method == "net":
            raise MissingAnalysis(f"{track.name}: no trained phrase model or features too old "
                                  "(run `beattagger features` and `beattagger train-phrase`)")
    feats = beat_sync(a, grid.beats)
    bars = track_bars(grid.beats, track.act("downbeat"), fixed_downbeats=track.model_downbeats,
                      short_bar_cost=p.short_bar_cost, long_bar_cost=p.long_bar_cost,
                      allow_irregular=allow_irregular)
    # bar_offset_fast corrects an allin1 habit (see PhraseParams); Beat This!'s downbeats don't need it.
    fast = grid.factor >= 1.5 and config.BEAT_MODEL == "allin1"
    offset = downbeat_offset + (p.bar_offset_fast if fast else p.bar_offset)
    if offset:
        bars = _offset_bars(bars, offset)
    n = len(bars)
    if n < 3:
        return Phrasing(bars, np.zeros(n, int), _counts(bars, np.zeros(n, int)), [], {}, np.zeros(n), 0.0, p, grid)

    vecs = bar_vectors(feats, bars)
    cues = compute_cues(track, feats, bars, vecs)
    regular = bars.lengths == 4
    regular[-1] = True
    w = p.weights()

    cues["pattern"] = np.zeros(n)
    states = None
    for it in range(max(1, p.iterations)):
        if states is not None and p.w_pattern:
            cues["pattern"] = pattern_cue(vecs, states, regular, p.pattern_window)
        score = sum(w[k] * cues[c] for k, c in enumerate(CUES))
        states, total = _viterbi(score, regular, p)

    counts = _counts(bars, states)
    shifts = []
    for i in range(1, n):
        s = bars.starts[i]
        expected = counts[s - 1] % 8 + 1
        if counts[s] != expected:
            if bars.lengths[i - 1] != 4:  # caused by an irregular bar: evidence comes from the meter tracker
                alt = total + float("nan")
            else:
                _, alt = _viterbi(score, regular, p, forbid=i)
            shifts.append(Shift(bar=i, time=float(bars.beat_times[s]), expected=int(expected),
                                actual=int(counts[s]), strength=float(alt - total)))
    signs = np.where(states == 0, 1.0, -1.0)
    phase_margin = float((signs * score).sum())
    return Phrasing(bars, states, counts, shifts, cues, score, phase_margin, p, grid)


def _net_phrasing(track: Track, p: PhraseParams, grid: BeatGrid, net, downbeat_offset: int = 0) -> Phrasing:
    from . import phrase_net
    beats = grid.beats
    logp = net.log_probs(phrase_net.beat_inputs(track, beats, net.acts))
    if downbeat_offset:  # manual correction: the 1 is `downbeat_offset` beats later than predicted
        logp = np.roll(logp, downbeat_offset, axis=1)
    jump = p.net_jump_cost if p.net_jump_cost is not None else float(net.info.get("jump_cost", 8.0))
    counts, total = phrase_net.decode_counts(logp, jump)
    bars = phrase_net.bars_from_counts(beats, counts, logp)
    n = len(bars)
    states = (counts[bars.starts] == 5).astype(int)
    if n > 1 and counts[0] not in (1, 5):  # pickup bar: name it after the bar it leads into
        states[0] = 1 - states[1]
    shifts = []
    for i in np.flatnonzero(counts[1:] != counts[:-1] % 8 + 1) + 1:
        _, alt = phrase_net.decode_counts(logp, jump, forbid=int(i))
        bar = int(np.searchsorted(bars.starts, i, side="right") - 1)
        shifts.append(Shift(bar=bar, time=float(beats[i]), expected=int(counts[i - 1] % 8 + 1),
                            actual=int(counts[i]), strength=float(alt - total)))
    idx = np.arange(len(counts))
    mirror = (counts + 3) % 8               # the same counts with 1 and 5 swapped (0-based)
    phase_margin = float((logp[idx, counts - 1] - logp[idx, mirror]).sum())
    at = bars.starts
    cues = {"net_1": logp[at, 0], "net_5": logp[at, 4]}
    score = logp[at, 0] - logp[at, 4]
    return Phrasing(bars, states, counts, shifts, cues, score, phase_margin, p, grid)


def beat_grid(track: Track, p: PhraseParams | None = None) -> BeatGrid:
    """Beat times used for everything downstream. A label {"bpm": N} forces the tempo octave."""
    p = p or PhraseParams()
    lab_bpm = track.labels.get("bpm")
    mb = track.model_beats
    a_bpm = 60 / np.median(np.diff(mb)) if len(mb) > 1 else None
    factor = (lab_bpm / a_bpm) if (lab_bpm and a_bpm) else None
    source = p.beat_source
    if source == "auto":  # a bpm label needs the re-tracker to force the octave
        source = "raw" if config.BEAT_MODEL == "salsa" and not factor else "retrack"
    return track_beats(track.arrays, mb, act_beat=track.act("beat"), max_bpm=p.max_bpm,
                       octave_ratio=p.octave_ratio, floor_bpm=p.floor_bpm, onset_weight=p.onset_weight, tempo_factor=factor,
                       source=source, clean=p.beat_clean)


def _offset_bars(bars: Bars, k: int) -> Bars:
    """Manually move every downbeat k beats later (negative = earlier)."""
    n = len(bars.beat_times)
    starts = bars.starts + k
    starts = starts[(starts >= 0) & (starts < n)]
    if len(starts) == 0 or starts[0] != 0:
        starts = np.insert(starts, 0, 0)
    lengths = np.diff(np.append(starts, n))
    return Bars(starts, lengths, bars.beat_times, bars.downbeat_prob)


# ---------------------------------------------------------------------------------------------------------
# evaluation against labels


def evaluate(ph: Phrasing, labels: dict, tol_bars: int = 2) -> dict:
    """labels: {"ones": [t...], "shifts": [t...] | absent, "no_shifts": bool, "unmetered": [[a, b]...]}

    Predicted shifts inside (or within `tol_bars` of) an unmetered region aren't counted: the grid has to
    restart somewhere after free tempo, and that restart isn't a phrase shift.
    For hand-marked tracks, predicted shifts after `reviewed_until` aren't counted either: that part hasn't
    been checked. A prediction just past it can still match a true shift just before it.
    """
    out = {}
    ones = labels.get("ones") or []
    if ones:
        out["ones_correct"] = sum(ph.count_at(t) == 1 for t in ones)
        out["ones_total"] = len(ones)
    if "shifts" in labels or labels.get("no_shifts"):
        truth = list(labels.get("shifts") or [])
        bar_len = 4 * float(np.median(np.diff(ph.bars.beat_times)))
        tol = tol_bars * bar_len
        regions = labels.get("unmetered") or []
        cand = [s.time for s in ph.shifts if not any(a - tol <= s.time <= b + tol for a, b in regions)]
        until = float((labels.get("annotation") or {}).get("reviewed_until") or 0) or float("inf")
        pred = [p for p in cand if p <= until or any(abs(p - t) <= tol for t in truth)]
        matched_t = sum(any(abs(p - t) <= tol for p in cand) for t in truth)
        matched_p = sum(any(abs(p - t) <= tol for t in truth) for p in pred)
        out.update(shift_tp=matched_t, shift_truth=len(truth), shift_pred=len(pred), shift_pred_ok=matched_p)
    return out
