"""How sure the models are about a track, so the least certain ones can be checked by hand first.

Two scores, each "the fraction of the track the model is sure about" (0..1):

  beat    share of grid beats where the beat model's own activation is at least BEAT_ACT (the grid is
          interpolated or fighting the model elsewhere)
  count   share of beats where the 8-count net clearly prefers its counts over the same counts with 1 and 5
          swapped: the per-beat log-ratio, averaged over WINDOW beats (4 eight-counts), is at least MARGIN.
          The remaining errors are mostly 1-vs-5 swaps over whole sections, which is what this catches.
          None when the 8-count net can't be used (no trained model, or features too old).

`weak_at` is the time of the least certain spot, for jumping straight to it on the Mark page (`beat_weak_at` and
`count_weak_at`: the same for each score on its own).

It also keeps what the Tag page needs without re-running the phrasing: `shifts` (how many 8-count resets) and
`grid_bpm` (the tempo of the beat grid). Hand marks overrule the model's shifts (apply_marks); a track marked to the
end is `checked`, and its comment keywords say sure whatever the model scores were.

The same cache also carries measures of the track itself (not of the models), shown as extra columns:

  tempo_change  the largest sustained tempo change, as local tempo / main tempo - 1 (+1.0 = twice as fast,
                -0.5 = half), with change_at its time. Local tempo is the typical beat interval over CHANGE_WINDOW
                seconds, so it has to hold for over half that window to count: an odd bar (a 9/8, a stop) doesn't,
                while a section where the grid doubles or halves its beats, a faster ending, or a cha-cha into salsa
                does. Pauses (no beat for GAP s) and the first/last half-window are skipped. Steady tracks stay
                within ~5%; live drift and loose intros reach ~10-15%; grid errors and real time changes are 25%+.

Computing one track takes ~0.4 s, so results are cached in BEATTAGGER_HOME/certainty.json, keyed on the
modification times of everything they depend on (analysis, labels, models, beat model, params).
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import config
from .beats import grid_tempo, typical_ibi

VERSION = 9
BEAT_ACT = 0.5
WINDOW = 32
MARGIN = 4.0
CHANGE_WINDOW = 10.0
GAP = 2.0

# Cut-offs for the comment keywords (tags.KEYWORDS), from the 31 marked tracks: every track with real 8-count
# errors scored count < 0.90; only a grid with a real beat error scored beat < 0.95; tempo changes of 25%+ are
# doubled/halved grid sections or real time changes, below that it's drift and loose intros.
COUNT_SURE = 0.90
BEAT_SURE = 0.95
TEMPO_CHANGE = 0.25


def keywords(cert: dict) -> list[str]:
    """Comment keywords for smart playlists, from compute()'s result. A score that couldn't be computed gets no
    keyword."""
    out = [] if cert.get("shifts") is None else ["phr-steady" if not cert["shifts"] else "phr-shifts"]
    if cert.get("checked"):  # every beat and count checked by hand on the Mark page
        return out + ["cnt-sure", "beat-sure"] + _tempo_kw(cert)
    if cert.get("count") is not None:
        out.append("cnt-sure" if cert["count"] >= COUNT_SURE else "cnt-unsure")
    if cert.get("beat") is not None:
        out.append("beat-sure" if cert["beat"] >= BEAT_SURE else "beat-unsure")
    return out + _tempo_kw(cert)


def _tempo_kw(cert: dict) -> list[str]:
    if cert.get("tempo_change") is None:
        return []
    return ["tempo-change" if abs(cert["tempo_change"]) >= TEMPO_CHANGE else "tempo-steady"]


def apply_marks(out: dict, labels: dict) -> dict:
    """Marks reviewed to the end (Mark page) make the track `checked`: the comment keywords then say sure, and the
    tempo change and grid tempo (for the BPM estimate) are measured on the marked beats. (The shift count already
    follows the marks: marked_shifts.)"""
    ann = labels.get("annotation") or {}
    if not ann.get("beats"):
        return out
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    if len(beats) and float(ann.get("reviewed_until") or 0) >= beats[-1] - 1:
        out["checked"] = True
        out |= tempo_change(beats)
        bpm = grid_tempo(beats)
        if np.isfinite(bpm):
            out["grid_bpm"] = round(float(bpm), 2)
    return out


def tempo_change(beats: np.ndarray) -> dict:
    out: dict = {"tempo_change": None, "change_at": None}
    ibi = np.diff(beats)
    if len(ibi) < 8:
        return out
    mid = (beats[1:] + beats[:-1]) / 2
    main = typical_ibi(ibi)
    played = ibi <= GAP
    h = CHANGE_WINDOW / 2
    lo, hi = np.searchsorted(mid, mid - h), np.searchsorted(mid, mid + h)
    best, at = 0.0, None
    for j, (a, b) in enumerate(zip(lo, hi)):
        if mid[j] - h < beats[0] or mid[j] + h > beats[-1]:
            continue
        x = ibi[a:b][played[a:b]]
        if len(x) < 6:
            continue
        r = np.log(main / typical_ibi(x))
        if abs(r) > abs(best):
            best, at = r, float(mid[j])
    out["tempo_change"] = round(float(np.expm1(best)), 4)
    out["change_at"] = None if at is None else round(at, 2)
    return out


def model_scores(track, params):
    """The part of compute() that doesn't depend on hand marks: (scores, the model's Phrasing). finish() adds the
    marks, so the Mark page can preview unsaved marks without re-running the models."""
    from . import phrase_net
    from .meter import beat_downbeat_prob
    from .phrasing import analyse_phrasing

    ph = analyse_phrasing(track, params)
    beats = ph.bars.beat_times
    out: dict = {"beat": None, "count": None, "weak_at": None, "beat_weak_at": None, "count_weak_at": None,
                 "grid_bpm": round(float(ph.grid.bpm), 2) if ph.grid and np.isfinite(ph.grid.bpm) else None}
    if len(beats) < 8:
        return out, ph
    out |= tempo_change(beats)
    act = track.act("beat")
    if act is not None:
        p = beat_downbeat_prob(beats, act)
        ok = p >= BEAT_ACT
        out["beat"] = round(float(ok.mean()), 3)
        if not ok.all():
            # middle of the densest run of weak beats
            weak = np.convolve(~ok, np.ones(16), mode="same")
            out["beat_weak_at"] = round(float(beats[int(np.argmax(weak))]), 2)

    net = phrase_net.load_model(config.home() / "models")
    if ph.params.method != "cues" and net is not None and phrase_net.has_features(track):
        logp = net.log_probs(phrase_net.beat_inputs(track, beats, net.acts))
        off = int(track.labels.get("downbeat_offset", 0))
        if off:
            logp = np.roll(logp, off, axis=1)
        c = ph.counts - 1
        idx = np.arange(len(c))
        r = logp[idx, c] - logp[idx, (c + 4) % 8]
        w = min(WINDOW, len(r))
        local = np.convolve(r, np.ones(w) / w, mode="same")
        out["count"] = round(float(np.mean(local >= MARGIN)), 3)
        out["weak_at"] = out["count_weak_at"] = round(float(beats[int(np.argmin(local))]), 2)
    if out["beat_weak_at"] is not None and (out["count"] is None or out["beat"] < out["count"]):
        out["weak_at"] = out["beat_weak_at"]
    return out, ph


def finish(scores: dict, ph, labels: dict) -> dict:
    """model_scores() plus the hand marks in `labels`: the shift count (marked_shifts) and apply_marks."""
    from .phrasing import marked_shifts
    out = dict(scores)
    out["shifts"] = len(marked_shifts(ph, labels))
    return apply_marks(out, labels)


def compute(track, params) -> dict:
    scores, ph = model_scores(track, params)
    return finish(scores, ph, track.labels)


def _mtime(f: Path) -> float:
    try:
        return round(f.stat().st_mtime, 3)
    except OSError:
        return 0.0


def stamp(store, key: str, params, labels: bool = True) -> list:
    """`labels=False`: without the labels file (what model_scores depends on, apart from a few label fields)."""
    d = store.track_dir(key)
    m = store.models_dir
    files = [d / "analysis.json", d / "arrays.npz", m / "phrase_net.npz", m / "beat_this_salsa.ckpt"]
    if labels:
        files.append(store.home / "labels" / f"{key}.json")
    return [VERSION, config.BEAT_MODEL, json.dumps(asdict(params), sort_keys=True)] + [_mtime(f) for f in files]


class Cache:
    """certainty.json plus a background thread that fills in missing or stale entries."""

    def __init__(self, home: Path, params):
        self.file = home / "certainty.json"
        self.params = params
        self._lock = threading.Lock()
        self._todo: list[str] = []
        self._thread: threading.Thread | None = None
        try:
            self.data: dict = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.data = {}

    def get(self, store, key: str) -> dict | None:
        """The cached result if it's current; otherwise None, and the track is queued."""
        st = stamp(store, key, self.params)
        with self._lock:
            hit = self.data.get(key)
            if hit and hit.get("stamp") == st:
                return hit
            if key not in self._todo:
                self._todo.append(key)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
        return None

    def _save(self) -> None:
        with self._lock:
            text = json.dumps(self.data)
        tmp = self.file.with_suffix(".json.tmp")
        tmp.write_text(text)
        tmp.replace(self.file)

    def _work(self) -> None:
        from .store import Store
        store = Store(self.file.parent)
        dirty = 0
        while True:
            with self._lock:
                if not self._todo:
                    break
                key = self._todo.pop(0)
            st = stamp(store, key, self.params)
            t = store.load_key(key)
            if t is None:
                continue
            try:
                res = compute(t, self.params)
            except Exception as e:  # keep it, so it isn't retried until something changes
                res = {"error": f"{type(e).__name__}: {e}"}
            res["stamp"] = st
            with self._lock:
                self.data[key] = res
            dirty += 1
            if dirty >= 10:
                self._save()
                dirty = 0
        if dirty:
            self._save()
