"""How sure the models are about a track, so the least certain ones can be checked by hand first.

Two scores, each "the fraction of the track the model is sure about" (0..1):

  beat    share of grid beats where the beat model's own activation is at least BEAT_ACT (the grid is
          interpolated or fighting the model elsewhere)
  count   share of beats where the 8-count net clearly prefers its counts over the same counts with 1 and 5
          swapped: the per-beat log-ratio, averaged over WINDOW beats (4 eight-counts), is at least MARGIN.
          The remaining errors are mostly 1-vs-5 swaps over whole sections, which is what this catches.
          None when the 8-count net can't be used (no trained model, or features too old).

`weak_at` is the time of the least certain spot, for jumping straight to it on the Mark page.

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

VERSION = 1
BEAT_ACT = 0.5
WINDOW = 32
MARGIN = 4.0


def compute(track, params) -> dict:
    from . import phrase_net
    from .meter import beat_downbeat_prob
    from .phrasing import analyse_phrasing

    ph = analyse_phrasing(track, params)
    beats = ph.bars.beat_times
    out: dict = {"beat": None, "count": None, "weak_at": None, "beat_weak_at": None}
    if len(beats) < 8:
        return out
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
        logp = net.log_probs(phrase_net.beat_inputs(track, beats))
        off = int(track.labels.get("downbeat_offset", 0))
        if off:
            logp = np.roll(logp, off, axis=1)
        c = ph.counts - 1
        idx = np.arange(len(c))
        r = logp[idx, c] - logp[idx, (c + 4) % 8]
        w = min(WINDOW, len(r))
        local = np.convolve(r, np.ones(w) / w, mode="same")
        out["count"] = round(float(np.mean(local >= MARGIN)), 3)
        out["weak_at"] = round(float(beats[int(np.argmin(local))]), 2)
    if out["beat_weak_at"] is not None and (out["count"] is None or out["beat"] < out["count"]):
        out["weak_at"] = out["beat_weak_at"]
    return out


def _mtime(f: Path) -> float:
    try:
        return round(f.stat().st_mtime, 3)
    except OSError:
        return 0.0


def stamp(store, key: str, params) -> list:
    d = store.track_dir(key)
    m = store.models_dir
    files = [d / "analysis.json", d / "arrays.npz", store.home / "labels" / f"{key}.json",
             m / "phrase_net.npz", m / "beat_this_salsa.ckpt"]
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
