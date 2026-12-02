"""Learning from your existing tags: genre classifier and BPM octave convention."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import beat_sync
from .meter import track_bars
from .store import Store, Track


def grid_bpm(track: Track) -> float:
    """Quarter-note tempo from the re-tracked beat grid (falls back to allin1's)."""
    from .phrasing import beat_grid
    try:
        g = beat_grid(track)
        return g.bpm if np.isfinite(g.bpm) else track.bpm
    except Exception:
        return track.bpm
from .tags import TagInfo

FEATURE_VERSION = 1


# ---------------------------------------------------------------------------------------------------------
# features


def genre_features(track: Track) -> np.ndarray:
    a = track.arrays
    parts = []
    emb = a.get("emb_track")
    parts.append(emb.ravel() if emb is not None else np.zeros(4 * 48))
    # Average one-bar rhythm pattern per stem (16 sixteenth-note steps), normalised per stem.
    from .phrasing import beat_grid
    grid = beat_grid(track)
    feats = beat_sync(a, grid.beats)
    on = feats.get("f_onsets")
    rows_n = 6
    pat = np.zeros((rows_n, 16))
    if on is not None and on.shape[1] >= 8 and on.shape[0] == rows_n:
        bars = track_bars(grid.beats, track.act("downbeat"))
        rows = [on[:, s:s + 4, :].reshape(rows_n, 16) for s, L in zip(bars.starts, bars.lengths)
                if L == 4 and s + 4 <= on.shape[1]]
        if rows:
            pat = np.mean(rows, axis=0)
            pat = pat / (pat.max(axis=1, keepdims=True) + 1e-6)
    parts.append(pat.ravel())
    # Tempo, octave-ambiguity aware.
    bpm = grid.bpm if np.isfinite(grid.bpm) else 120.0
    lb = np.log2(bpm)
    parts.append(np.array([lb, np.sin(2 * np.pi * lb), np.cos(2 * np.pi * lb)]))
    # Loudness balance between stems.
    rms = feats.get("f_rms")
    if rms is not None and rms.size:
        m = rms.mean(axis=1)
        parts.append(m / (m.sum() + 1e-9))
    else:
        parts.append(np.zeros(4))
    return np.concatenate(parts).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------
# genre


@dataclass
class TrainReport:
    labels: list[str]
    counts: dict[str, int]
    metrics: dict[str, dict]  # label -> precision/recall/f1/threshold
    n_tracks: int
    skipped: dict[str, int]


def train_genre(items: list[tuple[Track, TagInfo]], out: Path, *, min_count: int = 5, folds: int = 5,
                C: float = 0.5) -> TrainReport:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    items = [(t, ti) for t, ti in items if ti.genres]
    counts = Counter(g for _, ti in items for g in ti.genres)
    labels = sorted(g for g, c in counts.items() if c >= min_count and c < len(items))  # skip always-on
    always = [g for g, c in counts.items() if c == len(items)]
    skipped = {g: c for g, c in counts.items() if c < min_count}
    if not labels:
        raise SystemExit(f"Not enough labelled tracks: need >= {min_count} per genre. Counts: {dict(counts)}")

    X = np.stack([genre_features(t) for t, _ in items])
    Y = np.array([[g in ti.genres for g in labels] for _, ti in items], dtype=int)
    groups = [ti.albumartist or ti.artist or t.key for t, ti in items]
    n_groups = len(set(groups))
    k = max(2, min(folds, n_groups))

    def make():
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))

    metrics = {}
    models = {}
    for li, g in enumerate(labels):
        y = Y[:, li]
        oof = np.full(len(y), np.nan)
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            if len(set(y[tr])) < 2:
                continue
            m = make().fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(oof)
        best = (0.0, 0.5, 0.0, 0.0)
        for th in np.linspace(0.1, 0.9, 33):
            pred = oof[ok] >= th
            tp = (pred & (y[ok] == 1)).sum()
            prec = tp / max(pred.sum(), 1)
            rec = tp / max((y[ok] == 1).sum(), 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best[0]:
                best = (f1, th, prec, rec)
        metrics[g] = {"f1": best[0], "threshold": best[1], "precision": best[2], "recall": best[3],
                      "n": int(y.sum())}
        models[g] = make().fit(X, y)

    joblib.dump({"labels": labels, "always": always, "models": models,
                 "thresholds": {g: metrics[g]["threshold"] for g in labels},
                 "feature_version": FEATURE_VERSION}, out)
    return TrainReport(labels, dict(counts), metrics, len(items), skipped)


class GenreModel:
    def __init__(self, path: Path):
        import joblib
        self.data = joblib.load(path)

    @classmethod
    def load(cls, store: Store) -> "GenreModel | None":
        p = store.models_dir / "genre.joblib"
        return cls(p) if p.exists() else None

    def predict(self, track: Track) -> tuple[list[str], dict[str, float]]:
        x = genre_features(track)[None]
        probs = {g: float(m.predict_proba(x)[0, 1]) for g, m in self.data["models"].items()}
        chosen = [g for g in self.data["labels"] if probs[g] >= self.data["thresholds"][g]]
        if not chosen:  # always give at least the most likely one
            chosen = [max(probs, key=probs.get)]
        return list(self.data["always"]) + chosen, probs


# ---------------------------------------------------------------------------------------------------------
# BPM octave convention


def fold_bpm(bpm: float, lo: float) -> float:
    """Multiply/divide by 2 until bpm is in [lo, 2*lo)."""
    if not np.isfinite(bpm) or bpm <= 0:
        return bpm
    while bpm < lo:
        bpm *= 2
    while bpm >= 2 * lo:
        bpm /= 2
    return bpm


FACTORS = (0.25, 0.5, 1.0, 2.0)


def _agree(pairs, f: float) -> float:
    return float(np.mean([abs(d * f - t) / t < 0.04 for d, t in pairs]))


def _best_factor(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """The multiple of the grid tempo (x0.5 = half-time) that agrees with the most tagged BPMs."""
    return max(((f, _agree(pairs, f)) for f in FACTORS), key=lambda x: (x[1], x[0] == 1.0))


def train_tempo(items: list[tuple[Track, TagInfo]], out: Path, min_count: int = 5) -> dict:
    """Your BPM convention as a factor on the grid tempo, overall and per genre (salsa is tagged half-time).
    A factor rather than an octave window: slow and fast salsa are both half-time, which a window can't say."""
    pairs = [(grid_bpm(t), ti.bpm, ti.genres) for t, ti in items if ti.bpm and not ti.bpm_is_auto]
    pairs = [x for x in pairs if np.isfinite(x[0])]
    if not pairs:
        raise SystemExit("No manually tagged BPMs found (tags marked 'bpm-auto' are ignored).")
    factor, agree = _best_factor([(d, t) for d, t, _ in pairs])
    raw_agree = _agree([(d, t) for d, t, _ in pairs], 1.0)
    ratios = Counter(
        "x0.5" if abs(t / d - 0.5) < 0.03 else "x1" if abs(t / d - 1) < 0.04 else "x2" if abs(t / d - 2) < 0.06
        else "other" for d, t, _ in pairs)
    by_genre = {}
    for g in sorted({g for *_, gs in pairs for g in gs}):
        sub = [(d, t) for d, t, gs in pairs if g in gs]
        if len(sub) >= min_count:
            gf, gag = _best_factor(sub)
            by_genre[g] = {"factor": gf, "agreement": gag, "n": len(sub)}
    model = {"factor": factor, "agreement": agree, "raw_agreement": raw_agree, "n": len(pairs),
             "ratios": dict(ratios), "by_genre": by_genre}
    out.write_text(json.dumps(model, indent=1))
    return model


def tag_bpm(track: Track, store: Store, mode: str, genres: list[str] | None = None,
            grid: float | None = None) -> float:
    """BPM to write, following the configured convention. `grid`: the grid tempo if already known.
    `auto` before `train` has learned a convention writes the grid tempo as it is."""
    bpm = grid if grid is not None else grid_bpm(track)
    if mode == "beat":
        return bpm
    if mode == "half":
        return fold_bpm(bpm, 55.0) if bpm >= 110 else bpm
    f = store.models_dir / "tempo.json"
    if not f.exists():
        return bpm
    m = json.loads(f.read_text())
    if "factor" not in m:  # an old octave-window model
        lo = next((m["by_genre"][g]["lo"] for g in reversed(genres or [])
                   if g in m["by_genre"] and m["by_genre"][g]["agreement"] > m["agreement"]), m["lo"])
        return fold_bpm(bpm, lo)
    # the track's genre whose convention is clearest (e.g. "Salsa" over "Latin"), else the overall one
    known = [m["by_genre"][g] for g in genres or [] if g in m["by_genre"]]
    return bpm * max(known, key=lambda d: d["agreement"])["factor"] if known else bpm * m["factor"]
