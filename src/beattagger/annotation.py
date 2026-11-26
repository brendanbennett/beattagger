"""Hand-marked beats + 8-counts ("annotations"), stored in labels/<key>.json under "annotation".

Format: {"beats": [[time, anchor], ...], "reviewed_until": seconds, "unmetered": [[start, end], ...],
         "notes": str, "updated": iso}
`anchor` is 0, or a count 1..8 the user pinned on that beat. Counts of the other beats follow from the
nearest anchor before them (counting on 1..8), so a phrase shift is just an anchor that breaks the sequence.
`unmetered` regions (free tempo, rubato, a fermata) have no beat grid: they are left out of every score, and
a count restart across one is not a phrase shift.
"""
from __future__ import annotations

import time

import numpy as np


def compute_counts(anchors: list[int]) -> np.ndarray:
    """anchors[i] = 0 or a pinned count. Returns counts 1..8 for every beat."""
    n = len(anchors)
    counts = np.zeros(n, dtype=int)
    pinned = [i for i, a in enumerate(anchors) if a]
    if not pinned:
        return (np.arange(n) % 8) + 1
    first = pinned[0]
    for i in range(first):
        counts[i] = (anchors[first] - 1 - (first - i)) % 8 + 1
    cur_i, cur_c = first, anchors[first]
    for i in range(first, n):
        if anchors[i]:
            cur_i, cur_c = i, anchors[i]
        counts[i] = (cur_c - 1 + (i - cur_i)) % 8 + 1
    return counts


def regions_of(ann: dict) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in ann.get("unmetered") or []]


def in_regions(t, regions, pad: float = 0.0) -> np.ndarray:
    """Boolean mask: which times fall inside any region (widened by `pad` on both sides)."""
    t = np.asarray(t, dtype=float)
    m = np.zeros(t.shape, dtype=bool)
    for a, b in regions:
        m |= (t >= a - pad) & (t <= b + pad)
    return m


def shift_mask(beats, counts, regions=()) -> np.ndarray:
    """mask[i] is True where beat i starts a phrase shift. A count change across an unmetered region isn't one."""
    beats, counts = np.asarray(beats, dtype=float), np.asarray(counts)
    m = np.zeros(len(beats), dtype=bool)
    if len(beats) < 2:
        return m
    m[1:] = counts[1:] != counts[:-1] % 8 + 1
    for a, b in regions:
        m[1:] &= ~((a < beats[1:]) & (b > beats[:-1]))
    return m


def from_model(beats: np.ndarray, counts: np.ndarray) -> list[list[float]]:
    """Seed an annotation from the model: pin the first beat and every count discontinuity."""
    out = []
    for i, (t, c) in enumerate(zip(beats, counts)):
        pin = i == 0 or c != counts[i - 1] % 8 + 1
        out.append([round(float(t), 4), int(c) if pin else 0])
    return out


def derive_labels(ann: dict) -> dict:
    """Phrasing labels (ones / shifts) from an annotation, limited to the reviewed part."""
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    counts = compute_counts([int(b[1]) for b in ann["beats"]])
    until = float(ann.get("reviewed_until") or 0)
    regions = regions_of(ann)
    ok = (beats <= until + 1e-6) & ~in_regions(beats, regions)
    shifts = beats[shift_mask(beats, counts, regions) & ok]
    out = {"ones": [round(float(t), 3) for t in beats[ok & (counts == 1)]],
           "shifts": [round(float(t), 3) for t in shifts],
           "unmetered": [[round(a, 3), round(b, 3)] for a, b in regions]}
    out["no_shifts"] = bool(len(beats) and not len(shifts) and until > 0 and until >= float(beats[-1]) - 1)
    return out


def save(store, key: str, name: str, ann: dict) -> dict:
    lab = store.get_labels(key)
    ann = {**ann, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    lab["annotation"] = ann
    lab["name"] = name
    if ann.get("reviewed_until"):
        lab.update(derive_labels(ann))
    store.set_labels(key, lab)
    return lab


def beat_metrics(ann: dict, pred_beats: np.ndarray, pred_counts: np.ndarray, tol: float = 0.07) -> dict:
    """Beat F-measure, downbeat (1/5) accuracy and 8-count accuracy over the reviewed part."""
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    counts = compute_counts([int(b[1]) for b in ann["beats"]])
    until = float(ann.get("reviewed_until") or 0)
    regions = regions_of(ann)
    sel = (beats <= until + 1e-6) & ~in_regions(beats, regions)
    ref, ref_c = beats[sel], counts[sel]
    if len(ref) == 0 or len(pred_beats) == 0:
        return {}
    pb = np.asarray(pred_beats)
    pb_in = pb[(pb <= until + tol) & ~in_regions(pb, regions)]
    j = np.clip(np.searchsorted(pb, ref), 1, len(pb) - 1)
    nearest = np.where(np.abs(pb[j - 1] - ref) < np.abs(pb[j] - ref), j - 1, j)
    hit = np.abs(pb[nearest] - ref) <= tol
    prec = hit.sum() / max(len(pb_in), 1)
    rec = hit.mean()
    f = 2 * prec * rec / max(prec + rec, 1e-9)
    pc = np.asarray(pred_counts)[nearest]
    is_db = np.isin(ref_c, (1, 5))
    return {
        "beat_f": float(f),
        "downbeat_acc": float(np.mean(hit[is_db] & np.isin(pc[is_db], (1, 5)))) if is_db.any() else None,
        "count_acc": float(np.mean(hit & (pc == ref_c))),
        "beats_ref": int(len(ref)),
    }
