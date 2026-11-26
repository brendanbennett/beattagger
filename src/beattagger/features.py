"""Beat-synchronous features derived (at runtime) from the stored 100 fps frame features."""
from __future__ import annotations

import numpy as np

FPS = 100
SUBDIV = 4  # sixteenths per beat


def beat_sync(arrays: dict, beats: np.ndarray) -> dict[str, np.ndarray]:
    """f_onsets (rows, n, 4) | f_chroma (2, n, 12) | f_rms (4, n) for the given beat times."""
    beats = np.asarray(beats, dtype=float)
    n = len(beats)
    on = arrays.get("fr_onsets")
    ch = arrays.get("fr_chroma")
    rms = arrays.get("fr_rms")
    out: dict[str, np.ndarray] = {}
    if on is None or n < 2:
        return out
    on = np.asarray(on, dtype=np.float32)
    T = on.shape[-1]
    period = np.append(np.diff(beats), np.median(np.diff(beats)))
    sub = beats[:, None] + period[:, None] * (np.arange(SUBDIV)[None, :] / SUBDIV)
    centers = np.clip(np.round(sub * FPS).astype(int), 0, T - 1)
    half = np.maximum(1, np.round(period / SUBDIV / 2 * FPS)).astype(int)
    # max over a +-half-sixteenth window around each grid point
    offs = np.arange(-half.max(), half.max() + 1)
    idx = np.clip(centers[..., None] + offs, 0, T - 1)              # (n, 4, W)
    mask = np.abs(offs)[None, None, :] <= half[:, None, None]        # (n, 1, W)
    vals = on[:, idx]                                                 # (rows, n, 4, W)
    vals = np.where(mask[None], vals, 0)
    out["f_onsets"] = vals.max(axis=-1)

    edges = np.clip(np.round(np.append(beats, beats[-1] + period[-1]) * FPS).astype(int), 0, T)
    cs = lambda x: np.concatenate([np.zeros(x.shape[:-1] + (1,), x.dtype), np.cumsum(x, axis=-1)], axis=-1)  # noqa
    length = np.maximum(edges[1:] - edges[:-1], 1)
    if ch is not None:
        c = cs(np.asarray(ch, dtype=np.float32))
        out["f_chroma"] = ((c[..., edges[1:]] - c[..., edges[:-1]]) / length).transpose(0, 2, 1)
    if rms is not None:
        r = cs(np.asarray(rms, dtype=np.float32))
        out["f_rms"] = (r[..., edges[1:]] - r[..., edges[:-1]]) / length
    return out
