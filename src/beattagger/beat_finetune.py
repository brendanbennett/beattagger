"""Fine-tune Beat This! on your hand-marked beats (beat model "salsa"). Needs the GPU image (torch, beat_this).

Targets come straight from the marks: every marked beat is a beat, and every 1 and 5 of the 8-count is a
"downbeat" (salsa bars are 4 beats, so that's the usual meaning, just placed where a dancer hears it).
Frames after `reviewed_until` and inside unmetered regions are masked out of the loss. Training starts from
the published checkpoint and uses Beat This!'s own shift-tolerant loss on random 30 s excerpts, with the
audio sped up or slowed down a little for augmentation (beat times scale with it).

Evaluation holds out whole artists (k folds), runs the fine-tuned model on the held-out tracks, and scores
raw beats, downbeats (= marked 1s and 5s), the re-tracked grid and the 8-counts against allin1 and stock
Beat This!, all without touching the stored analyses.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import analysis, config
from .annotation import beat_metrics, compute_counts, in_regions, regions_of
from .phrasing import PhraseParams, analyse_phrasing
from .store import Store, Track

FPS = 50          # Beat This! frame rate
CHUNK = 1500      # training excerpt (30 s), as in the original training
BORDER = 6
SR = 22050
RATES = (0.92, 1.0, 1.08)  # playback-speed augmentation


def artist_of(name: str) -> str:
    """Rough artist from a file name like "01 - Willie Colón - Idilio.mp3" (used to group CV folds)."""
    stem = re.sub(r"\.[^.]+$", "", name)
    stem = re.sub(r"^[A-Za-z]?\d+[\s.\-_]*", "", stem).strip()
    parts = [p.strip() for p in stem.split(" - ") if p.strip()]
    return (parts[0] if len(parts) >= 2 else stem).lower()


@dataclass
class Piece:
    track: Track
    ann: dict
    spects: list = field(default_factory=list)    # per rate: (T, 128) float16 CPU tensor
    targets: list = field(default_factory=list)   # per rate: (beat, downbeat, mask) float32 arrays (T,)

    @property
    def name(self) -> str:
        return self.track.name

    @property
    def weight(self) -> float:
        return float(self.targets[0][2].sum())


def _targets(ann: dict, T: int, rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    counts = compute_counts([int(b[1]) for b in ann["beats"]])
    until = float(ann.get("reviewed_until") or 0)
    regions = regions_of(ann)
    ok = (beats <= until + 1e-6) & ~in_regions(beats, regions)
    beat = np.zeros(T, np.float32)
    down = np.zeros(T, np.float32)
    fb = np.round(beats[ok] / rate * FPS).astype(int)
    fd = np.round(beats[ok & np.isin(counts, (1, 5))] / rate * FPS).astype(int)
    beat[fb[(fb >= 0) & (fb < T)]] = 1
    down[fd[(fd >= 0) & (fd < T)]] = 1
    t = np.arange(T) / FPS * rate
    mask = ((t <= until + 0.1) & ~in_regions(t, regions, pad=0.1)).astype(np.float32)
    return beat, down, mask


def load_pieces(items, device: str, log=print) -> list[Piece]:
    import soxr
    import torch
    from beat_this.preprocessing import LogMelSpect

    spect = LogMelSpect(device=device)
    pieces = []
    for t, lab in items:
        ann = lab.get("annotation")
        if not ann or not ann.get("reviewed_until"):
            continue
        path = t.path if t.path is not None and t.path.exists() else t.local_path()
        if path is None:
            log(f"  skipping {t.name}: audio not found here")
            continue
        y = analysis._load_mono(path, SR)
        p = Piece(t, ann)
        for r in RATES:
            yr = y if r == 1.0 else soxr.resample(y, SR * r, SR).astype(np.float32)
            with torch.no_grad():
                s = spect(torch.tensor(yr, device=device)).half().cpu()
            p.spects.append(s)
            p.targets.append(_targets(ann, len(s), r))
        pieces.append(p)
    return pieces


def _hparams() -> dict:
    from beat_this.inference import load_checkpoint
    return load_checkpoint(analysis.BEAT_THIS_CHECKPOINT, "cpu")["hyper_parameters"]


def train(pieces: list[Piece], *, steps: int = 2000, batch: int = 4, lr: float = 1e-4, warmup: int = 100,
          seed: int = 0, device: str = "cuda", log=print):
    """Fine-tune from the published checkpoint. Returns the BeatThis module (eval mode)."""
    import torch
    from beat_this.inference import load_model
    from beat_this.model.loss import ShiftTolerantBCELoss

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hp = _hparams()
    model = load_model(analysis.BEAT_THIS_CHECKPOINT, device).train()
    beat_loss = ShiftTolerantBCELoss(pos_weight=hp["pos_weights"]["beat"]).to(device)
    down_loss = ShiftTolerantBCELoss(pos_weight=hp["pos_weights"]["downbeat"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=hp.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    w = np.array([p.weight for p in pieces], float)
    w /= w.sum()
    t0, run = time.time(), []
    for step in range(steps):
        xs, bs, ds, ms = [], [], [], []
        for _ in range(batch):
            p = pieces[rng.choice(len(pieces), p=w)]
            v = int(rng.integers(len(RATES)))
            s, (b, d, m) = p.spects[v], p.targets[v]
            T = len(s)
            labelled = np.flatnonzero(m)
            c = int(rng.choice(labelled))
            st = int(np.clip(c - rng.integers(0, CHUNK), 0, max(0, T - CHUNK)))
            sl = slice(st, st + CHUNK)
            x = s[sl].float()
            pad = CHUNK - len(x)
            xs.append(torch.nn.functional.pad(x, (0, 0, 0, pad)))
            bs.append(np.pad(b[sl], (0, pad)))
            ds.append(np.pad(d[sl], (0, pad)))
            ms.append(np.pad(m[sl], (0, pad)))
        x = torch.stack(xs).to(device)
        tb, td, tm = (torch.tensor(np.stack(a), device=device) for a in (bs, ds, ms))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = model(x)
        loss = beat_loss(out["beat"].float(), tb, tm) + down_loss(out["downbeat"].float(), td, tm)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append(float(loss))
        if (step + 1) % 250 == 0 or step + 1 == steps:
            log(f"    step {step + 1}/{steps}  loss {np.mean(run):.4f}  ({time.time() - t0:.0f}s)")
            run = []
    return model.eval()


class Frames:
    """Audio2Frames-compatible wrapper (signal, sr) -> (beat_logits, downbeat_logits) for a model in memory."""

    def __init__(self, model, device: str):
        from beat_this.preprocessing import LogMelSpect
        self.model, self.device = model, device
        self.spect = LogMelSpect(device=device)

    def __call__(self, signal, sr):
        import torch
        from beat_this.inference import split_predict_aggregate
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=self.device == "cuda"):
            s = self.spect(torch.tensor(signal, dtype=torch.float32, device=self.device))
            pred = split_predict_aggregate(s, CHUNK, BORDER, "keep_first", self.model)
        return pred["beat"].float(), pred["downbeat"].float()


def predict(model, piece: Piece, device: str) -> tuple[dict, dict]:
    """Fine-tuned results for one track, as stored meta/arrays (prefix bs_)."""
    path = piece.track.path if piece.track.path is not None and piece.track.path.exists() else piece.track.local_path()
    y = analysis._load_mono(path, SR)
    return analysis.beat_this(path, Frames(model, device), piece.track.arrays["act_beat"].shape[-1], prefix="bs_",
                              name=analysis.SALSA_NAME, signal=y)


def save(model, path: Path, info: dict) -> None:
    import torch
    sd = {f"model.{k}": v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"hyper_parameters": _hparams(), "state_dict": sd, "beattagger": info}, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------------------
# evaluation


def _event_f(ref: np.ndarray, est: np.ndarray, until: float, regions, tol: float = 0.07) -> float:
    ref = ref[(ref <= until) & ~in_regions(ref, regions)]
    est = np.asarray(est, float)
    est = est[(est <= until + tol) & ~in_regions(est, regions)]
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    used = np.zeros(len(est), bool)
    hit = 0
    for r in ref:
        j = np.flatnonzero(~used & (np.abs(est - r) <= tol))
        if len(j):
            used[j[np.argmin(np.abs(est[j] - r))]] = True
            hit += 1
    p, rc = hit / len(est), hit / len(ref)
    return 2 * p * rc / (p + rc) if p + rc else 0.0


def score_track(t: Track, ann: dict, params: PhraseParams, models=config.BEAT_MODELS, net=None) -> dict:
    """{model: {raw_beat_f, raw_down_f, beat_f, downbeat_acc, count_acc, beats_ref}} for one track."""
    beats = np.array([b[0] for b in ann["beats"]], dtype=float)
    counts = compute_counts([int(b[1]) for b in ann["beats"]])
    until = float(ann.get("reviewed_until") or 0)
    regions = regions_of(ann)
    out = {}
    saved = config.BEAT_MODEL
    try:
        for m in models:
            if not t.has_model(m):
                continue
            config.BEAT_MODEL = m
            ph = analyse_phrasing(t, params, net=net)
            bm = beat_metrics(ann, ph.bars.beat_times, ph.counts)
            out[m] = {"raw_beat_f": _event_f(beats, t.model_beats, until, regions),
                      "raw_down_f": _event_f(beats[np.isin(counts, (1, 5))], t.model_downbeats, until, regions),
                      **bm}
    finally:
        config.BEAT_MODEL = saved
    return out


def with_results(t: Track, meta: dict, arrays: dict) -> Track:
    """An in-memory copy of `t` with extra results (nothing is written)."""
    c = Track(key=t.key, dir=t.dir, meta={**t.meta, **meta}, path=t.path)
    c.__dict__["arrays"] = {**t.arrays, **arrays}
    return c


def folds_by_artist(pieces: list[Piece], k: int) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(pieces):
        groups.setdefault(artist_of(p.name), []).append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    load = [0.0] * k
    for g in sorted(groups.values(), key=lambda g: -sum(pieces[i].weight for i in g)):
        j = int(np.argmin(load))
        folds[j] += g
        load[j] += sum(pieces[i].weight for i in g)
    return [f for f in folds if f]

