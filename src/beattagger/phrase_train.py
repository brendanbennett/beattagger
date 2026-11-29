"""Training and cross-validation for the learned 8-count model (phrase_net.py). Needs torch.

Training examples come from every hand-marked track, on three beat grids each:
  * the hand-marked beats themselves (clean labels),
  * the re-tracked allin1 and Beat This! grids, each beat taking the count of the marked beat within 70 ms
    (beats with no marked beat nearby are unlabelled), so the model also sees the grid errors it will meet.
Only the reviewed part, outside unmetered regions, is labelled. Training crops random windows of beats and
transposes the chroma by a random number of semitones.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np

from . import config, phrase_net
from .annotation import compute_counts, in_regions, regions_of
from .phrasing import PhraseParams, beat_grid

TOL = 0.07


@dataclass
class Example:
    key: str
    grid: str          # "marked", "allin1" or "beatthis"
    x: np.ndarray      # (n, D)
    y: np.ndarray      # (n,) count 0..7, or -1 = unlabelled


def _labels_for(ann: dict, beats: np.ndarray) -> np.ndarray:
    mb = np.array([b[0] for b in ann["beats"]], dtype=float)
    mc = compute_counts([int(b[1]) for b in ann["beats"]]) - 1
    ok = (mb <= float(ann.get("reviewed_until") or 0) + 1e-6) & ~in_regions(mb, regions_of(ann))
    if len(mb) == 0:
        return np.full(len(beats), -1)
    j = np.clip(np.searchsorted(mb, beats), 1, len(mb) - 1)
    near = np.where(np.abs(mb[j - 1] - beats) < np.abs(mb[j] - beats), j - 1, j)
    hit = (np.abs(mb[near] - beats) <= TOL) & ok[near]
    return np.where(hit, mc[near], -1)


def build_examples(items, params: PhraseParams | None = None) -> dict[str, list[Example]]:
    """{track key: [Example per grid]} for (track, labels) pairs whose features are new enough."""
    p = params or PhraseParams()
    out: dict[str, list[Example]] = {}
    saved = config.BEAT_MODEL
    try:
        for t, lab in items:
            ann = lab.get("annotation")
            if not ann or not ann.get("reviewed_until") or not phrase_net.has_features(t):
                continue
            exs = []
            mb = np.array([b[0] for b in ann["beats"]], dtype=float)
            exs.append(Example(t.key, "marked", phrase_net.beat_inputs(t, mb), _labels_for(ann, mb)))
            for m in config.BEAT_MODELS:
                config.BEAT_MODEL = m
                if m == "beatthis" and "bt_beats" not in t.meta:
                    continue
                beats = beat_grid(t, p).beats
                exs.append(Example(t.key, m, phrase_net.beat_inputs(t, beats), _labels_for(ann, beats)))
            out[t.key] = exs
    finally:
        config.BEAT_MODEL = saved
    return out


def _torch():
    try:
        import torch
    except ImportError:
        raise SystemExit("Training the phrase model needs torch: `uv run --extra nn beattagger train-phrase`, "
                         "or `uv tool install --editable '.[nn]'`.")
    return torch


def make_net(D: int, C: int = 64, dropout: float = 0.1):
    torch = _torch()
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv = nn.Conv1d(C, C, 3, dilation=d, padding=d)
            self.mix = nn.Conv1d(C, C, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, h):
            return h + self.mix(self.drop(torch.relu(self.conv(torch.relu(h)))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(D, C)
            self.blocks = nn.ModuleList([Block(d) for d in phrase_net.DILATIONS])
            self.out = nn.Linear(C, 8)

        def forward(self, x):                      # x (B, N, D) -> (B, N, 8) logits
            h = self.inp(x).transpose(1, 2)
            for b in self.blocks:
                h = b(h)
            return self.out(torch.relu(h).transpose(1, 2))

    return Net()


def train(examples: list[Example], *, steps: int = 1500, crop: int = 256, batch: int = 16, lr: float = 2e-3,
          seed: int = 0, device: str | None = None) -> phrase_net.PhraseNet:
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    allx = np.concatenate([e.x for e in examples])
    mean, std = allx.mean(0), allx.std(0) + 1e-3
    mean[: phrase_net.N_CHROMA * 12] = mean[: phrase_net.N_CHROMA * 12].mean()  # keep chroma transposable
    std[: phrase_net.N_CHROMA * 12] = std[: phrase_net.N_CHROMA * 12].mean()
    D = allx.shape[1]
    net = make_net(D).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    usable = [e for e in examples if (e.y >= 0).sum() > 16]
    weights = np.array([(e.y >= 0).sum() for e in usable], float)
    weights /= weights.sum()
    net.train()
    for _ in range(steps):
        xs, ys = [], []
        for _ in range(batch):
            e = usable[rng.choice(len(usable), p=weights)]
            n = len(e.y)
            L = min(crop, n)
            labelled = np.flatnonzero(e.y >= 0)
            c = int(rng.choice(labelled))                      # centre the crop on a labelled beat
            s = int(np.clip(c - rng.integers(0, L), 0, n - L))
            x = phrase_net.transpose(e.x[s:s + L], int(rng.integers(12)))
            x = (x - mean) / std
            x = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
            y = e.y[s:s + L]
            if L < crop:
                x = np.pad(x, ((0, crop - L), (0, 0)))
                y = np.pad(y, (0, crop - L), constant_values=-1)
            xs.append(x)
            ys.append(y)
        xb = torch.tensor(np.stack(xs), dtype=torch.float32, device=device)
        yb = torch.tensor(np.stack(ys), dtype=torch.long, device=device)
        loss = torch.nn.functional.cross_entropy(net(xb).reshape(-1, 8), yb.reshape(-1), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    info = {"dilations": list(phrase_net.DILATIONS), "steps": steps, "D": D,
            "features_version": phrase_net.FEATURES_VERSION}
    return phrase_net.PhraseNet(w, mean.astype(np.float32), std.astype(np.float32), info)


def save(model: phrase_net.PhraseNet, path, extra: dict | None = None) -> None:
    info = {**model.info, **(extra or {}), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arrays = {**model.weights, "_mean": model.mean, "_std": model.std,
              "_info": np.frombuffer(json.dumps(info).encode(), dtype=np.uint8)}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
