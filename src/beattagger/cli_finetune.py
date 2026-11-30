"""`beattagger finetune-beats`: fine-tune Beat This! on your marks (beat model "salsa"). Registered on cli.app."""
from __future__ import annotations

import json

import numpy as np
import typer
from rich.table import Table

from . import config
from .cli import _labelled, _phrase_params, app, console, err
from .store import Store

MODELS = config.BEAT_MODELS
COLS = (("raw_beat_f", "beat F"), ("raw_down_f", "1/5 F"), ("beat_f", "grid F"), ("downbeat_acc", "1/5 acc"),
        ("count_acc", "count"))


def _summary(rows: list[dict], title: str) -> dict:
    """Beat-weighted averages per model over held-out tracks; prints a table and returns the numbers."""
    tab = Table("model", *[c for _, c in COLS], box=None, header_style="bold", title=title, title_justify="left")
    out = {}
    for m in MODELS:
        rs = [r[m] for r in rows if m in r]
        if not rs:
            continue
        w = np.array([x.get("beats_ref", 0) for x in rs], float)
        out[m] = {k: float(np.average([x.get(k) or 0 for x in rs], weights=w)) for k, _ in COLS}
        tab.add_row(m, *[f"{out[m][k]:.3f}" for k, _ in COLS])
    console.print(tab)
    return out


@app.command("finetune-beats")
def finetune_beats(folds: int = typer.Option(4, help="Cross-validation folds (whole artists held out)."),
                   cv: bool = typer.Option(True, help="Cross-validate before training the final model."),
                   steps: int = typer.Option(2000, help="Training steps per model."),
                   batch: int = typer.Option(4, help="30 s excerpts per step."),
                   lr: float = typer.Option(1e-4, help="Peak learning rate."),
                   seed: int = typer.Option(0),
                   save: bool = typer.Option(True, help="Train on every marked track and save the model."),
                   apply: bool = typer.Option(True, help="After saving, add the model's beats to every cached track."),
                   apply_only: bool = typer.Option(False, "--apply-only",
                                                   help="Only add the saved model's beats to cached tracks.")):
    """Fine-tune Beat This! on your hand-marked beats and 1s/5s (beat model "salsa"). GPU image only.

    Cross-validation holds out whole artists, runs the fine-tuned model on them and compares raw beats,
    1/5 "downbeats", the re-tracked grid and 8-counts with allin1 and stock Beat This!. Use the result with
    `--beat-model salsa` or BEAT_MODEL=salsa.
    """
    from . import beat_finetune as bf
    from .analysis import SALSA_CHECKPOINT, add_beat_this, require_heavy_deps
    require_heavy_deps()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        err.print("[yellow]No GPU: fine-tuning on the CPU will be very slow.[/]")
    store = Store()
    ckpt = store.models_dir / SALSA_CHECKPOINT

    if not apply_only:
        items = _labelled(store)
        with console.status("loading audio and spectrograms"):
            pieces = bf.load_pieces(items, device, log=console.print)
        n_beats = int(sum(p.targets[0][0].sum() for p in pieces))
        console.print(f"{len(pieces)} marked tracks, {n_beats} labelled beats")
        if len(pieces) < 4:
            err.print("Need at least 4 marked tracks.")
            raise typer.Exit(1)
        params = _phrase_params(store)
        kw = dict(steps=steps, batch=batch, lr=lr, device=device, log=console.print)

        if cv:
            parts = bf.folds_by_artist(pieces, folds)
            rows, per_track = [], []
            for fi, test in enumerate(parts):
                train = [p for i, p in enumerate(pieces) if i not in test]
                console.print(f"[b]fold {fi + 1}/{len(parts)}[/]: training on {len(train)}, testing "
                              + ", ".join(pieces[i].name for i in test))
                model = bf.train(train, seed=seed + fi, **kw)
                # A phrase model that hasn't seen the held-out tracks either, so the counts are honest.
                net = None
                if params.method != "cues":
                    from .phrase_train import build_examples, train as train_net
                    ex = build_examples([(p.track, {"annotation": p.ann}) for p in train], params)
                    net = train_net([e for v in ex.values() for e in v], seed=seed + fi) if ex else None
                for i in test:
                    p = pieces[i]
                    meta, arrays = bf.predict(model, p, device)
                    r = bf.score_track(bf.with_results(p.track, meta, arrays), p.ann, params, net=net)
                    rows.append(r)
                    per_track.append((p.name, r))
                del model
                torch.cuda.empty_cache()
            tab = Table("held-out track", *[f"{m} {c}" for m in MODELS for c in ("beat F", "count")],
                        box=None, header_style="bold")
            for name, r in per_track:
                tab.add_row(name[:40], *[f"{r[m][k]:.2f}" if m in r else "-"
                                         for m in MODELS for k in ("raw_beat_f", "count_acc")])
            console.print(tab)
            summary = _summary(rows, "Held-out artists (beat-weighted). beat F / 1/5 F: the model's own beats and "
                                     "downbeats; grid F, 1/5 acc, count: after re-tracking and phrasing")
            (store.models_dir / "beat_this_salsa_cv.json").write_text(json.dumps(
                {"summary": summary, "tracks": {n: r for n, r in per_track}, "folds": folds, "steps": steps,
                 "lr": lr, "batch": batch}, indent=1))

        if save:
            console.print(f"[b]final model[/]: training on all {len(pieces)} tracks")
            model = bf.train(pieces, seed=seed, **kw)
            bf.save(model, ckpt, {"tracks": [p.name for p in pieces], "steps": steps, "lr": lr, "batch": batch})
            console.print(f"Saved [b]{ckpt}[/]")
            del model
            torch.cuda.empty_cache()
        if not (save and apply):
            return

    if not ckpt.exists():
        err.print(f"[red]No fine-tuned model at {ckpt}.[/]")
        raise typer.Exit(1)
    tracks = list(store.all_tracks())
    console.print(f"Adding fine-tuned beats to [b]{len(tracks)}[/] cached track(s)")
    failed = []
    add_beat_this(tracks, store, device=device, salsa=True,
                  on_done=lambda path, t, e: failed.append((path, e)) if e is not None else None)
    for path, e in failed:
        err.print(f"  [red]x[/] {path.name}: {e}")
    console.print(f"Done ({len(tracks) - len(failed)} ok). Use it with [b]--beat-model salsa[/] or BEAT_MODEL=salsa.")
