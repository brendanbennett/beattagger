"""beattagger command line interface."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from . import config
from .phrasing import PhraseParams, Phrasing, analyse_phrasing, evaluate, fmt_time
from .store import MissingAnalysis, Store, Track

app = typer.Typer(
    help="Tempo, genre and salsa-phrasing analysis for your music library.\n\n"
         "Typical loop: [b]analyze[/] (GPU, cached) -> [b]report[/] / [b]listen[/] -> [b]label[/] what you hear "
         "-> [b]tune[/] / [b]train[/] -> [b]tag[/].",
    rich_markup_mode="rich", no_args_is_help=True, add_completion=False,
)
console = Console(highlight=False)
err = Console(stderr=True, highlight=False)

PathsArg = typer.Argument(..., help="Audio files or directories (searched recursively).")


@app.callback()
def _options(beat_model: Optional[str] = typer.Option(
        None, "--beat-model", metavar="allin1|beatthis",
        help="Beat model for the grid, bars and phrasing (default: $BEATTAGGER_BEAT_MODEL, else allin1).")):
    if beat_model:
        if beat_model not in config.BEAT_MODELS:
            raise typer.BadParameter(f"must be one of {', '.join(config.BEAT_MODELS)}", param_hint="--beat-model")
        config.BEAT_MODEL = beat_model


# ---------------------------------------------------------------------------------------------------------
# helpers


def parse_time(s: str) -> float:
    """'83.2', '1:23.2' or '1:02:03'."""
    parts = [float(p) for p in s.strip().split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def _phrase_params(store: Store) -> PhraseParams:
    return PhraseParams.load(store.models_dir / "phrasing.json")


def resolve_track(store: Store, query: str, *, need_file: bool = False) -> Track:
    """A file path, or a case-insensitive substring of an analysed track's path."""
    p = Path(query).expanduser()
    if p.is_file():
        t = store.load(p)
        if t is None:
            err.print(f"[red]{p.name} hasn't been analysed yet.[/] Run: beattagger analyze {_q(p)}")
            raise typer.Exit(1)
        store.remember_path(t, p)
        return t
    q = query.lower()
    matches = [t for t in store.all_tracks() if any(q in Path(x).name.lower() for x in t.meta.get("paths", []))]
    if not matches:
        err.print(f"[red]No file or analysed track matching[/] '{query}'")
        raise typer.Exit(1)
    if len(matches) > 1:
        err.print(f"[yellow]'{query}' matches {len(matches)} tracks, be more specific:[/]")
        for t in matches[:20]:
            err.print(f"  {t.name}")
        raise typer.Exit(1)
    t = matches[0]
    t.path = t.local_path()
    if t.path is None and need_file:
        err.print(f"[red]Found the analysis but none of its paths exist here:[/] {t.meta['paths']}\n"
                  f"Add a prefix mapping to {config.HOME / 'path_map.json'}, e.g. "
                  '{"/music": "/mnt/music/navidrome"}')
        raise typer.Exit(1)
    return t


def _q(p: Path) -> str:
    return f'"{p}"' if " " in str(p) else str(p)


def _find(paths: List[Path]) -> list[Path]:
    from .analysis import find_audio
    files = find_audio(paths)
    if not files:
        err.print("[red]No audio files found.[/]")
        raise typer.Exit(1)
    return files


def run_analysis(store: Store, files: list[Path], force: bool = False, batch: int = 4,
                 keep_stems: bool = False) -> None:
    todo = [f for f in files if force or not store.has(f)]
    # Cached, but from before Beat This! was added: run just that pass.
    cached = [store.load(f) for f in files if f not in todo]
    add_beat_this_to(store, [t for t in cached if t is not None and "bt_beats" not in t.meta])
    if not todo:
        return
    from .analysis import analyse
    console.print(f"Analysing [b]{len(todo)}[/] file(s) ({len(files) - len(todo)} already cached)")
    failures = []
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console, transient=False) as prog:
        task = prog.add_task("analysing", total=len(todo))

        def done(path, track, exc):
            prog.advance(task)
            if exc is not None:
                failures.append((path, exc))
                prog.console.print(f"  [red]x[/] {path.name}: {exc}")
            else:
                prog.console.print(f"  [green]ok[/] {path.name}  [dim]{track.bpm:.1f} bpm[/]")

        analyse(todo, store, on_done=done, batch=batch, keep_stems=keep_stems)
    if failures:
        err.print(f"[red]{len(failures)} failed[/]")


# ---------------------------------------------------------------------------------------------------------
# analyze


def add_beat_this_to(store: Store, tracks: list[Track]) -> None:
    if not tracks:
        return
    from .analysis import add_beat_this
    console.print(f"Adding Beat This! to [b]{len(tracks)}[/] already-analysed track(s)")
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console, transient=False) as prog:
        task = prog.add_task("beat this", total=len(tracks))

        def done(path, track, exc):
            prog.advance(task)
            if exc is not None:
                prog.console.print(f"  [red]x[/] {path.name}: {exc}")
            else:
                prog.console.print(f"  [green]ok[/] {path.name}  [dim]{len(track.meta['bt_beats'])} beats[/]")

        add_beat_this(tracks, store, on_done=done)


@app.command()
def analyze(paths: Optional[List[Path]] = typer.Argument(None, help="Audio files or directories (searched recursively)."),
            force: bool = typer.Option(False, "--force", "-f", help="Re-analyse even if cached."),
            cached: bool = typer.Option(False, "--cached", help="Add Beat This! to every cached track missing it."),
            batch: int = typer.Option(4, help="Tracks per Demucs batch (temporary stems use ~200MB each)."),
            keep_stems: bool = typer.Option(False, help="Cache the stems (~10 MB/track) so `features` needs no GPU.")):
    """Run the neural analysis (GPU) and cache it. Doesn't touch your files.

    Cached tracks analysed before Beat This! was added only get the (quick) Beat This! pass.
    """
    store = Store()
    if cached:
        add_beat_this_to(store, [t for t in store.all_tracks() if "bt_beats" not in t.meta])
    if paths:
        run_analysis(store, _find(paths), force=force, batch=batch, keep_stems=keep_stems)
    elif not cached:
        err.print("[red]Give audio files/directories, or --cached.[/]")
        raise typer.Exit(1)


@app.command()
def features(tracks: Optional[List[str]] = typer.Argument(None, metavar="[TRACK]...",
                                                          help="File paths or parts of analysed file names."),
             labelled: bool = typer.Option(False, "--labelled", help="Every track you've labelled or marked."),
             stale: bool = typer.Option(False, "--stale", help="Every cached track with old-version features."),
             keep_stems: bool = typer.Option(True, help="Cache the stems so the next refresh needs no GPU.")):
    """Recompute the stem features (bass/piano chroma, onsets, loudness) of analysed tracks.

    Much cheaper than `analyze -f`: allin1 and Beat This! aren't re-run. Uses cached stems if the track has
    them, otherwise runs Demucs (GPU, so use the Docker image) and caches the stems.
    """
    from .analysis import FEATURES_VERSION, refresh_features
    store = Store()
    todo: list[Track] = [resolve_track(store, q) for q in tracks or []]
    if labelled:
        todo += [t for t, _ in _labelled(store)]
    if stale:
        todo += [t for t in store.all_tracks() if t.meta.get("features_version", 1) < FEATURES_VERSION]
    todo = list({t.key: t for t in todo}.values())
    if not todo:
        err.print("[red]Nothing to do: give tracks, --labelled or --stale.[/]")
        raise typer.Exit(1)
    console.print(f"Recomputing features for [b]{len(todo)}[/] track(s)")
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console, transient=False) as prog:
        task = prog.add_task("features", total=len(todo))

        def done(path, track, exc):
            prog.advance(task)
            if exc is not None:
                prog.console.print(f"  [red]x[/] {path.name}: {exc}")
            else:
                prog.console.print(f"  [green]ok[/] {path.name}"
                                   + ("  [dim]stems cached[/]" if track.meta.get("stems_cached") else ""))

        refresh_features(todo, store, keep_stems=keep_stems, on_done=done)


# ---------------------------------------------------------------------------------------------------------
# report


def _grid(track: Track, ph: Phrasing) -> Text:
    """Bars as 1/5 cells, one row per section, shifts in red, irregular bars in yellow."""
    bars = ph.bars
    shift_bars = {s.bar for s in ph.shifts}
    irregular = set(bars.irregular())
    segs = track.segments
    out = Text()
    seg_i = -1
    col = 0
    for i in range(len(bars)):
        t = bars.times[i]
        new_seg = seg_i + 1 < len(segs) and t >= segs[seg_i + 1]["start"] - 0.15
        while seg_i + 1 < len(segs) and t >= segs[seg_i + 1]["start"] - 0.15:
            seg_i += 1
        if i == 0 or new_seg or col >= 16:
            if i:
                out.append("\n")
            label = segs[seg_i]["label"] if new_seg and seg_i >= 0 else ""
            out.append(f"{fmt_time(t):>7} {label:<7}", style="dim" if not label else "cyan")
            col = 0
        c = ph.counts[bars.starts[i]]
        L = bars.lengths[i]
        if i in irregular:
            cell, style = f"{L}b", "bold yellow"
        elif i == 0 and L < 4:
            cell, style = "↑", "dim"
        else:
            cell = "1" if c == 1 else "5" if c == 5 else str(c)
            style = "bold" if c == 1 else ""
        if i in shift_bars:
            style = "bold white on red"
        out.append("  " if (c == 1 and col) else " ")
        out.append(f"{cell:>2}", style=style)
        col += 1
    return out


@app.command()
def report(track_ref: str = typer.Argument(..., metavar="TRACK", help="File path, or part of an analysed file name."),
           grid: bool = typer.Option(True, help="Show the bar-by-bar 1/5 grid."),
           cues: bool = typer.Option(False, help="Show per-bar cue scores (for debugging the phrasing model)."),
           fixed_meter: bool = typer.Option(False, help="Use allin1's fixed 4/4 downbeats instead of re-tracking."),
           allin1_beats: bool = typer.Option(False, help="Use the beat model's raw beats instead of re-tracking the tempo."),
           as_json: bool = typer.Option(False, "--json", help="Machine-readable output.")):
    """Tempo, sections, irregular bars and phrase shifts for one track."""
    from . import tags as tagmod
    store = Store()
    t = resolve_track(store, track_ref)
    params = _phrase_params(store)
    if allin1_beats:
        params.beat_source = "allin1"
    ph = analyse_phrasing(t, params, allow_irregular=not fixed_meter)
    ti = tagmod.read(t.path) if t.path and t.path.exists() else None
    genre_pred = None
    try:
        from .learn import GenreModel
        gm = GenreModel.load(store)
        genre_pred = gm.predict(t) if gm else None
    except Exception:  # sklearn not installed on this machine, or model from another sklearn version
        pass

    if as_json:
        print(json.dumps({
            "file": str(t.path), "bpm": ph.grid.bpm, "allin1_bpm": t.bpm, "key": t.key,
            "bars": len(ph.bars), "irregular_bars": [
                {"time": float(ph.bars.times[i]), "beats": int(ph.bars.lengths[i])} for i in ph.bars.irregular()],
            "shifts": [{"time": s.time, "kind": s.kind, "expected": s.expected, "actual": s.actual,
                        "strength": s.strength} for s in ph.shifts],
            "phase_margin": ph.phase_margin, "segments": t.segments,
            "genre_prediction": genre_pred[0] if genre_pred else None,
            "labels": t.labels,
        }, indent=1))
        return

    console.rule(f"[b]{t.name}")
    g = ph.grid
    tempo = f"[b]{g.bpm:.1f}[/] bpm"
    bm = config.BEAT_MODEL
    if g.source == "retrack" and abs(np.log2(max(g.factor, 1e-3))) > 0.2:
        tempo += f" [dim]({bm} said {g.bpm / g.factor:.0f}: re-tracked x{g.factor:.2g})[/]"
    elif g.source == "allin1":
        tempo += f" [dim]({bm} beats)[/]"
    if bm != "allin1":
        tempo += f" [dim]beat model: {bm}[/]"
    if ti and ti.bpm:
        tempo += f"   tag: {ti.bpm:g}{' (auto)' if ti.bpm_is_auto else ''}"
    from .learn import tag_bpm
    conv = tag_bpm(t, store, config.BPM_MODE, ti.genres if ti else None)
    if round(conv) != round(t.bpm):
        tempo += f"   would tag: {round(conv)} ({config.BPM_MODE})"
    console.print(tempo)
    if ti and ti.genres:
        console.print(f"genre tag: {'; '.join(ti.genres)}")
    if genre_pred:
        top = sorted(genre_pred[1].items(), key=lambda kv: -kv[1])[:4]
        console.print(f"genre model: [b]{'; '.join(genre_pred[0])}[/]  "
                      f"[dim]({', '.join(f'{g} {p:.2f}' for g, p in top)})[/]")

    bars = ph.bars
    irr = bars.irregular()
    console.print(f"{len(bars)} bars; "
                  + ("[green]all 4-beat[/]" if not irr else
                     f"[yellow]{len(irr)} irregular:[/] " + ", ".join(
                         f"{fmt_time(bars.times[i])} ({bars.lengths[i]} beats)" for i in irr)))
    db_off = t.labels.get("downbeat_offset")
    if db_off:
        console.print(f"[dim]downbeats moved by {db_off:+d} beats (your label)[/]")
    conf = "strong" if ph.phase_margin > 15 else "weak" if ph.phase_margin < 5 else "moderate"
    console.print(f"1-vs-5 choice: {conf} [dim](margin {ph.phase_margin:.1f})[/]")
    if ph.shifts:
        console.print(f"[b red]{len(ph.shifts)} phrase shift(s):[/]")
        for s in ph.shifts:
            console.print(f"  {fmt_time(s.time):>7}  {s.kind:<8} music restarts on [b]{s.actual}[/] where the dancer "
                          f"expects {s.expected}   [dim]"
                          + (f"strength {s.strength:.1f}" if np.isfinite(s.strength)
                             else f"after a {ph.bars.lengths[s.bar - 1]}-beat bar") + "[/]")
    else:
        console.print("[green]No phrase shifts: steady 8-counts.[/]")
    if grid:
        console.print()
        console.print(_grid(t, ph))
        console.print("[dim]Each number is a bar: 1 = counts 1-4, 5 = counts 5-8.  "
                      "[on red] red [/on red] = phrase shift, [yellow]Nb[/] = bar of N beats.[/]")
    if cues:
        tab = Table("bar", "time", "len", "count", *ph.cues.keys(), "score", box=None)
        for i in range(len(bars)):
            tab.add_row(str(i), fmt_time(bars.times[i]), str(bars.lengths[i]), str(ph.counts[bars.starts[i]]),
                        *(f"{v[i]:+.1f}" for v in ph.cues.values()), f"{ph.score[i]:+.1f}")
        console.print(tab)
    if t.labels:
        res = evaluate(ph, t.labels)
        console.print(f"[dim]vs your labels: {res}[/]")


# ---------------------------------------------------------------------------------------------------------
# listen


@app.command()
def listen(track_ref: str = typer.Argument(..., metavar="TRACK"),
           start: str = typer.Option("0", "--start", "-s", help="Start time, e.g. 1:30."),
           duration: Optional[str] = typer.Option(None, "--duration", "-d", help="Length, e.g. 45 or 1:00."),
           mode: str = typer.Option("counts", "--mode", "-m",
                                    help="counts: accent the 1 and 5 of the 8-count (phrasing model). "
                                         "bars: raw allin1 downbeats. beats: every beat the same."),
           out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write to a file (wav/mp3/opus/flac) "
                                                                         "instead of playing."),
           music: float = typer.Option(0.6, help="Music volume (0-1)."),
           click: float = typer.Option(1.0, help="Click volume."),
           right: bool = typer.Option(False, "--right", help="Clicks in the right ear only."),
           marked: bool = typer.Option(False, "--marked", help="Click your hand-marked beats/counts instead of the model's.")):
    """Play the track with a click track so you can check beats, downbeats and the 1/5 by ear.

    Sounds: high click = 1, mid click = 5, soft tick = other beats, low thud = beats of an irregular bar,
    long high ping = phrase shift. In the player: space pauses, left/right seek 10s, q quits.
    """
    from .listen import click_events, play, render
    store = Store()
    t = resolve_track(store, track_ref, need_file=True)
    ph = analyse_phrasing(t, _phrase_params(store)) if mode == "counts" else None
    ev = click_events(ph, beats=t.beats, downbeats=t.downbeats, mode=mode)
    if marked:
        from .annotation import compute_counts, regions_of, shift_mask
        ann = t.labels.get("annotation")
        if not ann:
            err.print("[red]No hand marks for this track yet.[/] Use: beattagger mark")
            raise typer.Exit(1)
        bt = [b[0] for b in ann["beats"]]
        cnt = compute_counts([int(b[1]) for b in ann["beats"]])
        ev = [(x, "one" if c == 1 else "five" if c == 5 else "beat") for x, c in zip(bt, cnt)]
        ev += [(x, "shift") for x, s in zip(bt, shift_mask(bt, cnt, regions_of(ann))) if s]
        ph = None
    s = parse_time(start)
    d = parse_time(duration) if duration else None
    console.print(f"Rendering [b]{t.name}[/] from {fmt_time(s)}"
                  + (f" for {d:.0f}s" if d else "") + f" ({mode} mode)")
    if ph is not None and ph.shifts:
        console.print("shifts at " + ", ".join(fmt_time(x.time) for x in ph.shifts))
    samples = render(t.path, ev, start=s, duration=d, music_gain=music, click_gain=click, clicks_only_side=right)
    if out:
        from . import audio
        audio.encode(samples, out)
        console.print(f"Wrote {out}")
    else:
        console.print("[dim]Playing (time shown is relative to --start). Close the window or press q to stop.[/]")
        play(samples, title=f"{t.name} [{mode}] from {fmt_time(s)}")


# ---------------------------------------------------------------------------------------------------------
# labels / evaluation / tuning


@app.command()
def label(track_ref: str = typer.Argument(..., metavar="TRACK"),
          one: List[str] = typer.Option([], "--one", help="A time where the dancers' 1 really is. Give one near "
                                                          "the start, plus one after every shift. Repeatable."),
          shift: List[str] = typer.Option([], "--shift", help="Time of a real phrase shift. Repeatable."),
          no_shifts: bool = typer.Option(False, "--no-shifts", help="This track has no phrase shifts."),
          correct: bool = typer.Option(False, "--correct", help="The current prediction is right: store it as truth."),
          bpm: Optional[float] = typer.Option(None, "--bpm", help="Roughly the right quarter-note tempo (fixes the "
                                                                   "tempo octave if beats are at half/double speed)."),
          downbeat_offset: Optional[int] = typer.Option(None, "--downbeat-offset",
                                                        help="Detected downbeats are N beats early (+) / late (-). "
                                                             "Applied in report/listen/tag."),
          note: Optional[str] = typer.Option(None, help="Free text note."),
          clear: bool = typer.Option(False, "--clear", help="Delete this track's labels.")):
    """Record what you heard, to evaluate and tune the phrasing model."""
    store = Store()
    t = resolve_track(store, track_ref)
    lab = {} if clear else dict(t.labels)
    if correct:
        ph = analyse_phrasing(t, _phrase_params(store))
        ones = [float(ph.ones()[0])] if len(ph.ones()) else []
        ones += [s.time for s in ph.shifts]
        lab["ones"] = sorted(set(round(x, 3) for x in ones))
        lab["shifts"] = [round(s.time, 3) for s in ph.shifts]
        lab["no_shifts"] = not ph.shifts
    if one:
        lab["ones"] = sorted(set(lab.get("ones", []) + [parse_time(x) for x in one]))
    if shift:
        lab["shifts"] = sorted(set(lab.get("shifts", []) + [parse_time(x) for x in shift]))
        lab["no_shifts"] = False
    if no_shifts:
        lab["shifts"], lab["no_shifts"] = [], True
    if downbeat_offset is not None:
        lab["downbeat_offset"] = downbeat_offset
    if bpm is not None:
        lab["bpm"] = bpm
    if note:
        lab["note"] = note
    lab["name"] = t.name
    store.set_labels(t.key, lab)
    console.print(f"Labels for [b]{t.name}[/]: {json.dumps(lab)}")


def _labelled(store: Store) -> list[tuple[Track, dict]]:
    out = []
    for f in sorted((store.home / "labels").glob("*.json")):
        t = store.load_key(f.stem)
        lab = json.loads(f.read_text())
        if t is not None and (lab.get("ones") or "shifts" in lab or lab.get("annotation")):
            out.append((t, lab))
    return out


def _score(results: list[dict], beat_results: list[dict] | None = None) -> tuple[float, dict]:
    oc = sum(r.get("ones_correct", 0) for r in results)
    ot = sum(r.get("ones_total", 0) for r in results)
    tp = sum(r.get("shift_tp", 0) for r in results)
    tr = sum(r.get("shift_truth", 0) for r in results)
    pp = sum(r.get("shift_pred", 0) for r in results)
    po = sum(r.get("shift_pred_ok", 0) for r in results)
    acc = oc / ot if ot else 1.0
    rec = tp / tr if tr else 1.0
    prec = po / pp if pp else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    parts = {"ones_acc": acc, "ones": f"{oc}/{ot}", "shift_precision": prec, "shift_recall": rec,
             "shifts_pred": pp, "shifts_true": tr}
    if beat_results:  # hand-marked beats: 8-count accuracy is what matters most
        w = np.array([b["beats_ref"] for b in beat_results], float)
        cnt = float(np.average([b["count_acc"] for b in beat_results], weights=w))
        bf = float(np.average([b["beat_f"] for b in beat_results], weights=w))
        parts.update(count_acc=cnt, beat_f=bf)
        return 0.5 * cnt + 0.2 * bf + 0.15 * acc + 0.15 * f1, parts
    return 0.6 * acc + 0.4 * f1, parts


@app.command("eval")
def eval_cmd(fixed_meter: bool = typer.Option(False, help="Use allin1's fixed 4/4 downbeats.")):
    """Score the phrasing model against everything you've labelled."""
    store = Store()
    items = _labelled(store)
    if not items:
        console.print("No labels yet. Use [b]beattagger label[/] after listening to a few tracks.")
        raise typer.Exit()
    p = _phrase_params(store)
    from .annotation import beat_metrics
    tab = Table("track", "reviewed", "beat F", "1/5 acc", "count acc", "1s right", "shifts true", "shifts predicted",
                box=None, header_style="bold")
    results, bm_all = [], []
    for t, lab in items:
        ph = analyse_phrasing(t, p, allow_irregular=not fixed_meter)
        r = evaluate(ph, lab)
        results.append(r)
        ann = lab.get("annotation")
        bm = beat_metrics(ann, ph.bars.beat_times, ph.counts) if ann and ann.get("reviewed_until") else {}
        if bm:
            bm_all.append(bm)
        f = lambda k: f"{bm[k]:.2f}" if bm.get(k) is not None else "-"  # noqa: E731
        tab.add_row(t.name[:44], fmt_time(ann["reviewed_until"]) if ann else "-", f("beat_f"), f("downbeat_acc"),
                    f("count_acc"), f"{r.get('ones_correct', '-')}/{r.get('ones_total', '-')}",
                    str(r.get("shift_truth", "-")), f"{r.get('shift_pred', '-')} ({r.get('shift_pred_ok', '-')} ok)")
    console.print(tab)
    if bm_all:
        w = np.array([b["beats_ref"] for b in bm_all], float)
        avg = {k: float(np.average([b[k] or 0 for b in bm_all], weights=w)) for k in ("beat_f", "downbeat_acc", "count_acc")}
        console.print("[b]hand-marked beats[/] (weighted by beats): "
                      + "  ".join(f"{k} {v:.3f}" for k, v in avg.items()))
    total, parts = _score(results, bm_all)
    console.print(f"[b]score {total:.3f}[/]  {parts}")


@app.command("train-phrase")
def train_phrase(cv: bool = typer.Option(True, help="Leave-one-track-out cross-validation first."),
                 curve: bool = typer.Option(False, help="Learning curve: held-out accuracy vs. training tracks."),
                 steps: int = typer.Option(1500, help="Training steps per model."),
                 seed: int = typer.Option(0),
                 save: bool = typer.Option(True, help="Train on every marked track and save the model.")):
    """Train the learned 8-count model (phrase_net) on your hand-marked tracks. Needs torch.

    Cross-validation trains on all tracks but one and scores the held-out track on the selected beat model's grid,
    next to the hand-tuned cue model. Tracks need new-style features (`beattagger features --labelled`).
    """
    from .annotation import beat_metrics
    from .phrase_train import build_examples, save as save_net, train
    store = Store()
    items = _labelled(store)
    with console.status("building training data"):
        ex = build_examples(items)
    old = [t.name for t, lab in items if lab.get("annotation") and t.key not in ex]
    if old:
        console.print(f"[yellow]Skipping {len(old)} track(s) with old features[/] (run `beattagger features "
                      f"--labelled`): {', '.join(old)}")
    by_key = {t.key: (t, lab) for t, lab in items if t.key in ex}
    keys = list(by_key)
    if len(keys) < 3:
        console.print(f"Only {len(keys)} usable marked track(s); need at least 3.")
        raise typer.Exit(1)
    n_lab = sum(int((e.y >= 0).sum()) for k in keys for e in ex[k] if e.grid == "marked")
    console.print(f"{len(keys)} tracks, {n_lab} labelled beats")
    models = [config.BEAT_MODEL]  # trained and scored on the selected beat model's grid only
    p_net, p_cue = _phrase_params(store), _phrase_params(store)
    p_net.method, p_cue.method = "net", "cues"

    def score(t, lab, net, methods=("cues", "net"), jump=None) -> dict:
        """{(model, method): beat_metrics + evaluate} for one held-out track."""
        out = {}
        saved = config.BEAT_MODEL
        pn = PhraseParams(**{**p_net.__dict__, "net_jump_cost": jump}) if jump is not None else p_net
        try:
            for m in models:
                config.BEAT_MODEL = m
                for name, p, n in (("cues", p_cue, None), ("net", pn, net)):
                    if name not in methods:
                        continue
                    ph = analyse_phrasing(t, p, net=n)
                    out[m, name] = {**beat_metrics(lab["annotation"], ph.bars.beat_times, ph.counts),
                                    **evaluate(ph, lab)}
        finally:
            config.BEAT_MODEL = saved
        return out

    def train_on(ks, s=seed):
        return train([e for k in ks for e in ex[k]], steps=steps, seed=s)

    jump_cost = None
    if cv:
        held = {}
        tab = Table("held-out track", *[f"{m} {k}" for m in models for k in ("cues", "net")], "shifts true",
                    *[f"{m} net shifts" for m in models], box=None, header_style="bold")
        allres = []
        with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                      console=console, transient=True) as prog:
            task = prog.add_task("cross-validating", total=len(keys))
            for k in keys:
                t, lab = by_key[k]
                held[k] = train_on([j for j in keys if j != k])
                r = score(t, lab, held[k])
                allres.append(r)
                cell = lambda m, n: f"{r[m, n].get('downbeat_acc', 0):.2f}/{r[m, n].get('count_acc', 0):.2f}"  # noqa: E731
                tab.add_row(t.name[:40], *[cell(m, n) for m in models for n in ("cues", "net")],
                            str(r[models[0], "net"].get("shift_truth", "-")),
                            *[f"{r[m, 'net'].get('shift_pred', '-')} ({r[m, 'net'].get('shift_pred_ok', '-')} ok)"
                              for m in models])
                prog.advance(task)
        console.print("[b]Leave-one-track-out[/] (cells: 1/5 accuracy / count accuracy on the held-out track)")
        console.print(tab)
        for m in models:
            for n in ("cues", "net"):
                rs = [r[m, n] for r in allres]
                w = np.array([x.get("beats_ref", 0) for x in rs], float)
                avg = lambda f: float(np.average([x.get(f) or 0 for x in rs], weights=w))  # noqa: E731
                tp, tr, pp = (sum(x.get(f, 0) for x in rs) for f in ("shift_tp", "shift_truth", "shift_pred"))
                ok = sum(x.get("shift_pred_ok", 0) for x in rs)
                console.print(f"  {m:8} {n:4}  beat_f {avg('beat_f'):.3f}  1/5 {avg('downbeat_acc'):.3f}  "
                              f"count {avg('count_acc'):.3f}  shifts: recall {tp}/{tr}, precision {ok}/{pp}")

        # The decoder's jump cost doesn't change the network, so pick it on the held-out predictions.
        sweep = Table("jump cost", *[f"{m} {k}" for m in models for k in ("score", "count", "shifts R", "shifts P")],
                      box=None, header_style="bold")
        # Chosen on the selected beat model's grid only (the others are just shown). A 2026-12-02 sweep on 80
        # tracks peaked at 90-300 on the salsa grid, so the range goes well past the old maximum of 30.
        best = (-1.0, None)
        for j in (8, 16, 30, 45, 60, 90, 130, 200, 300, 500):
            rs = [score(*by_key[k], held[k], methods=("net",), jump=j) for k in keys]
            cells, tot = [], 0.0
            for m in models:
                s_, parts = _score([r[m, "net"] for r in rs], [r[m, "net"] for r in rs])
                if m == config.BEAT_MODEL or config.BEAT_MODEL not in models:
                    tot += s_
                cells += [f"{s_:.3f}", f"{parts['count_acc']:.3f}", f"{parts['shift_recall']:.2f}",
                          f"{parts['shift_precision']:.2f} ({parts['shifts_pred']})"]
            sweep.add_row(str(j), *cells)
            if tot > best[0]:
                best = (tot, j)
        jump_cost = best[1]
        console.print("[b]Decoder jump cost[/] (held-out; score as in `eval`)")
        console.print(sweep)
        console.print(f"Using jump cost [b]{jump_cost}[/]")

    if curve:
        rng = random.Random(seed)
        sizes = sorted({s for s in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32) if s < len(keys)} | {len(keys) - 1})
        res: dict[int, list[dict]] = {s: [] for s in sizes}
        with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                      console=console, transient=True) as prog:
            task = prog.add_task("learning curve", total=len(sizes) * len(keys))
            for k in keys:
                others = [j for j in keys if j != k]
                for s in sizes:
                    sub = rng.sample(others, s)
                    r = score(*by_key[k], train_on(sub, s=seed + s))
                    res[s].append({f"{m} {n}": r[m, n] for m in models for n in ("cues", "net")}
                                  | {"beats": r[models[0], "net"].get("beats_ref", 0)})
                    prog.advance(task)
        tab = Table("training tracks", *[f"{m} count acc" for m in models], *[f"{m} 1/5 acc" for m in models],
                    box=None, header_style="bold")
        curve_out = {}
        for s in sizes:
            w = np.array([x["beats"] for x in res[s]], float)
            ca = {m: float(np.average([x[f"{m} net"].get("count_acc") or 0 for x in res[s]], weights=w)) for m in models}
            da = {m: float(np.average([x[f"{m} net"].get("downbeat_acc") or 0 for x in res[s]], weights=w)) for m in models}
            curve_out[s] = {"count_acc": ca, "downbeat_acc": da}
            tab.add_row(str(s), *[f"{ca[m]:.3f}" for m in models], *[f"{da[m]:.3f}" for m in models])
        console.print("[b]Learning curve[/] (each track held out in turn, trained on a random subset of the rest)")
        console.print(tab)
        (store.models_dir / "phrase_net_curve.json").write_text(json.dumps(curve_out, indent=1))

    if save:
        with console.status(f"training on all {len(keys)} tracks"):
            model = train_on(keys)
        f = store.models_dir / "phrase_net.npz"
        save_net(model, f, {"tracks": [by_key[k][0].name for k in keys],
                            **({"jump_cost": jump_cost} if jump_cost is not None else {})})
        console.print(f"Saved [b]{f}[/]. `report`, `eval`, `mark` and `tag` now use it for tracks with new features.")


@app.command()
def tune(trials: int = typer.Option(200, help="Random-search trials."),
         seed: int = typer.Option(0),
         save: bool = typer.Option(True, help="Save the best parameters as the new default.")):
    """Tune the phrasing model's weights and penalties on your labels."""
    store = Store()
    items = _labelled(store)
    if len(items) < 3:
        console.print(f"Only {len(items)} labelled track(s); mark a few more first (aim for 15+).")
        raise typer.Exit(1)
    rng = random.Random(seed)
    base = _phrase_params(store)
    base.method = "cues"  # tune fits the cue model's weights; the learned model has its own `train-phrase`

    from .annotation import beat_metrics

    def run(p):
        res, bms = [], []
        for t, lab in items:
            ph = analyse_phrasing(t, p)
            res.append(evaluate(ph, lab))
            ann = lab.get("annotation")
            if ann and ann.get("reviewed_until"):
                bm = beat_metrics(ann, ph.bars.beat_times, ph.counts)
                if bm:
                    bms.append(bm)
        return _score(res, bms)

    best_p, (best_s, best_parts) = base, run(base)
    console.print(f"current: {best_s:.3f} {best_parts}")
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=console) as prog:
        task = prog.add_task(f"best {best_s:.3f}", total=trials)
        for _ in range(trials):
            src = best_p if rng.random() < 0.7 else PhraseParams()
            p = PhraseParams(**{**src.__dict__})
            for name in ("w_section", "w_novelty", "w_tonic", "w_vocal", "w_downbeat", "w_pattern"):
                if rng.random() < 0.5:
                    setattr(p, name, max(0.0, getattr(p, name) + rng.gauss(0, 0.4)))
            if rng.random() < 0.5:
                p.shift_cost = max(0.5, p.shift_cost * np.exp(rng.gauss(0, 0.3)))
            if rng.random() < 0.3:
                p.short_bar_cost = max(1.0, p.short_bar_cost * np.exp(rng.gauss(0, 0.3)))
            if rng.random() < 0.3:
                p.onset_weight = max(0.0, p.onset_weight * np.exp(rng.gauss(0, 0.4)))
            if rng.random() < 0.2:
                p.bar_offset_fast = rng.choice([-1, 0, 1, 2])
            if rng.random() < 0.2:
                p.bar_offset = rng.choice([-1, 0, 1])
            s, parts = run(p)
            if s > best_s:
                best_p, best_s, best_parts = p, s, parts
                prog.update(task, description=f"best {best_s:.3f}")
            prog.advance(task)
    console.print(f"best: {best_s:.3f} {best_parts}")
    console.print(json.dumps(best_p.__dict__, indent=1))
    if save:
        best_p.save(store.models_dir / "phrasing.json")
        console.print(f"Saved to {store.models_dir / 'phrasing.json'}")


# ---------------------------------------------------------------------------------------------------------
# scan / train / tag


@app.command()
def scan(paths: List[Path] = PathsArg,
         analyse_missing: bool = typer.Option(False, "--analyse", help="Analyse uncached files first (GPU)."),
         only_shifts: bool = typer.Option(False, "--shifts", help="Only list tracks with shifts or odd bars.")):
    """Summary table for many tracks: tempo, odd bars, phrase shifts, genre."""
    from . import tags as tagmod
    store = Store()
    files = _find(paths)
    if analyse_missing:
        run_analysis(store, files)
    params = _phrase_params(store)
    gm = None
    try:
        from .learn import GenreModel
        gm = GenreModel.load(store)
    except Exception:
        pass
    tab = Table("track", "bpm", "tag", "odd bars", "shifts", "1/5", *(["genre (model)", "genre (tag)"] if gm else []),
                box=None, header_style="bold")
    missing = 0
    for f in files:
        t = store.load(f)
        if t is None:
            missing += 1
            continue
        ph = analyse_phrasing(t, params)
        irr = ph.bars.irregular()
        if only_shifts and not (ph.shifts or irr):
            continue
        ti = tagmod.read(f)
        row = [f.stem[:48], f"{ph.grid.bpm:.0f}", f"{ti.bpm:g}" if ti.bpm else "",
               ", ".join(f"{fmt_time(ph.bars.times[i])}" for i in irr[:3]) + ("…" if len(irr) > 3 else ""),
               ", ".join(fmt_time(s.time) for s in ph.shifts[:3]) + ("…" if len(ph.shifts) > 3 else ""),
               "strong" if ph.phase_margin > 15 else "weak" if ph.phase_margin < 5 else "ok"]
        if gm:
            row += ["; ".join(gm.predict(t)[0]), "; ".join(ti.genres)]
        tab.add_row(*row)
    console.print(tab)
    if missing:
        console.print(f"[yellow]{missing} file(s) not analysed yet[/] (add --analyse, or run analyze)")


@app.command()
def train(paths: List[Path] = PathsArg,
          what: str = typer.Option("all", help="genre, tempo or all"),
          min_count: int = typer.Option(5, help="Ignore genres with fewer tagged tracks than this."),
          analyse_missing: bool = typer.Option(False, "--analyse/--no-analyse",
                                               help="Analyse uncached files first (GPU, ~25s per track).")):
    """Learn from your existing tags: a genre classifier and your BPM convention (e.g. half-time)."""
    from . import tags as tagmod
    from .learn import train_genre, train_tempo
    store = Store()
    files = _find(paths)
    if analyse_missing:
        run_analysis(store, files)
    items, seen = [], set()
    for f in files:
        t = store.load(f)
        if t is not None and t.key not in seen:  # same audio in two playlists counts once
            seen.add(t.key)
            items.append((t, tagmod.read(f)))
    console.print(f"{len(items)} analysed tracks ({len(files) - len(items)} files skipped: not analysed or duplicates)")
    if what in ("tempo", "all"):
        m = train_tempo(items, store.models_dir / "tempo.json", min_count=min_count)
        console.print(f"[b]BPM convention[/]: tags agree with the grid tempo "
                      f"{m['raw_agreement']:.0%} as-is, {m['agreement']:.0%} at [b]x{m['factor']:g}[/]"
                      f"  (n={m['n']}, ratios tag/grid: {m['ratios']})")
        for g, d in m["by_genre"].items():
            console.print(f"  {g:<12} x{d['factor']:<5g} agreement {d['agreement']:.0%}  (n={d['n']})")
    if what in ("genre", "all"):
        rep = train_genre(items, store.models_dir / "genre.joblib", min_count=min_count)
        tab = Table("genre", "tracks", "precision", "recall", "F1", box=None, header_style="bold",
                    title="genre model (cross-validated, grouped by artist)")
        for g in rep.labels:
            m = rep.metrics[g]
            tab.add_row(g, str(m["n"]), f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['f1']:.2f}")
        console.print(tab)
        if rep.skipped:
            console.print(f"[dim]too few examples (<{min_count}), not learned: {rep.skipped}[/]")


@app.command()
def tag(paths: List[Path] = PathsArg,
        bpm: bool = typer.Option(True, "--bpm/--no-bpm", help="Write BPM."),
        force_bpm: bool = typer.Option(False, help="Overwrite BPMs you set by hand (not marked bpm-auto)."),
        genre: bool = typer.Option(False, "--genre", help="Write genre from the trained model."),
        force_genre: bool = typer.Option(False, help="Overwrite existing genre tags."),
        phrasing: bool = typer.Option(False, "--phrasing", help="Write a PHRASING tag (steady / shift times) and comment keywords "
                                    "(phr-/cnt-/beat-/tempo-...) for smart playlists."),
        dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Show what would change, write nothing."),
        analyse_missing: bool = typer.Option(True, "--analyse/--no-analyse")):
    """Write tags (BPM by default; genre and phrasing on request)."""
    store = Store()
    files = _find(paths)
    if analyse_missing:
        run_analysis(store, files)
    tag_files(store, files, bpm=bpm, force_bpm=force_bpm, genre=genre, force_genre=force_genre,
              phrasing=phrasing, dry_run=dry_run)


def tag_files(store: Store, files: list[Path], *, bpm=True, force_bpm=False, genre=False, force_genre=False,
              phrasing=False, dry_run=False, log=None) -> dict[Path, dict]:
    from . import tags as tagmod
    from .learn import tag_bpm
    log = log or console.print
    gm = None
    if genre:
        from .learn import GenreModel
        gm = GenreModel.load(store)
        if gm is None:
            log("[yellow]No genre model yet: run `beattagger train` first. Skipping genre.[/]")
    params = _phrase_params(store)
    written = {}
    for f in files:
        t = store.load(f)
        if t is None:
            log(f"  [yellow]skip[/] {f.name}: not analysed")
            continue
        ti = tagmod.read(f)
        changes = {}
        genres = ti.genres
        if gm is not None and (force_genre or not ti.genres):
            genres = gm.predict(t)[0]
            if genres != ti.genres:
                changes["genres"] = genres
        if bpm and (force_bpm or ti.bpm is None or ti.bpm_is_auto):
            b = tag_bpm(t, store, config.BPM_MODE, genres)
            if ti.bpm is None or round(b) != round(ti.bpm):
                changes["bpm"] = b
        if phrasing:
            from . import certainty
            ph = analyse_phrasing(t, params)
            summary = ph.summary(t.labels)  # hand marks overrule the model
            if summary != ti.phrasing:
                changes["phrasing"] = summary
            kw = certainty.keywords(certainty.compute(t, params))
            if kw != ti.keywords:
                changes["keywords"] = kw
        if not changes:
            log(f"  [dim]=[/] {f.name}")
            continue
        desc = ", ".join(f"{k}: {(' '.join(v) if k == 'keywords' else '; '.join(v) if isinstance(v, list) else round(v) if isinstance(v, float) else v)}"
                         for k, v in changes.items())
        log(f"  {'[cyan]would write[/]' if dry_run else '[green]wrote[/]'} {f.name}: {desc}")
        if not dry_run:
            tagmod.write(f, **changes)
            store.remember_path(t, f)
        written[f] = changes
    return written


# ---------------------------------------------------------------------------------------------------------
# watch / info


@app.command()
def watch(
    input_dir: Path = typer.Option(Path("/data/download"), envvar="INPUT_DIR"),
    output_dir: Path = typer.Option(Path("/data/tagged"), envvar="OUTPUT_DIR"),
    uncompressed_dir: Path = typer.Option(Path("/data/uncompressed"), envvar="UNCOMPRESSED_DIR"),
    genre: bool = typer.Option(False, "--genre", envvar="TAG_GENRE", help="Also tag genre (needs a trained model)."),
    phrasing: bool = typer.Option(False, "--phrasing", envvar="TAG_PHRASING", help="Also write PHRASING tags and comment keywords."),
):
    """Service mode: analyse + tag new downloads and move them to the output dir."""
    from .watch import run
    run(input_dir, output_dir, uncompressed_dir, genre=genre, phrasing=phrasing)


@app.command()
def mark(track_ref: Optional[str] = typer.Argument(None, metavar="[TRACK]", help="Track to open first (optional)."),
         port: int = typer.Option(8765, help="Local port (0 = any free port)."),
         browser: bool = typer.Option(True, "--browser/--no-browser", help="Open the page in your browser.")):
    """Open the beat-marking page: correct beats, pin the 1s, mark what you've reviewed.

    The same web app as `serve`. If the Docker service is running you can just open it instead.
    """
    from .server import serve as serve_app
    store = Store()
    key = resolve_track(store, track_ref).key if track_ref else None
    serve_app(_phrase_params(store), port=port, open_path=("/mark" + (f"?key={key}" if key else "")) if browser else None)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", envvar="BEATTAGGER_HOST", help="Address to listen on (0.0.0.0 in Docker)."),
    port: int = typer.Option(8765, envvar="BEATTAGGER_PORT", help="Port (0 = any free port)."),
    library: Optional[List[Path]] = typer.Option(
        None, "--library", "-l", help="Folder the Analyse page may browse (repeatable). Default: $BEATTAGGER_LIBRARY, "
                                      "else /music, the watcher's output dir and the host side of path_map.json."),
    watch_dirs: bool = typer.Option(False, "--watch", envvar="SERVE_WATCH",
                                    help="Also run the download watcher (its batches share the job queue)."),
    input_dir: Path = typer.Option(Path("/data/download"), envvar="INPUT_DIR"),
    output_dir: Path = typer.Option(Path("/data/tagged"), envvar="OUTPUT_DIR"),
    uncompressed_dir: Path = typer.Option(Path("/data/uncompressed"), envvar="UNCOMPRESSED_DIR"),
    genre: bool = typer.Option(False, "--genre", envvar="TAG_GENRE", help="Watcher: also tag genre."),
    phrasing: bool = typer.Option(False, "--phrasing", envvar="TAG_PHRASING", help="Watcher: also write PHRASING tags."),
    browser: bool = typer.Option(False, "--browser/--no-browser", help="Open the page in your browser."),
):
    """The web app: Analyse (browse the library, queue analysis and training, follow jobs) and Mark.

    GPU jobs run one at a time. In Docker this is the service's default command, with --watch.
    """
    from .server import serve as serve_app
    store = Store()
    watch = (dict(input_dir=input_dir, output_dir=output_dir, uncompressed_dir=uncompressed_dir, genre=genre,
                  phrasing=phrasing) if watch_dirs else None)
    serve_app(_phrase_params(store), host=host, port=port, roots=[p.resolve() for p in library] if library else None,
              watch=watch, open_path="/" if browser else None)


@app.command()
def info():
    """Where things are stored and what's been learned."""
    store = Store()
    n = sum(1 for _ in (store.home / "tracks").iterdir())
    nl = len(list((store.home / "labels").glob("*.json")))
    console.print(f"home: {store.home}  (BEATTAGGER_HOME)")
    console.print(f"analysed tracks: {n}   labelled: {nl}")
    console.print(f"BPM convention: {config.BPM_MODE}  (BEATTAGGER_BPM_MODE = beat | half | auto)")
    for name in ("genre.joblib", "tempo.json", "phrasing.json"):
        f = store.models_dir / name
        console.print(f"  {name:<14} {'[green]trained[/]' if f.exists() else '[dim]default / not trained[/]'}")


from . import cli_finetune  # noqa: E402,F401  (registers `finetune-beats`)


def main():
    try:
        app()
    except MissingAnalysis as e:
        err.print(f"[red]{e}[/]")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
