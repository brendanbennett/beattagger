"""Heavy analysis: Demucs stems -> All-In-One (beats, downbeats, sections, embeddings) -> beat-synchronous features,
plus Beat This! (beats, downbeats) on the full mix as an alternative beat model (see config.BEAT_MODEL).

Only this module needs torch / allin1 / madmom / librosa; everything downstream works from the stored results.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import audio
from .store import Store, Track

STEMS = ("bass", "drums", "other", "vocals")
# Rows of the onset-pattern feature: the drum stem is split into bands so congas/bongos (low/mid)
# and cowbell/clave/guiro/timbales (high) get their own rhythm patterns.
ONSET_ROWS = ("bass", "drums_low", "drums_mid", "drums_high", "other", "vocals")
DRUM_BANDS = ((0, 18), (18, 52), (52, 96))  # mel-band index ranges of a 96-band mel spectrogram
FEAT_SR = 22050
FEAT_HOP = 256
SUBDIV = 4  # 16th notes per beat
# 1: chroma_stft (10.8 Hz bins: can't resolve bass notes). 2: constant-Q chroma for bass and "other".
FEATURES_VERSION = 2
STEM_CACHE_BITRATE = "64k"  # cached stems: mono Opus in tracks/<key>/stems/, ~2.5 MB per stem for 5 minutes


def require_heavy_deps() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    try:
        import allin1  # noqa: F401
        import beat_this  # noqa: F401
        import librosa  # noqa: F401
        import torch  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            f"Analysis needs the GPU stack ({e.name} missing). Run it in the Docker image, e.g.\n"
            "  docker compose run --rm beattagger beattagger analyze /music/..."
        )


@contextlib.contextmanager
def _quiet(enabled: bool = True):
    """Silence allin1's chatty prints (demucs progress goes to the subprocess's stderr)."""
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def analyse(paths: list[Path], store: Store, *, device: str | None = None, batch: int = 4,
            on_done: Callable[[Path, Track | None, Exception | None], None] | None = None,
            verbose: bool = False, keep_stems: bool = False) -> None:
    """Analyse `paths` (all of them; caller decides what needs doing) and save to the store."""
    require_heavy_deps()
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    from allin1.helpers import run_inference
    from allin1.models import load_pretrained_model
    from allin1.spectrogram import extract_spectrograms

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with _quiet(not verbose):
        model = load_pretrained_model(model_name="harmonix-all", device=device)
    bt_model = load_beat_this(device)
    salsa_model = load_salsa(store, device)

    tmp_root = store.home / "tmp"
    tmp_root.mkdir(exist_ok=True)
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            tmp = Path(tmp)
            # demucs names output dirs by file stem: link inputs under unique names to avoid collisions.
            links = []
            for j, p in enumerate(chunk):
                link = tmp / "in" / f"t{j}{p.suffix.lower()}"
                link.parent.mkdir(exist_ok=True)
                link.symlink_to(p.resolve())
                links.append(link)
            try:
                with _quiet(not verbose):
                    demix_paths = _demix(links, tmp / "demix", device, verbose)
                    spec_paths = extract_spectrograms(demix_paths, tmp / "spec", multiprocess=False)
            except Exception as e:  # one bad file fails the demucs batch; retry individually
                if len(chunk) > 1:
                    for p in chunk:
                        analyse([p], store, device=device, batch=1, on_done=on_done, verbose=verbose,
                                keep_stems=keep_stems)
                    continue
                if on_done:
                    on_done(chunk[0], None, e)
                continue
            for p, link, stem_dir, spec_path in zip(chunk, links, demix_paths, spec_paths):
                try:
                    with torch.no_grad(), _quiet(not verbose):
                        res = run_inference(path=link, spec_path=spec_path, model=model, device=device,
                                            include_activations=True, include_embeddings=True)
                    t0 = time.time()
                    meta, arrays = _package(p, res, stem_dir)
                    bt_meta, bt_arrays = beat_this(p, bt_model, arrays["act_beat"].shape[-1])
                    meta.update(bt_meta)
                    arrays.update(bt_arrays)
                    if salsa_model is not None:
                        s_meta, s_arrays = beat_this(p, salsa_model, arrays["act_beat"].shape[-1], prefix="bs_",
                                                     name=SALSA_NAME)
                        meta.update(s_meta)
                        arrays.update(s_arrays)
                    meta["feature_seconds"] = round(time.time() - t0, 1)
                    track = store.save(p, meta, arrays)
                    if keep_stems:
                        track = store.update(track, {"stems_cached": cache_stems(stem_dir, track.dir)}, {})
                    if on_done:
                        on_done(p, track, None)
                except Exception as e:
                    if on_done:
                        on_done(p, None, e)
        if device == "cuda":
            torch.cuda.empty_cache()


BEAT_THIS_CHECKPOINT = "final0"  # trained on all of Beat This!'s data except GTZAN
BEAT_THIS_FPS = 50


SALSA_CHECKPOINT = "beat_this_salsa.ckpt"  # in models/, written by `beattagger finetune-beats`
SALSA_NAME = "beat_this/salsa-finetune"


def load_beat_this(device: str, checkpoint: str = BEAT_THIS_CHECKPOINT):
    from beat_this.inference import Audio2Frames
    return Audio2Frames(checkpoint, device=device)


def load_salsa(store: Store, device: str):
    """The fine-tuned Beat This! (beat model "salsa"), or None if it hasn't been trained."""
    f = store.models_dir / SALSA_CHECKPOINT
    return load_beat_this(device, str(f)) if f.exists() else None


def beat_this(path: Path, model, T: int, prefix: str = "bt_", name: str = f"beat_this/{BEAT_THIS_CHECKPOINT}",
              signal: np.ndarray | None = None) -> tuple[dict, dict]:
    """Beat This! beats/downbeats (minimal peak-picking, no DBN) and its activations resampled to FPS, T frames.
    `model` is an Audio2Frames; `signal` (mono, 22050 Hz) saves decoding the file again."""
    import torch
    from beat_this.model.postprocessor import Postprocessor

    sr = 22050
    if signal is None:
        signal = _load_mono(path, sr)
    beat_logits, db_logits = model(signal, sr)
    beats, downbeats = Postprocessor(type="minimal", fps=BEAT_THIS_FPS)(beat_logits, db_logits)
    act = lambda x: _to_fps(torch.sigmoid(x).cpu().numpy(), BEAT_THIS_FPS, T).astype(np.float16)  # noqa: E731
    meta = {f"{prefix}beats": [round(float(b), 4) for b in beats],
            f"{prefix}downbeats": [round(float(b), 4) for b in downbeats],
            f"{prefix}model": name}
    return meta, {f"{prefix}beat": act(beat_logits), f"{prefix}downbeat": act(db_logits)}


def add_beat_this(tracks: list[Track], store: Store, *, device: str | None = None,
                  on_done: Callable[[Path, Track | None, Exception | None], None] | None = None,
                  salsa: bool = False) -> None:
    """Add Beat This! results to already-analysed tracks (no Demucs / allin1 re-run). With `salsa`, the
    fine-tuned model's results instead (beat model "salsa")."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_salsa(store, device) if salsa else load_beat_this(device)
    if model is None:
        raise FileNotFoundError(f"no fine-tuned model: {store.models_dir / SALSA_CHECKPOINT}")
    kw = {"prefix": "bs_", "name": SALSA_NAME} if salsa else {}
    for t in tracks:
        path = t.path if t.path is not None and t.path.exists() else t.local_path()
        try:
            if path is None:
                raise FileNotFoundError(f"audio not found here: {t.meta.get('paths')}")
            meta, arrays = beat_this(path, model, t.arrays["act_beat"].shape[-1], **kw)
            new = store.update(t, meta, arrays)
            if on_done:
                on_done(path, new, None)
        except Exception as e:
            if on_done:
                on_done(path or Path(t.name), None, e)


def cache_stems(stem_dir: Path, track_dir: Path) -> bool:
    """Keep Demucs stems as small mono Opus files, so features can be recomputed without the GPU."""
    out = track_dir / "stems"
    out.mkdir(exist_ok=True)
    for stem in STEMS:
        tmp = out / f"{stem}.tmp.opus"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(stem_dir / f"{stem}.wav"), "-ac", "1",
                        "-c:a", "libopus", "-b:a", STEM_CACHE_BITRATE, str(tmp)], check=True)
        tmp.replace(out / f"{stem}.opus")
    return True


def _cached_stem_dir(track: Track) -> Path | None:
    d = track.dir / "stems"
    return d if all((d / f"{s}.opus").exists() for s in STEMS) else None


def refresh_features(tracks: list[Track], store: Store, *, device: str | None = None, keep_stems: bool = True,
                     on_done: Callable[[Path, Track | None, Exception | None], None] | None = None,
                     verbose: bool = False) -> None:
    """Recompute the frame features of analysed tracks (no allin1 / Beat This! re-run). Uses cached stems when
    there are some, otherwise runs Demucs again (GPU) and, with `keep_stems`, caches the stems for next time."""
    tmp_root = store.home / "tmp"
    tmp_root.mkdir(exist_ok=True)
    for t in tracks:
        name = Path(t.name)
        try:
            T = t.arrays["act_beat"].shape[-1]
            cached = _cached_stem_dir(t)
            if cached is not None:
                feats = frame_features(cached, T, ext="opus")
                stems_cached = True
            else:
                import torch
                device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                path = t.path if t.path is not None and t.path.exists() else t.local_path()
                if path is None:
                    raise FileNotFoundError(f"audio not found here: {t.meta.get('paths')}")
                with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
                    link = Path(tmp) / "in" / f"t0{path.suffix.lower()}"
                    link.parent.mkdir()
                    link.symlink_to(path.resolve())
                    stem_dir = _demix([link], Path(tmp) / "demix", device, verbose)[0]
                    feats = frame_features(stem_dir, T)
                    stems_cached = cache_stems(stem_dir, t.dir) if keep_stems else False
            new = store.update(t, {"features_version": FEATURES_VERSION, "stems_cached": stems_cached}, feats)
            if on_done:
                on_done(name, new, None)
        except Exception as e:
            if on_done:
                on_done(name, None, e)


def _demix(paths: list[Path], out: Path, device: str, verbose: bool) -> list[Path]:
    """Same as allin1.demix but with Demucs' progress output captured."""
    proc = subprocess.run(
        [sys.executable, "-m", "demucs.separate", "--out", str(out), "--name", "htdemucs",
         "--device", str(device), *map(str, paths)],
        capture_output=not verbose, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"demucs failed: {(proc.stderr or '')[-500:]}")
    return [out / "htdemucs" / p.stem for p in paths]


FPS = 100  # all stored frame-level arrays share allin1's frame rate


def _package(path: Path, res, stem_dir: Path) -> tuple[dict, dict]:
    meta = {
        "bpm": float(res.bpm) if res.bpm is not None else float("nan"),
        "beats": [round(float(b), 4) for b in res.beats],
        "downbeats": [round(float(b), 4) for b in res.downbeats],
        "beat_positions": [int(x) for x in res.beat_positions],
        "segments": [{"start": float(s.start), "end": float(s.end), "label": s.label} for s in res.segments],
        "duration": audio.duration(path),
        "model": "allin1/harmonix-all",
        "fps": FPS,
        "onset_rows": list(ONSET_ROWS),
        "features_version": FEATURES_VERSION,
    }
    act = res.activations
    T = act["beat"].shape[-1]
    arrays = {
        "act_beat": act["beat"].astype(np.float16),
        "act_downbeat": act["downbeat"].astype(np.float16),
        "act_segment": act["segment"].astype(np.float16),
        "act_label": act["label"].astype(np.float16),
    }
    arrays.update(_embeddings(res.embeddings))
    arrays.update(frame_features(stem_dir, T))
    return meta, arrays


def _embeddings(emb: np.ndarray) -> dict:
    """allin1 embeddings are (stems, frames, dim[, models]): keep a track-level vector + a 10 fps sequence."""
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 4:
        emb = emb.mean(axis=-1)  # average the ensemble members
    track = np.concatenate([emb.mean(axis=1), emb.std(axis=1)], axis=-1)  # (stems, 2*dim)
    T = emb.shape[1] // 10 * 10
    seq = emb[:, :T].reshape(emb.shape[0], T // 10, 10, -1).mean(axis=2)  # (stems, T/10, dim)
    return {"emb_track": track.astype(np.float32), "emb_seq": seq.astype(np.float16)}


def _to_fps(x: np.ndarray, src_fps: float, T: int) -> np.ndarray:
    """Resample the last axis of a frame-level array to FPS with T frames."""
    t_src = np.arange(x.shape[-1]) / src_fps
    t_dst = np.arange(T) / FPS
    flat = x.reshape(-1, x.shape[-1])
    out = np.stack([np.interp(t_dst, t_src, row) for row in flat])
    return out.reshape(x.shape[:-1] + (T,))


def _load_mono(path: Path, sr: int) -> np.ndarray:
    """Decode any audio file to mono float32 at `sr` with ffmpeg (same path for wav stems and cached Opus)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


# Constant-Q chroma ranges. Bass: E1 (41 Hz) to E5, 3 bins per semitone; at 41 Hz semitones are 2.4 Hz apart,
# which an STFT chroma can't resolve. "other" (piano montuno, horns, guitar): C2 (65 Hz) to C8.
CHROMA_CQT = {"bass": ("E1", 4), "other": ("C2", 6)}
CHROMA_HOP = 512


def frame_features(stem_dir: Path, T: int, ext: str = "wav") -> dict:
    """Frame-level (100 fps) features from the Demucs stems. Beat-synchronous versions are derived at
    runtime (see features.py), so beats can be re-tracked without re-running the GPU stage.

    fr_onsets:  (6 = ONSET_ROWS, T)  onset strength per stem; drums split into low/mid/high bands
    fr_chroma:  (2 [bass, other], 12, T)  constant-Q chroma, not normalised per frame: magnitude / the
                track's 99th percentile, so quiet frames stay quiet (FEATURES_VERSION 2)
    fr_rms:     (4 STEMS, T)
    """
    import librosa

    src_fps = FEAT_SR / FEAT_HOP
    onsets = np.zeros((len(ONSET_ROWS), T), dtype=np.float32)
    chroma = np.zeros((2, 12, T), dtype=np.float32)
    rms = np.zeros((len(STEMS), T), dtype=np.float32)
    for s, stem in enumerate(STEMS):
        y = _load_mono(stem_dir / f"{stem}.{ext}", FEAT_SR)
        if stem == "drums":
            S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=FEAT_SR, hop_length=FEAT_HOP, n_mels=96))
            envs = librosa.onset.onset_strength_multi(S=S, sr=FEAT_SR, hop_length=FEAT_HOP,
                                                      channels=[a for a, _ in DRUM_BANDS] + [DRUM_BANDS[-1][1]])
            for b, row in enumerate(("drums_low", "drums_mid", "drums_high")):
                onsets[ONSET_ROWS.index(row)] = _to_fps(envs[b], src_fps, T)
        else:
            env = librosa.onset.onset_strength(y=y, sr=FEAT_SR, hop_length=FEAT_HOP)
            onsets[ONSET_ROWS.index(stem)] = _to_fps(env, src_fps, T)
        rms[s] = _to_fps(librosa.feature.rms(y=y, hop_length=FEAT_HOP)[0], src_fps, T)
        if stem in CHROMA_CQT:
            note, octaves = CHROMA_CQT[stem]
            ch = librosa.feature.chroma_cqt(y=y, sr=FEAT_SR, hop_length=CHROMA_HOP, fmin=librosa.note_to_hz(note),
                                            n_octaves=octaves, bins_per_octave=36, norm=None)
            ch = ch / (np.percentile(ch.sum(0), 99) + 1e-9)
            chroma[0 if stem == "bass" else 1] = _to_fps(ch, FEAT_SR / CHROMA_HOP, T)
    for r in range(len(onsets)):
        onsets[r] /= np.percentile(onsets[r], 99) + 1e-6
    return {"fr_onsets": onsets.astype(np.float16), "fr_chroma": chroma.astype(np.float16),
            "fr_rms": rms.astype(np.float16)}


def find_audio(paths: Iterable[Path], recursive: bool = True) -> list[Path]:
    from . import AUDIO_EXTS
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            out += sorted(f for f in it if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        elif p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.append(p)
        elif not p.exists():
            print(f"warning: {p} does not exist", file=sys.stderr)
    return list(dict.fromkeys(out))
