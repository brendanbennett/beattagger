"""On-disk store of analyses and labels, keyed by a tag-independent audio hash.

Layout under BEATTAGGER_HOME:
    index.sqlite            path -> (size, mtime, key) memo so we don't rehash unchanged files
    tracks/<key>/analysis.json   scalar results (bpm, beats, downbeats, segments, paths seen, ...)
    tracks/<key>/arrays.npz      activations, embeddings, beat-synchronous features
    labels/<key>.json       your annotations (phrasing, downbeat offset) - keep these!
    models/                 trained models (genre, tempo convention)
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import config
from .audio import audio_hash

SCHEMA_VERSION = 1


class MissingAnalysis(RuntimeError):
    """The cached analysis lacks something the current settings need (e.g. Beat This! results)."""


@dataclass
class Track:
    key: str
    dir: Path
    meta: dict
    path: Path | None = None  # the path it was looked up by (may differ between host and container)

    @property
    def bpm(self) -> float:
        return float(self.meta["bpm"])

    @property
    def beats(self) -> np.ndarray:
        return np.asarray(self.meta["beats"], dtype=float)

    @property
    def downbeats(self) -> np.ndarray:
        return np.asarray(self.meta["downbeats"], dtype=float)

    # ---- the selected beat model (config.BEAT_MODEL) ----------------------------------------------
    def has_model(self, model: str) -> bool:
        p = config.MODEL_PREFIX.get(model)
        return p is None or f"{p}beats" in self.meta

    def _prefix(self) -> str | None:
        """Stored-result prefix of the selected beat model, or None for allin1."""
        model = config.BEAT_MODEL
        p = config.MODEL_PREFIX.get(model)
        if p is None:
            return None
        if f"{p}beats" not in self.meta:
            if model == "salsa":
                raise MissingAnalysis(f"{self.name} has no fine-tuned (salsa) beats yet. Run `beattagger "
                                      "finetune-beats --apply-only` (GPU) to add them to cached tracks.")
            raise MissingAnalysis(f"{self.name} has no Beat This! analysis yet. Run `beattagger analyze` on it "
                                  "(or `beattagger analyze --cached`): only the Beat This! pass runs.")
        return p

    @property
    def model_beats(self) -> np.ndarray:
        p = self._prefix()
        return np.asarray(self.meta[f"{p}beats"], dtype=float) if p else self.beats

    @property
    def model_downbeats(self) -> np.ndarray:
        p = self._prefix()
        return np.asarray(self.meta[f"{p}downbeats"], dtype=float) if p else self.downbeats

    def act(self, kind: str) -> np.ndarray | None:
        """Frame-level (100 fps) "beat" or "downbeat" activation of the selected beat model."""
        return self.arrays.get((self._prefix() or "act_") + kind)

    @property
    def segments(self) -> list[dict]:
        return self.meta["segments"]

    @property
    def duration(self) -> float:
        return float(self.meta.get("duration") or (self.beats[-1] if len(self.beats) else 0))

    @property
    def name(self) -> str:
        if self.path is not None:
            return self.path.name
        paths = self.meta.get("paths") or ["?"]
        return Path(paths[-1]).name

    @cached_property
    def arrays(self) -> dict[str, np.ndarray]:
        f = self.dir / "arrays.npz"
        if not f.exists():
            return {}
        with np.load(f) as z:
            return {k: z[k] for k in z.files}

    @property
    def labels(self) -> dict:
        return Store().get_labels(self.key)

    def local_path(self) -> Path | None:
        """A path to this track's audio that exists on this machine (container and host paths differ)."""
        if self.path is not None and self.path.exists():
            return self.path
        for raw in reversed(self.meta.get("paths", [])):
            for cand in map_path(raw):
                if cand.is_file():
                    return cand
        return None


def _json_default(o):
    """numpy scalars/arrays -> plain Python for json."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def path_map() -> list[tuple[str, str]]:
    """Prefix rewrites between machines, from BEATTAGGER_HOME/path_map.json: {"/music": "/mnt/music/navidrome"}"""
    f = config.HOME / "path_map.json"
    pairs = list(json.loads(f.read_text()).items()) if f.exists() else []
    return pairs + [(b, a) for a, b in pairs]


def map_path(raw: str) -> list[Path]:
    out = [Path(raw)]
    for a, b in path_map():
        if raw.startswith(a.rstrip("/") + "/"):
            out.append(Path(b.rstrip("/") + raw[len(a.rstrip("/")):]))
    return out


class Store:
    def __init__(self, home: Path | None = None):
        self.home = home or config.home()
        (self.home / "tracks").mkdir(parents=True, exist_ok=True)
        (self.home / "labels").mkdir(parents=True, exist_ok=True)
        (self.home / "models").mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.home / "index.sqlite", timeout=30)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INT, mtime REAL, key TEXT)"
        )

    # ---- keys -----------------------------------------------------------------------------------
    def key_for(self, path: Path) -> str:
        path = path.resolve()
        st = path.stat()
        row = self._db.execute("SELECT size, mtime, key FROM files WHERE path=?", (str(path),)).fetchone()
        if row and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-3:
            return row[2]
        key = audio_hash(path)
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO files VALUES (?,?,?,?)", (str(path), st.st_size, st.st_mtime, key)
            )
        return key

    def track_dir(self, key: str) -> Path:
        return self.home / "tracks" / key

    # ---- analyses -------------------------------------------------------------------------------
    def has(self, path: Path) -> bool:
        return (self.track_dir(self.key_for(path)) / "analysis.json").exists()

    def load(self, path: Path) -> Track | None:
        key = self.key_for(path)
        t = self.load_key(key)
        if t is not None:
            t.path = path
        return t

    def load_key(self, key: str) -> Track | None:
        f = self.track_dir(key) / "analysis.json"
        if not f.exists():
            return None
        return Track(key=key, dir=f.parent, meta=json.loads(f.read_text()))

    def save(self, path: Path, meta: dict, arrays: dict[str, np.ndarray]) -> Track:
        key = self.key_for(path)
        d = self.track_dir(key)
        d.mkdir(parents=True, exist_ok=True)
        old = self.load_key(key)
        paths = list(dict.fromkeys(((old.meta.get("paths") if old else None) or []) + [str(path.resolve())]))
        meta = {**meta, "paths": paths, "schema": SCHEMA_VERSION, "analysed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        np.savez_compressed(d / "arrays.tmp.npz", **arrays)
        (d / "arrays.tmp.npz").replace(d / "arrays.npz")
        (d / "analysis.json.tmp").write_text(json.dumps(meta, indent=1))
        (d / "analysis.json.tmp").replace(d / "analysis.json")
        return Track(key=key, dir=d, meta=meta, path=path)

    def update(self, track: Track, meta: dict, arrays: dict[str, np.ndarray]) -> Track:
        """Add results to an existing analysis (e.g. a later Beat This! pass) without redoing the rest."""
        d = track.dir
        merged = {**track.arrays, **arrays}
        np.savez_compressed(d / "arrays.tmp.npz", **merged)
        (d / "arrays.tmp.npz").replace(d / "arrays.npz")
        new_meta = {**track.meta, **meta}
        (d / "analysis.json.tmp").write_text(json.dumps(new_meta, indent=1))
        (d / "analysis.json.tmp").replace(d / "analysis.json")
        return Track(key=track.key, dir=d, meta=new_meta, path=track.path)

    def remember_path(self, track: Track, path: Path) -> None:
        """Record another path (e.g. after the watcher moves a file) on an existing analysis."""
        p = str(path.resolve())
        if p not in track.meta.get("paths", []):
            track.meta.setdefault("paths", []).append(p)
            (track.dir / "analysis.json").write_text(json.dumps(track.meta, indent=1))

    def all_tracks(self):
        for d in sorted((self.home / "tracks").iterdir()):
            t = self.load_key(d.name)
            if t is not None:
                yield t

    # ---- labels ---------------------------------------------------------------------------------
    def get_labels(self, key: str) -> dict:
        f = self.home / "labels" / f"{key}.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def set_labels(self, key: str, labels: dict) -> None:
        f = self.home / "labels" / f"{key}.json"
        text = json.dumps(labels, indent=1, ensure_ascii=False, default=_json_default)  # fails before touching the file
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(text)
        tmp.replace(f)

    @property
    def models_dir(self) -> Path:
        return self.home / "models"
