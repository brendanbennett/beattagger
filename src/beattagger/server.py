"""The web app (`beattagger serve`, and `beattagger mark` on the host).

    /          Analyse: browse the library, queue analysis / features / training, watch jobs.
    /tag       Tag: check each file's BPM / genre tags against the estimate, and write BPM + comment keywords.
    /mark      Mark: hand-mark beats and 8-counts on an analysed track, with the Tag page's scores for the marks as
               they are (unsaved too: /api/preview), and writing the file's tags from there.

All GPU work goes through one job queue (jobs.py), so the GUI and the download watcher never use the GPU at the
same time. Analysis only works where the GPU stack is installed (the Docker image); elsewhere the page says so.
"""
from __future__ import annotations

import errno
import importlib.util
import json
import mimetypes
import os
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import AUDIO_EXTS, annotation, certainty, config
from .jobs import Job, JobQueue
from .store import Store, path_map

_lock = threading.Lock()


# ---------------------------------------------------------------------------------------------- mark page data
def _track_data(store: Store, key: str, params) -> dict:
    from .analysis import ONSET_ROWS
    from .phrasing import analyse_phrasing
    t = store.load_key(key)
    if t is None:
        raise KeyError(key)
    t.path = t.local_path()
    ph = analyse_phrasing(t, params)
    a = t.arrays
    on = a.get("fr_onsets")
    ab, ad = t.act("beat"), t.act("downbeat")
    act = {
        "fps": 100,
        "beat": np.round(np.asarray(ab, float), 3).tolist() if ab is not None else [],
        "downbeat": np.round(np.asarray(ad, float), 3).tolist() if ad is not None else [],
        "onset": (np.round(np.clip(np.asarray(on, float)[1:4].mean(0), 0, 2), 3).tolist() if on is not None else []),
    }
    # Per-layer onset strength from the Demucs stems (drums split into low/mid/high bands), for the layer lanes.
    layers = ({row: np.round(np.clip(np.asarray(on[r], float), 0, 1.5), 2).tolist() for r, row in enumerate(ONSET_ROWS)}
              if on is not None else {})
    lab = t.labels
    return {
        "key": key,
        "name": t.name,
        "has_audio": t.path is not None,
        "duration": t.duration,
        "bpm": ph.grid.bpm if ph.grid else t.bpm,
        "segments": t.segments,
        "model": {"beats": np.round(ph.bars.beat_times, 4).tolist(), "counts": ph.counts.tolist(),
                  "seed": annotation.from_model(ph.bars.beat_times, ph.counts)},
        "act": act,
        "layers": layers,
        "annotation": lab.get("annotation"),
    }


def _track_list(store: Store, cache: certainty.Cache | None = None) -> list[dict]:
    """`cache`: a certainty.Cache, to add each track's beat / 8-count certainty (None while computing)."""
    from .analysis import FEATURES_VERSION
    out = []
    for t in store.all_tracks():
        ann = store.get_labels(t.key).get("annotation") or {}
        until = float(ann.get("reviewed_until") or 0)
        extra = {}
        if cache is not None:
            c = cache.get(store, t.key)
            # every cached measure goes through, so a new one only needs a column on the page
            extra = ({"certainty_pending": True} if c is None else
                     {k: v for k, v in c.items() if k not in ("stamp", "error", "beat_weak_at", "count_weak_at")}
                     | ({"certainty_error": c["error"]} if "error" in c else {}))
        out.append({**extra, "key": t.key, "name": t.name, "reviewed": round(min(1.0, until / max(t.duration, 1)), 2),
                    "marked": bool(ann), "analysed_at": t.meta.get("analysed_at"),
                    "bpm": round(t.bpm, 1), "duration": round(t.duration or 0, 1), "has_audio": t.local_path() is not None,
                    "beatthis": "bt_beats" in t.meta,
                    "features_ok": t.meta.get("features_version", 1) >= FEATURES_VERSION})
    return sorted(out, key=lambda x: x["name"].lower())


# ---------------------------------------------------------------------------------------------- tag page data
_file_tags: dict[str, tuple[float, object]] = {}


def _read_tags(path: Path):
    """tags.read, cached on the file's mtime (reading ~900 files takes seconds)."""
    from . import tags
    mt = path.stat().st_mtime
    hit = _file_tags.get(str(path))
    if hit and hit[0] == mt:
        return hit[1]
    info = tags.read(path)
    _file_tags[str(path)] = (mt, info)
    return info


def _tag_row(store: Store, t, c: dict | None) -> dict:
    """One track for the Tag page: what its file says now, and what `tag --phrasing` would write.
    `c`: its certainty-cache entry (None while still being computed)."""
    from .learn import tag_bpm
    ann = store.get_labels(t.key).get("annotation") or {}
    row = {"key": t.key, "name": t.name, "marked": bool(ann),
           "reviewed": round(min(1.0, float(ann.get("reviewed_until") or 0) / max(t.duration, 1)), 2) if ann else 0,
           "analysed_bpm": round(t.bpm, 1)}
    if c is None:
        row["certainty_pending"] = True
    elif "error" in c:
        row["certainty_error"] = c["error"]
    else:
        row |= {k: c.get(k) for k in ("beat", "count", "tempo_change", "change_at", "weak_at", "shifts", "grid_bpm")}
        row["proposed"] = certainty.keywords(c)
    path = t.local_path()
    if path is None:
        row["missing"] = True
        return row
    ti = _read_tags(path)
    row |= {"path": str(path), "file": path.name, "title": ti.title, "artist": ti.artist, "genres": ti.genres,
            "tag_bpm": ti.bpm, "bpm_auto": ti.bpm_is_auto, "keywords": ti.keywords,
            "writable": os.access(path, os.W_OK)}
    grid = row.get("grid_bpm")
    if grid is not None:
        try:
            row["est_bpm"] = round(tag_bpm(t, store, config.BPM_MODE, ti.genres, grid=grid), 1)
        except Exception:
            pass
    return row


_model_memo: dict[str, tuple[list, dict, object]] = {}


def _preview(store: Store, app, key: str, body: dict) -> dict:
    """The Tag page's row for one track as it would be with the Mark page's unsaved marks (`body`: the same as
    /save's). The model part is memoised per track, so this costs a few ms once the track is warm."""
    t = store.load_key(key)
    if t is None:
        raise KeyError(key)
    labels = t.labels
    # everything model_scores depends on: the cache stamp minus the labels file, plus the labels it reads
    st = certainty.stamp(store, key, app.params, labels=False) + [labels.get("downbeat_offset"), labels.get("bpm")]
    hit = _model_memo.get(key)
    if hit is None or hit[0] != st:
        scores, ph = certainty.model_scores(t, app.params)
        hit = _model_memo[key] = (st, scores, ph)
        while len(_model_memo) > 8:
            _model_memo.pop(next(iter(_model_memo)))
    ann = {"beats": body.get("beats") or [], "reviewed_until": float(body.get("reviewed_until") or 0),
           "unmetered": body.get("unmetered") or []}
    c = certainty.finish(hit[1], hit[2], labels | {"annotation": ann})
    row = _tag_row(store, t, c)
    until = ann["reviewed_until"]
    row |= {"marked": bool(ann["beats"]) and until > 0, "reviewed": round(min(1.0, until / max(t.duration, 1)), 2),
            "checked": bool(c.get("checked")), "beat_weak_at": c.get("beat_weak_at"),
            "count_weak_at": c.get("count_weak_at")}
    return row


def _tag_list(store: Store, cache: certainty.Cache) -> list[dict]:
    return sorted((_tag_row(store, t, cache.get(store, t.key)) for t in store.all_tracks()),
                  key=lambda r: r["name"].lower())


def _write_tags(store: Store, app, body: dict) -> dict:
    """Write one file's BPM (a chosen value, so without the bpm-auto marker) and/or comment keywords."""
    from . import tags
    t = store.load_key(body["key"])
    if t is None:
        raise KeyError(body["key"])
    path = t.local_path()
    if path is None:
        raise ValueError("the audio file isn't on this machine")
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{path} is read-only here")
    bpm = body.get("bpm")
    bpm = float(bpm) if bpm is not None else None
    if bpm is not None and not 20 <= bpm <= 400:
        raise ValueError(f"BPM {bpm} is out of range")
    kw = None
    c = app.certainty.get(store, t.key)
    if body.get("keywords"):
        c = c or certainty.compute(t, app.params)  # e.g. just after the Mark page saved new marks
        if "error" in c:
            raise ValueError(f"no certainty for this track: {c['error']}")
        kw = certainty.keywords(c)
    if bpm is None and kw is None:
        raise ValueError("nothing to write")
    with _lock:
        tags.write(path, bpm=bpm, keywords=kw, auto=False)
        store.remember_path(t, path)
    return _tag_row(store, t, c)


# ---------------------------------------------------------------------------------------------- library
def default_roots() -> list[Path]:
    """Folders the Analyse page may browse: $BEATTAGGER_LIBRARY (colon-separated), else /music and the
    watcher's output dir (in Docker) plus the host side of path_map.json."""
    env = os.environ.get("BEATTAGGER_LIBRARY")
    cands = ([Path(p) for p in env.split(os.pathsep) if p] if env else
             [Path("/music"), Path(os.environ.get("OUTPUT_DIR", "/data/tagged"))] + [Path(b) for _, b in path_map()])
    out: list[Path] = []
    for c in cands:
        try:
            r = c.expanduser().resolve()
        except OSError:
            continue
        if r.is_dir() and r not in out:
            out.append(r)
    return out


class Library:
    """Directory listings with each audio file's analysis status, without hashing anything.

    A file counts as analysed when the store's path index or an analysis's list of paths knows it."""

    def __init__(self, roots: list[Path], home: Path):
        self.roots, self.home = roots, home
        self._paths: dict[str, str] = {}
        self._stamp = None

    def _within(self, p: Path) -> Path | None:
        try:
            p = p.resolve()
        except OSError:
            return None
        return next((r for r in self.roots if p == r or r in p.parents), None)

    def _known(self, store: Store) -> dict[str, str]:
        """path -> key of every analysed file (both the container and host spelling of each path)."""
        tracks = self.home / "tracks"
        stamp = (tracks.stat().st_mtime, (self.home / "index.sqlite").stat().st_mtime)
        if stamp != self._stamp:
            known: dict[str, str] = {}
            for path, key in store._db.execute("SELECT path, key FROM files"):
                known[path] = key
            for t in store.all_tracks():
                for raw in t.meta.get("paths", []):
                    for c in map_all(raw):
                        known[c] = t.key
            analysed = {d.name for d in tracks.iterdir() if (d / "analysis.json").exists()}
            self._paths = {p: k for p, k in known.items() if k in analysed}
            self._stamp = stamp
        return self._paths

    def _status(self, store: Store, files: list[Path]) -> list[dict]:
        known = self._known(store)
        out = []
        for f in files:
            key = known.get(str(f))
            item = {"name": f.name, "path": str(f), "key": key, "dir": str(f.parent)}
            if key:
                ann = store.get_labels(key).get("annotation") or {}
                item["marked"] = bool(ann)
                if ann:
                    t = store.load_key(key)
                    dur = t.duration if t else 0
                    item["reviewed"] = round(min(1.0, float(ann.get("reviewed_until") or 0) / max(dur, 1)), 2)
            out.append(item)
        return out

    def browse(self, store: Store, path: str | None) -> dict:
        if not path:
            return {"path": None, "parent": None, "roots": [str(r) for r in self.roots],
                    "dirs": [{"name": str(r), "path": str(r)} for r in self.roots], "files": []}
        p = Path(path)
        root = self._within(p)
        if root is None or not p.is_dir():
            raise PermissionError(f"{path} is not inside the library")
        p = p.resolve()
        dirs, files = [], []
        for e in sorted(p.iterdir(), key=lambda e: e.name.lower()):
            if e.name.startswith("."):
                continue
            if e.is_dir():
                dirs.append({"name": e.name, "path": str(e)})
            elif e.suffix.lower() in AUDIO_EXTS:
                files.append(e)
        return {"path": str(p), "parent": None if p == root else str(p.parent), "root": str(root),
                "dirs": dirs, "files": self._status(store, files)}

    def search(self, store: Store, q: str, limit: int = 300) -> dict:
        words = q.lower().split()
        hits: list[Path] = []
        t0 = time.time()
        for root in self.roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                for fn in sorted(filenames):
                    if Path(fn).suffix.lower() not in AUDIO_EXTS:
                        continue
                    hay = (dirpath + "/" + fn).lower()
                    if all(w in hay for w in words):
                        hits.append(Path(dirpath) / fn)
                if len(hits) >= limit or time.time() - t0 > 20:
                    return {"files": self._status(store, hits[:limit]), "truncated": True}
        return {"files": self._status(store, hits), "truncated": False}

    def check(self, paths: list[str]) -> list[Path]:
        out = []
        for raw in paths:
            p = Path(raw)
            if self._within(p) is None or not p.exists():
                raise PermissionError(f"{raw} is not inside the library")
            out.append(p)
        return out


def map_all(raw: str) -> list[str]:
    from .store import map_path
    return [str(p) for p in map_path(raw)]


def analysis_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "allin1", "beat_this", "librosa"))


# ---------------------------------------------------------------------------------------------- jobs from the page
def _count_audio(paths: list[Path]) -> int | None:
    from .analysis import find_audio
    try:
        return len(find_audio(paths))
    except Exception:
        return None


def make_job(jobs: JobQueue, lib: Library, body: dict) -> Job:
    kind = body.get("kind")
    if kind == "analyze":
        paths = lib.check(body.get("paths") or [])
        if not paths:
            raise ValueError("no paths given")
        args = ["analyze", *map(str, paths)]
        if body.get("force"):
            args.append("--force")
        if body.get("keep_stems", True):
            args.append("--keep-stems")
        title = paths[0].name if len(paths) == 1 else f"{len(paths)} items"
        return jobs.command("analyze", ("Re-analyse " if body.get("force") else "Analyse ") + title, args,
                            total=_count_audio(paths))
    if kind == "features":
        which = body.get("which", "labelled")
        if which not in ("labelled", "stale"):
            raise ValueError("which must be labelled or stale")
        return jobs.command("features", f"Recompute features ({'marked' if which == 'labelled' else 'stale'} tracks)",
                            ["features", f"--{which}"])
    if kind == "train-phrase":
        args = ["train-phrase"] + ([] if body.get("cv", True) else ["--no-cv"])
        return jobs.command("train-phrase", "Train the 8-count model" + ("" if body.get("cv", True) else " (no CV)"),
                            args)
    if kind == "beatthis":
        return jobs.command("beatthis", "Add Beat This! to cached tracks", ["analyze", "--cached"])
    if kind == "eval":
        return jobs.command("eval", "Evaluate on your marks", ["eval"])
    raise ValueError(f"unknown job kind {kind!r}")


# ---------------------------------------------------------------------------------------------- http
class App:
    def __init__(self, home: Path, params, roots: list[Path], watching: bool = False):
        self.home, self.params = home, params
        self.jobs = JobQueue()
        self.lib = Library(roots, home)
        self.watching = watching
        self.can_analyse = analysis_available()
        self.certainty = certainty.Cache(home, params)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def _page(self, name: str):
            html = resources.files("beattagger").joinpath(f"web/{name}").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")

        def _body(self) -> dict:
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            store = Store(app.home)
            try:
                if u.path == "/":
                    if "key" in q:  # old `mark` links
                        return self._send(302, b"", "text/plain", {"Location": f"/mark?key={q['key']}"})
                    self._page("analyse.html")
                elif u.path == "/mark":
                    self._page("mark.html")
                elif u.path == "/tag":
                    self._page("tag.html")
                elif u.path == "/api/tags":
                    self._json(_tag_list(store, app.certainty))
                elif u.path == "/tracks":
                    self._json(_track_list(store, app.certainty if "certainty" in q else None))
                elif u.path == "/data":
                    self._json(_track_data(store, q["key"], app.params))
                elif u.path == "/audio":
                    self._audio(store, q)
                elif u.path == "/api/status":
                    self._json({"can_analyse": app.can_analyse, "watching": app.watching,
                                "roots": [str(r) for r in app.lib.roots], "beat_model": config.BEAT_MODEL,
                                "bpm_mode": config.BPM_MODE,
                                "tempo_model": (store.models_dir / "tempo.json").exists(),
                                "phrase_net": (store.models_dir / "phrase_net.npz").exists(),
                                "home": str(app.home)})
                elif u.path == "/api/browse":
                    self._json(app.lib.browse(store, q.get("path")))
                elif u.path == "/api/search":
                    if len(q.get("q", "").strip()) < 3:
                        return self._json({"error": "type at least 3 characters"}, 400)
                    self._json(app.lib.search(store, q["q"]))
                elif u.path == "/api/jobs":
                    self._json([j.summary() for j in reversed(app.jobs.list())])
                elif u.path.startswith("/api/jobs/"):
                    job = app.jobs.get(int(u.path.rsplit("/", 1)[1]))
                    if job is None:
                        return self._json({"error": "no such job"}, 404)
                    self._json(job.summary(with_log=True))
                else:
                    self._json({"error": "not found"}, 404)
            except KeyError as e:
                self._json({"error": f"unknown track {e}"}, 404)
            except PermissionError as e:
                self._json({"error": str(e)}, 403)
            except Exception as e:  # surface errors in the page
                self._json({"error": repr(e)}, 500)

        def _audio(self, store: Store, q: dict):
            t = store.load_key(q["key"])
            path = t.local_path() if t else None
            if path is None:
                return self._json({"error": "audio file not found on this machine"}, 404)
            if q.get("wav"):
                wav = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2",
                                      "-ar", "44100", "-f", "wav", "-"], capture_output=True, check=True).stdout
                return self._send(200, wav, "audio/wav")
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix.lower() == ".opus":
                ctype = "audio/ogg"
            self._send(200, path.read_bytes(), ctype)

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/save":
                    return self._save(q)
                if u.path == "/api/tag":
                    return self._json(_write_tags(Store(app.home), app, self._body()))
                if u.path == "/api/preview":
                    return self._json(_preview(Store(app.home), app, q["key"], self._body()))
                if u.path == "/api/jobs":
                    if not app.can_analyse:
                        return self._json({"error": "analysis needs the GPU stack: use the Docker service"}, 400)
                    job = make_job(app.jobs, app.lib, self._body())
                    return self._json(job.summary())
                if u.path == "/api/jobs/clear":
                    app.jobs.clear_finished()
                    return self._json({"ok": True})
                if u.path.startswith("/api/jobs/") and u.path.endswith("/cancel"):
                    ok = app.jobs.cancel(int(u.path.split("/")[3]))
                    return self._json({"ok": ok})
                self._json({"error": "not found"}, 404)
            except KeyError as e:
                self._json({"error": f"unknown track {e}"}, 404)
            except (ValueError, PermissionError) as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:
                self._json({"error": repr(e)}, 500)

        def _save(self, q: dict):
            body = self._body()
            store = Store(app.home)
            t = store.load_key(q["key"])
            if t is None:
                return self._json({"error": "unknown track"}, 404)
            ann = {"beats": body["beats"], "reviewed_until": float(body.get("reviewed_until") or 0),
                   "unmetered": [[float(a), float(b)] for a, b in body.get("unmetered") or []],
                   "notes": body.get("notes", ""), "version": 1}
            with _lock:
                lab = annotation.save(store, t.key, t.name, ann)
            self._json({"ok": True, "updated": lab["annotation"]["updated"],
                        "shifts": lab.get("shifts", []), "ones": len(lab.get("ones", []))})

    return Handler


def _open_browser(url: str) -> None:
    """Open the page without letting the browser's own log noise into our terminal."""
    import shutil
    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env=os.environ.copy())
    else:
        webbrowser.open(url)


def serve(params, *, host: str = "127.0.0.1", port: int = 8765, open_path: str | None = None,
          roots: list[Path] | None = None, watch: dict | None = None) -> None:
    """Run the web app until Ctrl+C. `watch`: keyword arguments for watch.start, to run the download watcher
    with its batches going through the job queue. `open_path`: open this page in a browser."""
    store = Store()
    app = App(store.home, params, roots if roots is not None else default_roots(), watching=watch is not None)
    try:
        server = ThreadingHTTPServer((host, port), make_handler(app))
    except OSError as e:
        if e.errno != errno.EADDRINUSE or port == 0:
            raise
        print(f"Port {port} is in use (is the Docker service running? It serves this too). Using a free port.")
        server = ThreadingHTTPServer((host, 0), make_handler(app))
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    base = f"http://{shown}:{server.server_address[1]}"
    print(f"beattagger at {base}/  (Ctrl+C to stop)", flush=True)
    print(f"  library: {', '.join(map(str, app.lib.roots)) or 'none (set BEATTAGGER_LIBRARY)'}", flush=True)
    if not app.can_analyse:
        print("  analysis unavailable here (no GPU stack): marking only", flush=True)
    observer = None
    if watch is not None:
        from .watch import start
        observer = start(**watch, submit=lambda title, fn, n: app.jobs.function("watch", title, fn, total=n))
    if open_path is not None:
        threading.Timer(0.5, lambda: _open_browser(base + open_path)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if observer is not None:
            observer.stop()
