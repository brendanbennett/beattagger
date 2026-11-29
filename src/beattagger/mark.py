"""`beattagger mark`: a local web page for hand-marking beats and 8-counts."""
from __future__ import annotations

import json
import mimetypes
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import annotation
from .analysis import ONSET_ROWS
from .phrasing import analyse_phrasing
from .store import Store

_lock = threading.Lock()


def _track_data(store: Store, key: str, params) -> dict:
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


def _track_list(store: Store) -> list[dict]:
    out = []
    for t in store.all_tracks():
        ann = store.get_labels(t.key).get("annotation") or {}
        until = float(ann.get("reviewed_until") or 0)
        out.append({"key": t.key, "name": t.name, "reviewed": round(min(1.0, until / max(t.duration, 1)), 2),
                    "marked": bool(ann)})
    return sorted(out, key=lambda x: x["name"].lower())


def make_handler(store_home: Path, params):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            store = Store(store_home)
            try:
                if u.path == "/":
                    html = resources.files("beattagger").joinpath("web/mark.html").read_bytes()
                    self._send(200, html, "text/html; charset=utf-8")
                elif u.path == "/tracks":
                    self._json(_track_list(store))
                elif u.path == "/data":
                    self._json(_track_data(store, q["key"], params))
                elif u.path == "/audio":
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
                else:
                    self._json({"error": "not found"}, 404)
            except KeyError as e:
                self._json({"error": f"unknown track {e}"}, 404)
            except Exception as e:  # surface errors in the page
                self._json({"error": repr(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path != "/save":
                return self._json({"error": "not found"}, 404)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            store = Store(store_home)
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
    import os
    import shutil
    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env=os.environ.copy())
    else:
        webbrowser.open(url)


def serve(key: str | None, port: int, open_browser: bool, params) -> None:
    store = Store()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store.home, params))
    url = f"http://127.0.0.1:{server.server_address[1]}/" + (f"?key={key}" if key else "")
    print(f"Marking UI at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: _open_browser(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
