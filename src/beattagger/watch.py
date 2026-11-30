"""Service mode: watch a download dir, transcode FLAC -> Opus, analyse, tag, move to the output dir."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEventHandler
from watchdog.observers.polling import PollingObserver

from . import AUDIO_EXTS
from .store import Store

OPUS_BITRATE = os.environ.get("OPUS_BITRATE", "192")
STABLE_SECS = int(os.environ.get("STABLE_SECS", "5"))
COMPANION_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp",  # cover art
    ".m3u", ".m3u8", ".pls", ".xspf",                  # playlists
    ".nfo", ".txt",                                     # metadata
}


def log(msg: str) -> None:
    print(msg, flush=True)


class Mover:
    def __init__(self, input_dir: Path, output_dir: Path, uncompressed_dir: Path):
        self.input_dir, self.output_dir, self.uncompressed_dir = input_dir, output_dir, uncompressed_dir
        self.log: Callable[[str], None] = log

    def move(self, file: Path, out_root: Path | None = None) -> Path:
        out_root = out_root or self.output_dir
        dest = out_root / file.relative_to(self.input_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(file), str(dest))
        self.log(f"  Moved -> {out_root.name}/{dest.relative_to(out_root)}")
        parent = file.parent
        while parent != self.input_dir:
            try:
                parent.rmdir()
                parent = parent.parent
            except OSError:
                break
        return dest

    def transcode_flac(self, file: Path) -> Path:
        """Encode to Opus directly in the output dir (so the watcher never sees it)."""
        dest = (self.output_dir / file.relative_to(self.input_dir)).with_suffix(".opus")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            subprocess.run(["opusenc", "--quiet", "--bitrate", OPUS_BITRATE, "--vbr", str(file), str(part)],
                           check=True)
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        self.log(f"  Transcoded -> {self.output_dir.name}/{dest.relative_to(self.output_dir)}")
        return dest


def process_batch(files: list[Path], mover: Mover, store: Store, *, genre: bool, phrasing: bool,
                  log: Callable[[str], None] = log) -> None:
    from .analysis import analyse
    from .cli import tag_files

    mover.log = log
    for f in files:
        log(f"[process] {f.relative_to(mover.input_dir)}")
    to_tag: dict[Path, Path] = {}
    for f in files:
        if f.suffix.lower() == ".flac":
            try:
                to_tag[f] = mover.transcode_flac(f)
            except Exception as e:
                log(f"  Transcode error for {f.name}: {e} (left in place)")
        else:
            to_tag[f] = f

    targets = list(to_tag.values())
    try:
        analyse(targets, store, on_done=lambda p, t, e: log(
            f"  x {p.name}: {e}" if e else f"  ok {p.name}  {t.bpm:.1f} bpm"))
        tag_files(store, targets, bpm=True, force_bpm=True, genre=genre, phrasing=phrasing,
                  log=lambda m: log(m.replace("[green]", "").replace("[/]", "").replace("[dim]", "")
                                     .replace("[yellow]", "")))
    except Exception as e:
        log(f"  Analysis/tagging error: {e}")

    moved_companions: set[Path] = set()
    for f in to_tag:
        parent = f.parent
        try:
            if f.suffix.lower() == ".flac":
                mover.move(f, mover.uncompressed_dir)  # original archived; Opus already in output
            else:
                dest = mover.move(f)
                t = store.load(dest)
                if t is not None:
                    store.remember_path(t, dest)
        except Exception as e:
            log(f"  Error moving {f.name}: {e}")
        if not parent.exists():
            continue
        for comp in sorted(parent.iterdir()):
            if comp in moved_companions or not comp.is_file() or comp.suffix.lower() not in COMPANION_EXTS:
                continue
            moved_companions.add(comp)
            log(f"[companion] {comp.relative_to(mover.input_dir)}")
            try:
                mover.move(comp)
            except Exception as e:
                log(f"  Error moving companion {comp.name}: {e}")


class StabilityTracker:
    """Queues audio files and emits them once their size has been stable for STABLE_SECS."""

    def __init__(self, callback, root: Path):
        self.callback, self.root = callback, root
        self._pending: dict[Path, tuple[int, float]] = {}
        self._enqueued: set[Path] = set()
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def touch(self, path: Path) -> None:
        if not path.exists():
            return
        with self._lock:
            if path in self._enqueued:
                return
            size = path.stat().st_size
            existing = self._pending.get(path)
            if existing is not None and existing[0] == size:
                return
            self._pending[path] = (size, time.monotonic())
        if existing is None:
            log(f"[detect] {path.relative_to(self.root)}")

    def _run(self) -> None:
        while True:
            time.sleep(1)
            now = time.monotonic()
            ready = []
            with self._lock:
                for path, (size, last) in list(self._pending.items()):
                    if not path.exists():
                        del self._pending[path]
                        continue
                    cur = path.stat().st_size
                    if cur != size:
                        self._pending[path] = (cur, now)
                    elif now - last >= STABLE_SECS:
                        ready.append(path)
                        del self._pending[path]
                        self._enqueued.add(path)
            for path in ready:
                self.callback(path)


WATCH_EXTS = AUDIO_EXTS


class AudioHandler(FileSystemEventHandler):
    def __init__(self, tracker: StabilityTracker):
        self.tracker = tracker

    def _maybe(self, path: str) -> None:
        p = Path(path)
        if p.suffix.lower() in WATCH_EXTS:
            self.tracker.touch(p)

    def _scan(self, path: str) -> None:
        for p in Path(path).rglob("*"):
            if p.is_file():
                self._maybe(str(p))

    def on_created(self, event):
        self._scan(event.src_path) if event.is_directory else self._maybe(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._maybe(event.src_path)

    def on_moved(self, event):
        self._scan(event.dest_path) if event.is_directory else self._maybe(event.dest_path)


def start(input_dir: Path, output_dir: Path, uncompressed_dir: Path, *, genre: bool, phrasing: bool,
          submit: Callable[[str, Callable[[Callable[[str], None]], None], int], None] | None = None) -> PollingObserver:
    """Start watching in the background and return the observer.

    Batches go to `submit(title, fn, n_files)` when given (the web app's job queue, so they never run at the same
    time as other GPU work); otherwise a worker thread here processes them.
    """
    for d in (input_dir, output_dir, uncompressed_dir):
        d.mkdir(parents=True, exist_ok=True)
    mover = Mover(input_dir, output_dir, uncompressed_dir)
    queue: list[Path] = []
    qlock = threading.Lock()
    qevent = threading.Event()

    def enqueue(path: Path) -> None:
        with qlock:
            if path not in queue:
                queue.append(path)
        qevent.set()

    def worker() -> None:
        store = Store()  # sqlite connection owned by this thread
        while True:
            qevent.wait()
            qevent.clear()
            with qlock:
                batch = list(queue)
                queue.clear()
            if not batch:
                continue
            if submit is None:
                process_batch(batch, mover, store, genre=genre, phrasing=phrasing)
            else:
                title = batch[0].name if len(batch) == 1 else f"{len(batch)} new downloads"

                def fn(say, batch=batch):
                    process_batch(batch, mover, Store(), genre=genre, phrasing=phrasing, log=say)
                submit(f"Watcher: {title}", fn, len(batch))

    threading.Thread(target=worker, daemon=True, name="watch").start()
    tracker = StabilityTracker(enqueue, input_dir)
    observer = PollingObserver()
    observer.schedule(AudioHandler(tracker), str(input_dir), recursive=True)
    observer.start()
    log(f"Watching {input_dir} -> {output_dir} (genre={genre}, phrasing={phrasing})")
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in WATCH_EXTS:
            log(f"[found]  {p.relative_to(input_dir)}")
            tracker.touch(p)
    return observer


def run(input_dir: Path, output_dir: Path, uncompressed_dir: Path, *, genre: bool, phrasing: bool) -> None:
    observer = start(input_dir, output_dir, uncompressed_dir, genre=genre, phrasing=phrasing)
    try:
        while observer.is_alive():
            observer.join(timeout=1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
