import os
import time
import shutil
import threading
from pathlib import Path

from watchdog.observers.polling import PollingObserver
from watchdog.events import FileSystemEventHandler

from allinone import AUDIO_FORMATS, tag_files_batch

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/data/download"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/data/tagged"))

COMPANION_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp",  # cover art
    ".m3u", ".m3u8", ".pls", ".xspf",                  # playlists
    ".nfo", ".txt",                                     # metadata
}
STABLE_SECS = int(os.environ.get("STABLE_SECS", "5"))


def _move_file(file: Path):
    dest = OUTPUT_DIR / file.relative_to(INPUT_DIR)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(file), str(dest))
    print(f"  Moved -> {dest.relative_to(OUTPUT_DIR)}", flush=True)
    parent = file.parent
    while parent != INPUT_DIR:
        try:
            parent.rmdir()
            parent = parent.parent
        except OSError:
            break


def process_batch(files: list[Path]):
    for file in files:
        print(f"[process] {file.relative_to(INPUT_DIR)}", flush=True)
    try:
        bpm_map = tag_files_batch(files, analyze_all=True)
    except Exception as e:
        print(f"  Analysis error: {e}", flush=True)
        bpm_map = {}

    moved_companions: set[Path] = set()
    for file in files:
        bpm = bpm_map.get(file)
        if bpm is not None:
            print(f"  BPM: {round(bpm)} ({file.name})", flush=True)
        parent = file.parent
        try:
            _move_file(file)
        except Exception as e:
            print(f"  Error moving {file.name}: {e}", flush=True)

        if not parent.exists():
            continue
        for companion in sorted(parent.iterdir()):
            if companion in moved_companions or not companion.is_file():
                continue
            if companion.suffix.lower() in COMPANION_EXTS:
                moved_companions.add(companion)
                print(f"[companion] {companion.relative_to(INPUT_DIR)}", flush=True)
                try:
                    _move_file(companion)
                except Exception as e:
                    print(f"  Error moving companion {companion.name}: {e}", flush=True)


class StabilityTracker:
    """Queues audio files and emits them for processing once their size is stable."""

    def __init__(self, callback):
        self.callback = callback
        self._pending: dict[Path, tuple[int, float]] = {}
        self._enqueued: set[Path] = set()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def touch(self, path: Path):
        if not path.exists():
            return
        with self._lock:
            if path in self._enqueued:
                return
            size = path.stat().st_size
            existing = self._pending.get(path)
            if existing is not None and existing[0] == size:
                return
            first_time = existing is None
            self._pending[path] = (size, time.monotonic())
        if first_time:
            print(f"[detect] {path.relative_to(INPUT_DIR)}", flush=True)

    def _run(self):
        while True:
            time.sleep(1)
            now = time.monotonic()
            ready = []
            with self._lock:
                for path, (size, last_changed) in list(self._pending.items()):
                    if not path.exists():
                        del self._pending[path]
                        continue
                    current_size = path.stat().st_size
                    if current_size != size:
                        self._pending[path] = (current_size, now)
                    elif now - last_changed >= STABLE_SECS:
                        ready.append(path)
                        del self._pending[path]
                        self._enqueued.add(path)
            for path in ready:
                self.callback(path)


class AudioHandler(FileSystemEventHandler):
    def __init__(self, tracker: StabilityTracker):
        self.tracker = tracker

    def _maybe_track(self, path: str):
        p = Path(path)
        if p.suffix.lower() in AUDIO_FORMATS:
            self.tracker.touch(p)

    def _scan_dir(self, path: str):
        for p in Path(path).rglob("*"):
            if p.is_file():
                self._maybe_track(str(p))

    def on_created(self, event):
        if event.is_directory:
            self._scan_dir(event.src_path)
        else:
            self._maybe_track(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._maybe_track(event.src_path)

    def on_moved(self, event):
        if event.is_directory:
            self._scan_dir(event.dest_path)
        else:
            self._maybe_track(event.dest_path)


def scan_existing(tracker: StabilityTracker):
    for path in INPUT_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in AUDIO_FORMATS:
            print(f"[found]  {path.relative_to(INPUT_DIR)}", flush=True)
            tracker.touch(path)


def main():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_queue: list[Path] = []
    queue_lock = threading.Lock()
    queue_event = threading.Event()

    def enqueue(path: Path):
        with queue_lock:
            if path not in file_queue:
                file_queue.append(path)
        queue_event.set()

    def worker():
        while True:
            queue_event.wait()
            queue_event.clear()
            with queue_lock:
                batch = list(file_queue)
                file_queue.clear()
            if batch:
                process_batch(batch)

    threading.Thread(target=worker, daemon=True).start()

    tracker = StabilityTracker(enqueue)
    observer = PollingObserver()
    observer.schedule(AudioHandler(tracker), str(INPUT_DIR), recursive=True)
    observer.start()

    print(f"Watching {INPUT_DIR} -> {OUTPUT_DIR}", flush=True)
    scan_existing(tracker)

    try:
        while observer.is_alive():
            observer.join(timeout=1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
