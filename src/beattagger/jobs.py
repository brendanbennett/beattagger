"""A single-worker job queue for the web app: GPU work (analysis, features, training, watcher batches) runs one
job at a time, so nothing competes for the GPU.

Two kinds of job:
  * command jobs run `beattagger <args>` in a subprocess. Its output becomes the job log, it can be cancelled
    (the process group is killed), and the GPU memory is freed when it exits.
  * function jobs run a Python callable in the worker thread (used for the watcher's batches).
"""
from __future__ import annotations

import itertools
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

_ids = itertools.count(1)
# Per-file result lines printed by analyze / features: "  ok <name> ..." or "  x <name>: <error>".
_OK = re.compile(r"^\s*ok\s")
_FAIL = re.compile(r"^\s*x\s")


@dataclass
class Job:
    kind: str
    title: str
    args: list[str] | None = None
    fn: Callable[[Callable[[str], None]], None] | None = None
    total: int | None = None  # files expected, for a progress bar (None: unknown)
    id: int = field(default_factory=lambda: next(_ids))
    state: str = "queued"  # queued | running | done | failed | cancelled
    done: int = 0
    failed: int = 0
    log: deque = field(default_factory=lambda: deque(maxlen=3000))
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    proc: subprocess.Popen | None = None
    cancel_requested: bool = False

    def write(self, line: str) -> None:
        line = line.rstrip("\n")
        self.log.append(line)
        if _OK.match(line):
            self.done += 1
        elif _FAIL.match(line):
            self.failed += 1

    def summary(self, with_log: bool = False, tail: int = 12) -> dict:
        d = {"id": self.id, "kind": self.kind, "title": self.title, "state": self.state, "total": self.total,
             "done": self.done, "failed": self.failed, "created": self.created, "started": self.started,
             "finished": self.finished, "command": ("beattagger " + " ".join(self.args)) if self.args else None}
        lines = list(self.log)
        d["log"] = lines if with_log else lines[-tail:]
        return d


class JobQueue:
    def __init__(self, keep: int = 100):
        self._jobs: list[Job] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._keep = keep
        self.listeners: list[Callable[[Job], None]] = []  # called when a job finishes
        threading.Thread(target=self._worker, daemon=True, name="jobs").start()

    # ---- public ---------------------------------------------------------------------------------
    def submit(self, job: Job) -> Job:
        with self._lock:
            self._jobs.append(job)
            finished = [j for j in self._jobs if j.state not in ("queued", "running")]
            for j in finished[:max(0, len(finished) - self._keep)]:
                self._jobs.remove(j)
        self._wake.set()
        return job

    def command(self, kind: str, title: str, args: list[str], total: int | None = None) -> Job:
        return self.submit(Job(kind=kind, title=title, args=args, total=total))

    def function(self, kind: str, title: str, fn: Callable[[Callable[[str], None]], None],
                 total: int | None = None) -> Job:
        return self.submit(Job(kind=kind, title=title, fn=fn, total=total))

    def get(self, job_id: int) -> Job | None:
        with self._lock:
            return next((j for j in self._jobs if j.id == job_id), None)

    def list(self) -> list[Job]:
        with self._lock:
            return list(self._jobs)

    def cancel(self, job_id: int) -> bool:
        job = self.get(job_id)
        if job is None:
            return False
        with self._lock:
            if job.state == "queued":
                job.state, job.finished = "cancelled", time.time()
                return True
        if job.state == "running" and job.proc is not None:
            job.cancel_requested = True
            try:
                os.killpg(job.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return True
        return False  # function jobs can't be interrupted

    def clear_finished(self) -> None:
        with self._lock:
            self._jobs = [j for j in self._jobs if j.state in ("queued", "running")]

    def busy(self) -> bool:
        with self._lock:
            return any(j.state in ("queued", "running") for j in self._jobs)

    # ---- worker ---------------------------------------------------------------------------------
    def _next(self) -> Job | None:
        with self._lock:
            job = next((j for j in self._jobs if j.state == "queued"), None)
            if job is not None:
                job.state, job.started = "running", time.time()
            return job

    def _worker(self) -> None:
        while True:
            job = self._next()
            if job is None:
                self._wake.wait()
                self._wake.clear()
                continue
            try:
                ok = self._run_command(job) if job.args is not None else self._run_function(job)
                job.state = "cancelled" if job.cancel_requested else ("done" if ok else "failed")
            except BaseException as e:  # incl. SystemExit (missing GPU stack): the worker must survive
                job.write(f"error: {e}" if isinstance(e, SystemExit) else f"error: {e!r}")
                job.state = "failed"
            job.finished = time.time()
            job.proc = None
            for cb in self.listeners:
                try:
                    cb(job)
                except Exception:
                    pass

    def _run_command(self, job: Job) -> bool:
        env = {**os.environ, "COLUMNS": "160", "TERM": "dumb", "NO_COLOR": "1", "PYTHONUNBUFFERED": "1"}
        job.write("$ beattagger " + " ".join(job.args))
        job.proc = subprocess.Popen([sys.executable, "-m", "beattagger.cli", *job.args], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
                                    start_new_session=True)
        assert job.proc.stdout is not None
        for line in job.proc.stdout:
            job.write(line)
        code = job.proc.wait()
        if job.cancel_requested:
            job.write("cancelled")
        elif code != 0:
            job.write(f"exited with code {code}")
        return code == 0

    def _run_function(self, job: Job) -> bool:
        def log(msg: str) -> None:
            print(msg, flush=True)  # also to the container log, as the plain watcher did
            for line in str(msg).splitlines() or [""]:
                job.write(line)
        job.fn(log)
        return True
