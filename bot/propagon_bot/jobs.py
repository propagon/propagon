"""The job queue: every simulation runs in a process of its own, with a limit on time and memory."""
from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field

from . import limits

log = logging.getLogger("propagon_bot")
KEEP_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "SYSTEMROOT", "BOT_CACHE", "NUMBA_CACHE_DIR",
            "MPLCONFIGDIR", "HTTPS_PROXY", "https_proxy", "SSL_CERT_FILE", "BOT_OVERPASS_URL",
            "BOT_TILES_URL", "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES")


class Refused(Exception):
    """The job was not accepted; the text goes to the person."""


@dataclass(eq=False)
class Job:
    user: int
    chat: int
    title: str
    kind: str
    args: dict
    done: object                       # called with (job, result, folder); the folder is deleted afterwards
    files: dict = field(default_factory=dict)
    number: int = 0
    state: str = "waiting"
    note: dict = field(default_factory=dict)   # what the caller wants to remember
    process: object = None


class Queue:
    """Runs jobs in the order they came, :data:`limits.JOBS_AT_ONCE` at a time."""

    def __init__(self, workers: int | None = None):
        self._wait, self._run, self._cv = deque(), [], threading.Condition()
        self._numbers, self._closed = itertools.count(1), False
        self._hour = limits.Rate(limits.PER_HOUR, 3600)
        self._threads = [threading.Thread(target=self._loop, daemon=True) for _ in range(workers or limits.JOBS_AT_ONCE)]
        for t in self._threads:
            t.start()

    def add(self, job: Job) -> int:
        """Accepts a job and returns how many are before it, or raises :class:`Refused`."""
        with self._cv:
            if sum(j.user == job.user for j in [*self._wait, *self._run]) >= limits.PER_PERSON:
                raise Refused(f"You already have {limits.PER_PERSON} jobs waiting or running. "
                              "Wait for one, or stop one with /cancel.")
            if len(self._wait) >= limits.QUEUE:
                raise Refused("The queue is full right now. Please try again in a few minutes.")
            if not self._hour.allow(job.user):
                m = int(self._hour.wait(job.user) // 60) + 1
                raise Refused(f"That was {limits.PER_HOUR} jobs in an hour, the limit for one person. "
                              f"The next one can start in {m} min. For larger studies, run Propagon on your own "
                              "computer: pip install propagon")
            job.number = next(self._numbers)
            before = len(self._wait) + max(0, len(self._run) - len(self._threads) + 1)
            self._wait.append(job)
            self._cv.notify()
            return before

    def of(self, user: int) -> list[Job]:
        with self._cv:
            return [j for j in [*self._run, *self._wait] if j.user == user]

    def cancel(self, user: int) -> int:
        """Stops every job of a person; returns how many."""
        with self._cv:
            mine = [j for j in [*self._run, *self._wait] if j.user == user]
            for j in mine:
                j.state = "cancelled"
                if j in self._wait:
                    self._wait.remove(j)
                _kill(j.process)
        return len(mine)

    def close(self):
        with self._cv:
            self._closed = True
            self._wait.clear()
            for j in self._run:
                j.state = "cancelled"
                _kill(j.process)
            self._cv.notify_all()

    def _loop(self):
        while True:
            with self._cv:
                while not self._wait and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                job = self._wait.popleft()
                job.state = "running"
                self._run.append(job)
            folder = tempfile.mkdtemp(prefix="propagon-bot-")
            try:
                result = self._work(job, folder)
                if job.state != "cancelled":
                    job.done(job, result, folder)
            except Exception:                                      # one bad job never stops the queue
                log.exception("job %d (%s)", job.number, job.kind)
            finally:
                with self._cv:
                    self._run.remove(job)
                shutil.rmtree(folder, ignore_errors=True)

    def _work(self, job: Job, folder: str) -> dict:
        for name, data in job.files.items():
            with open(os.path.join(folder, name), "wb") as f:
                f.write(data)
        with open(os.path.join(folder, "job.json"), "w") as f:
            json.dump(dict(kind=job.kind, args=job.args), f)
        # The simulation never sees the bot's token: only these variables are passed on.
        env = {k: v for k, v in os.environ.items() if k in KEEP_ENV}
        env.update(OMP_NUM_THREADS=limits.JOB_THREADS, OPENBLAS_NUM_THREADS=limits.JOB_THREADS,
                   NUMBA_NUM_THREADS=limits.JOB_THREADS, MPLBACKEND="Agg")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join(x for x in (root, env.get("PYTHONPATH")) if x)
        with open(os.path.join(folder, "log.txt"), "wb") as out:
            with self._cv:
                if job.state == "cancelled":
                    return {}
                p = job.process = subprocess.Popen(
                    [sys.executable, "-m", "propagon_bot.worker", folder, str(limits.JOB_MEMORY_MB)],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=env, cwd=folder, start_new_session=True)
            try:
                p.wait(limits.JOB_SECONDS)
            except subprocess.TimeoutExpired:
                _kill(p)
                p.wait()
                return dict(error=f"It took longer than {limits.JOB_SECONDS} s, the limit for one job here. "
                                  "Try a smaller area, fewer points or fewer reflections.")
        try:
            with open(os.path.join(folder, "result.json")) as f:
                return json.load(f)
        except (OSError, ValueError):
            with open(os.path.join(folder, "log.txt"), errors="replace") as f:
                tail = f.read()[-2000:]
            log.error("job %d (%s) ended with code %s\n%s", job.number, job.kind, p.returncode, tail)
            return dict(error="The simulation stopped without a result, most likely because it needed more memory "
                              "than one job may use here. Try a smaller one.")


def _kill(p):
    if p is not None and p.poll() is None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
        except ProcessLookupError:
            pass
