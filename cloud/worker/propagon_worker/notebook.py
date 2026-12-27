"""Runs the waiting experiments of one user, in a notebook of theirs (Google Colab) or on any computer:

    from propagon_worker.notebook import run
    run("https://cloud.example.com#pgn_...")

It shows what it does, and ends when nothing is waiting any more."""
from __future__ import annotations

import os
import re
import shutil
import socket
import time
import uuid

from .__main__ import Worker
from .client import Lost, Server


def memory_mb() -> int:
    """What this computer has, less what the notebook itself needs."""
    return max(1000, int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20) - 1200)


def graphics_card() -> bool:
    return shutil.which("nvidia-smi") is not None and os.system("nvidia-smi -L > /dev/null 2>&1") == 0


class Notebook(Worker):
    def __init__(self, server: Server, keep: str | None = None):
        super().__init__(server, os.cpu_count() or 1)
        self.keep, self.stored, self.shown, self.left = keep, 0, None, []

    def _beat(self, where, progress):
        stop = super()._beat(where, progress)
        line = f"  {100 * progress[0]:3.0f} %  {progress[1]}"
        if line != self.shown:
            print(line.ljust(90), end="\r", flush=True)
            self.shown = line
        return stop

    def _send(self, job, out, where):
        if self.keep:
            name = re.sub(r"[^\w .()-]", "_", job.get("title") or "Map").strip(" .") or "Experiment"
            folder = os.path.join(self.keep, name, f"run {job.get('number', 1)}")
            shutil.copytree(out, folder, dirs_exist_ok=True)
            print(f"\n  Copied to {folder}")
        most, self.left = job["limits"].get("storeMb", 1e9) * 1e6, []
        for root, _, names in os.walk(out):        # what the page cannot keep stays here
            for n in names:
                path = os.path.join(root, n)
                if os.path.getsize(path) > most:
                    self.left.append(os.path.relpath(path, out))
                    os.remove(path)
        super()._send(job, out, where)

    def next(self) -> dict | None:
        return self.server.post("/claim", machine="own") or None

    def do(self, job: dict) -> dict:
        """One job, start to end; returns the answer that the server got."""
        limits, answer = job["limits"], {}
        limits.update(storeMb=limits["fileMb"], fileMb=20_000, memoryMb=memory_mb(), cores=self.cores)
        post = self.server.post

        def watch(path, **body):
            r = post(path, **body)
            if path.endswith("/finish"):
                answer.update(body)
            return r
        self.server.post = watch
        try:
            self.work(job)
        except Lost:
            answer.setdefault("status", "cancelled")
        except KeyboardInterrupt:
            self._try_finish(job, status="cancelled")
            raise
        except Exception as e:
            self._try_finish(job, status="failed", error=f"The result could not be stored: {e}"[:2000])
        finally:
            self.server.post = post
        return answer


def run(code: str, keep: str | None = None) -> int:
    """``code``: the connection code from your page. ``keep``: a folder that gets a copy of every result, for example on
    Google Drive. Returns how many experiments were finished."""
    url, _, token = code.strip().partition("#")
    if not re.match(r"https?://", url) or not token.startswith("pgn_"):
        raise SystemExit("This is not a connection code. Press “Copy my connection code” on your page and paste it here.")
    if graphics_card():
        try:
            import torch
            if torch.cuda.is_available():
                os.environ["GPU_BACKEND"] = "torch"
        except ImportError:
            pass
    me = Notebook(Server(url, token, f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}", "/api/mine"), keep)
    print(f"This computer: {me.cores} processors, {memory_mb() / 1000:.0f} GB of memory, {'a graphics card' if 'GPU_BACKEND' in os.environ else 'no graphics card'}.")
    done, passed = 0, 0
    while True:
        try:
            job = me.next()
        except RuntimeError as e:
            raise SystemExit(str(e)) from None
        if not job:
            break
        what = "Preparing a map" if job["type"] == "map" else f"{job['title']}, run {job['number']}"
        print(f"\n{what}")
        if (job.get("needMb") or 0) > memory_mb():  # it would end the whole notebook
            me._try_finish(job, status="failed", error=f"It needs about {job['needMb'] / 1000:.0f} GB of memory, and this notebook has {memory_mb() / 1000:.0f} GB. "
                           "Choose Runtime, Change runtime type, High-RAM in Colab, and run it again.")
            print("  This notebook has too little memory for it. Choose Runtime, Change runtime type, High-RAM, and run it again from your page.")
            continue
        if job.get("gpu") and "GPU_BACKEND" not in os.environ:
            print("  No graphics card here, so it runs on the processors. For one: Runtime, Change runtime type, T4 GPU.")
        t = time.monotonic()
        a = me.do(job)
        passed += 1
        if a.get("status") == "done":
            done += 1
            print(f"  Done after {time.monotonic() - t:.0f} s".ljust(90))
            for name, value in a.get("kpis") or []:
                print(f"    {name}: {value}")
            if me.left:
                print(f"  Too large for your page, so not stored there: {', '.join(me.left)}" + ("" if keep else ". Keep a copy on Google Drive to have them."))
            if job.get("page"):
                print(f"  See it: {job['page']}")
        else:
            print(f"  {dict(cancelled='Stopped', failed='Failed').get(a.get('status'), 'Ended')}. {a.get('error', '')}".ljust(90))
    print(f"\nNothing is waiting any more. {done} of {passed} finished." if passed else "\nNothing is waiting. Press Run on your page first, then run this cell again.")
    return done
