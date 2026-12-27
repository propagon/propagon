"""The worker: asks the server for jobs and runs each one in a process of its own.

It needs no open port and no access to the database: a second worker, for example on a computer with more
processors, only needs the address of the server and the token."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import check_version
from .client import Lost, Server

log = logging.getLogger("worker")
# the only variables that a simulation sees; the token is not one of them
KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES",
        "XDG_CACHE_HOME", "TILES_URL", "GPU_BACKEND", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES", "HTTPS_PROXY", "https_proxy", "SSL_CERT_FILE")
IDLE = float(os.environ.get("IDLE_MINUTES") or 0)      # for a computer that is paid by the hour: ends after so long without work
MEMORY = "It needs more memory than one run may use. Try fewer receivers, users or a smaller map."


def environment(cores: int) -> dict:
    n = str(cores)
    return {**{k: v for k, v in os.environ.items() if k in KEEP}, "JOB_CORES": n, "OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n,
            "NUMBA_NUM_THREADS": n, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}


def kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)           # with the processes that a study started
    except ProcessLookupError:
        pass
    p.wait()


class Worker:
    def __init__(self, server: Server, cores: int, machine: str = "standard"):
        check_version()
        self.server, self.cores, self.machine, self.stopping = server, cores, machine, threading.Event()

    def loop(self):
        wait, busy = 1.0, time.monotonic()
        while not self.stopping.is_set():
            try:
                job = self.server.post("/claim", machine=self.machine)
                wait = 1.0
            except Exception as e:                 # the server restarts or the network is down: try again, slower and slower
                log.warning("no answer from the server: %s", e)
                self.stopping.wait(wait)
                wait = min(30.0, 2 * wait)
                continue
            if not job:
                if IDLE and time.monotonic() - busy > 60 * IDLE:
                    log.info("nothing to do for %g minutes", IDLE)
                    return
                self.stopping.wait(1.0)
                continue
            try:
                self.work(job)
            except Lost as e:
                log.info("%s %s was given up: %s", job["type"], job["id"], e)
            except Exception:
                log.exception("%s %s", job["type"], job["id"])
                self._try_finish(job, status="failed", free=True, error="The result could not be stored. Please run it again.")
            busy = time.monotonic()

    def _try_finish(self, job, **answer):
        try:
            self.server.post(f"/{job['type']}/{job['id']}/finish", **answer)
        except Exception as e:
            log.warning("%s %s: %s", job["type"], job["id"], e)

    def work(self, job: dict):
        t0, where = time.monotonic(), f"/{job['type']}/{job['id']}"
        log.info("%s %s starts", job["type"], job["id"])
        with tempfile.TemporaryDirectory(prefix="propagon-", ignore_cleanup_errors=True) as folder:
            if job.get("map") and not job.get("place"):
                try:
                    job["map_file"] = self.server.get_map(job, folder)
                except Lost:                       # deleted, or no longer our job; `finish` finds out which
                    return self._try_finish(job, status="failed", free=True, error="The map of this setup was deleted.")
            with open(os.path.join(folder, "job.json"), "w", encoding="utf-8") as f:
                json.dump(job, f)
            answer = self._simulate(job, folder, where, t0)
            if answer["status"] == "done":
                self._send(job, os.path.join(folder, "out"), where)
            answer = {k: v for k, v in answer.items() if v is not None}
            self.server.post(where + "/finish", **answer)
        log.info("%s %s: %s after %.1f s", job["type"], job["id"], answer["status"], time.monotonic() - t0)

    def _simulate(self, job, folder, where, t0) -> dict:
        with open(os.path.join(folder, "log.txt"), "wb") as out:
            p = subprocess.Popen([sys.executable, "-m", "propagon_worker.job", folder], stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                 env=environment(min(self.cores, job["limits"].get("cores") or self.cores)), start_new_session=True)
        beat, progress = 0.0, [0.0, "Starting"]
        try:
            while p.poll() is None:
                if self.stopping.is_set():
                    return dict(status="released")
                if time.monotonic() - t0 > job["limits"]["seconds"]:
                    return dict(status="failed", error=f"It was stopped after {job['limits']['seconds'] / 60:g} minutes, the limit of this run. Try a smaller one, or a faster machine.")
                if time.monotonic() - beat > 1.5:
                    beat = time.monotonic()
                    try:
                        with open(os.path.join(folder, "progress.json"), encoding="utf-8") as f:
                            progress = json.load(f)
                    except (OSError, ValueError):
                        pass
                    if self._beat(where, progress):
                        return dict(status="cancelled")
                time.sleep(0.1)
        finally:
            kill(p)
        try:
            with open(os.path.join(folder, "answer.json"), encoding="utf-8") as f:
                answer = json.load(f)
            return dict(answer, free=answer["status"] == "failed")     # only a finished or stopped run costs something
        except (OSError, ValueError):
            with open(os.path.join(folder, "log.txt"), errors="replace") as f:
                log.error("%s ended with code %s\n%s", where, p.returncode, f.read()[-3000:])
            return dict(status="failed", free=True, error=MEMORY)

    def _beat(self, where, progress) -> bool:
        """Tells the server that the job is alive; True when its owner wants it stopped."""
        try:
            return self.server.post(where + "/beat", progress=progress[0], message=progress[1])["cancel"]
        except Lost:
            raise
        except Exception as e:                     # a short break of the connection is not the end of a simulation
            log.warning("%s: %s", where, e)
            return False

    def _send(self, job, out, where):
        alive = threading.Event()

        def keep():                                # a large file takes longer than the server waits for a sign of life
            while not alive.wait(10):
                try:
                    self._beat(where, [1.0, "Storing the results"])
                except Lost:
                    return
        t = threading.Thread(target=keep, daemon=True)
        t.start()
        try:
            for root, _, names in os.walk(out):
                for name in sorted(names):
                    path = os.path.join(root, name)
                    if not os.path.islink(path):
                        self.server.put_file(job, path, os.path.relpath(path, out).replace(os.sep, "/"))
        finally:
            alive.set()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    url, token = os.environ["SERVER_URL"], os.environ.pop("WORKER_TOKEN")
    if sys.platform == "linux":                    # simulations run as the same user; they must not read this process
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)     # PR_SET_DUMPABLE
    at_once = int(os.environ.get("JOBS_AT_ONCE") or 1)
    cores = int(os.environ.get("JOB_CORES") or max(1, (os.cpu_count() or 1) // at_once))
    from .catalog import catalog
    data, machine = catalog(), os.environ.get("MACHINE") or "standard"
    workers = [Worker(Server(url, token, f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"), cores, machine) for _ in range(at_once)]

    def stop(*_):
        for w in workers:
            w.stopping.set()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not workers[0].stopping.is_set():
        try:
            workers[0].server.post("/hello", catalog=data)
            break
        except Exception as e:
            log.warning("waiting for the server: %s", e)
            workers[0].stopping.wait(3)
    log.info("ready: Propagon %s, %d studies, machine %s, %d at once with %d cores each", data["version"], len(data["studies"]), machine, at_once, cores)
    threads = [threading.Thread(target=w.loop) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(1)                              # short, so that signals are handled


if __name__ == "__main__":
    main()
