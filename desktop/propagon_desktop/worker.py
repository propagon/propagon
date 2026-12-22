"""Runs simulations in a process of their own, so that the window stays
responsive and Stop ends a run at once, whatever it is doing."""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import traceback
from concurrent.futures.process import BrokenProcessPool

_ctx = mp.get_context("spawn")


class Stopped(Exception):
    """The run was stopped by the user."""


def _task(name):
    if name == "setup":
        from propagon_desktop import engine
        return lambda report, **a: engine.run(**a)
    if name == "study":
        from propagon_desktop.studies import pool
        return pool.run
    from propagon_desktop import library
    return {"city": library.view, "city-dataset": library.dataset, "city-setup": library.as_setup}[name]


def _serve(conn, warm):
    from propagon_desktop import system
    from propagon_desktop.studies.pool import die_with_parent
    die_with_parent()
    system.prepare()
    if warm:
        from propagon_desktop import engine
        engine.warm_up()
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, KeyboardInterrupt):
            os._exit(0)                            # the window is gone; do not wait for running parts
        try:
            conn.send(("ok", _task(name)(report=lambda share, text: conn.send(("progress", (share, text))), **args)))
        except MemoryError:
            conn.send(("error", "not enough memory for this. Use a smaller setup"))
        except BrokenProcessPool:
            conn.send(("error", "a part of the simulation ended unexpectedly, most often because the computer ran out of memory. Use fewer cores or a smaller setup"))
        except Exception as e:                     # shown in the window; the details go to the log
            traceback.print_exc()
            conn.send(("error", str(e) or type(e).__name__))


class Runner:
    """One simulation process, replaced after a stop or a crash. ``warm``: start it early,
    with the ray-tracing kernels loaded; otherwise it starts with the first run."""

    def __init__(self, warm=True):
        self._busy, self._warm = threading.Lock(), warm
        self._stopped, self._proc, self.progress = False, None, (0.0, "")
        if warm:
            self._start()

    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def _start(self):
        self._conn, child = _ctx.Pipe()
        # not a daemon: studies start processes of their own. They all end with this one (die_with_parent)
        self._proc = _ctx.Process(target=_serve, args=(child, self._warm))
        self._proc.start()
        child.close()

    def run(self, task, **args):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("a simulation is already running")
        try:
            self._stopped, self.progress = False, (0.0, "Starting")
            if self._proc is None or not self._proc.is_alive():
                self._start()
            try:
                self._conn.send((task, args))
                while True:
                    kind, value = self._conn.recv()
                    if kind != "progress":
                        break
                    self.progress = value
            except (EOFError, OSError):            # the process ended: stopped, or killed by the system
                self._proc.join(5)
                self._start()
                if self._stopped:
                    raise Stopped() from None
                raise RuntimeError("the simulation ended unexpectedly, most often because the computer ran out of "
                                   "memory. Use fewer receivers or a smaller map") from None
            if kind == "error":
                raise RuntimeError(value)
            return value
        finally:
            self._busy.release()

    def stop(self):
        if self.busy:
            self._stopped = True
            self._proc.terminate()

    def close(self):
        self._stopped = True
        if self._proc is not None:
            self._proc.terminate()
