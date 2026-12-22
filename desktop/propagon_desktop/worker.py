"""Runs simulations in a process of their own, so that the window stays
responsive and Stop ends a run at once, whatever it is doing."""
from __future__ import annotations

import multiprocessing as mp
import threading
import traceback

_ctx = mp.get_context("spawn")


class Stopped(Exception):
    """The run was stopped by the user."""


def _serve(conn):
    from propagon_desktop import system
    system.prepare()
    from propagon_desktop import engine
    engine.warm_up()
    while True:
        try:
            setup, out_dir = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            conn.send(("ok", engine.run(setup, out_dir)))
        except MemoryError:
            conn.send(("error", "not enough memory for this setup. Use fewer receivers or a smaller map"))
        except Exception as e:                     # shown in the window; the details go to the log
            traceback.print_exc()
            conn.send(("error", str(e) or type(e).__name__))


class Runner:
    """One simulation process, started early and replaced after a stop or a crash."""

    def __init__(self):
        self._busy = threading.Lock()
        self._stopped = False
        self._start()

    def _start(self):
        self._conn, child = _ctx.Pipe()
        self._proc = _ctx.Process(target=_serve, args=(child,), daemon=True)
        self._proc.start()
        child.close()

    def run(self, setup, out_dir) -> dict:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("a simulation is already running")
        try:
            self._stopped = False
            if not self._proc.is_alive():
                self._start()
            try:
                self._conn.send((setup, str(out_dir)))
                kind, value = self._conn.recv()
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
        if self._busy.locked():
            self._stopped = True
            self._proc.terminate()

    def close(self):
        self._stopped = True
        self._proc.terminate()
