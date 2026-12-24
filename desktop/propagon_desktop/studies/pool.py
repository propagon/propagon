"""Work spread over the processor cores, with progress."""
from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def die_with_parent():
    """End this process when the one that started it is gone, however it ended."""
    parent = mp.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def _child():
    die_with_parent()
    from propagon_desktop import system
    system.prepare()
    warnings.simplefilter("ignore")


def memory_gb() -> float:
    """Installed memory of this computer."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "page", "page_free", "virtual", "virtual_free", "ext")]
        s = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total / 1e9
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


_POOL = {}                                         # kept between runs: starting the processes takes seconds


def _pool(cores: int) -> ProcessPoolExecutor:
    if cores not in _POOL:
        close()
        for name in ONE_THREAD:                    # read by the new processes; this one has its threads already
            os.environ[name] = "1"
        _POOL[cores] = ProcessPoolExecutor(cores, mp_context=mp.get_context("spawn"), initializer=_child)
    return _POOL[cores]


def close():
    while _POOL:
        _POOL.popitem()[1].shutdown(cancel_futures=True)


class Context:
    """What a study gets besides its form: ``map`` and ``progress``."""

    def __init__(self, report=None, cores: int | None = None, memory: float = 0.4, setup=None, base=None, out=None):
        most = max(1, int(0.7 * memory_gb() / memory))
        self.cores = max(1, min(int(cores or os.cpu_count() or 1), most))
        self._report = report or (lambda share, text: None)
        self.setup, self.base = setup, base         # of the Channel workspace
        self._out = out

    def file(self, name) -> str:
        """Where a study writes a file that belongs to its result."""
        if self._out is None:
            self._out = tempfile.mkdtemp(prefix="study-")
            atexit.register(shutil.rmtree, self._out, True)
        return os.path.join(self._out, name)

    def progress(self, share, text=""):
        self._report(max(0.0, min(1.0, float(share))), text)

    def map(self, fn, items, start=0.0, end=1.0, text="", weight=None) -> list:
        """``[fn(x) for x in items]`` on every core, in order. ``fn`` must be a function of a
        module; ``weight(x)`` says how long an item takes, for the order and the progress bar."""
        items = list(items)
        w = [float(weight(x)) if weight else 1.0 for x in items]
        total, done = sum(w) or 1.0, 0.0
        self.progress(start, text)
        if self.cores == 1 or len(items) < 2:
            out = []
            for x, k in zip(items, w):
                out.append(fn(x))
                done += k
                self.progress(start + (end - start) * done / total, text)
            return out
        pool = _pool(self.cores)
        out = [None] * len(items)
        jobs = {pool.submit(fn, items[i]): i for i in sorted(range(len(items)), key=lambda i: -w[i])}
        for f in as_completed(jobs):
            out[jobs[f]] = f.result()
            done += w[jobs[f]]
            self.progress(start + (end - start) * done / total, text)
        return out


def run(key: str, values: dict, report=None, cores=None, setup=None, base=None, out=None) -> dict:
    """Run one study and return its result. ``values["sweep"] = {"field": ..., "values": ...}``
    runs it once for each value of one field and compares the results. ``out``: a folder for the files of the study."""
    import time

    import propagon

    from . import catalog, sweeps
    s = catalog()[key]
    values = dict(values)
    steps = sweeps.steps(s, values, values.pop("sweep", None))
    forms = [s.check(v) for _, v in steps]                                # all of them before the first one runs
    report = report or (lambda share, text: None)
    t0, results = time.perf_counter(), []
    try:
        for i, ((name, _), p) in enumerate(zip(steps, forms)):
            ctx = Context(lambda share, text, i=i, name=name: report((i + share) / len(steps), f"{name}: {text}" if name and text else text or name),
                          cores, s.memory, setup, base, out if len(steps) == 1 else None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    results.append(s.fn(p, ctx))
                except ValueError as e:
                    raise ValueError(f"{name}: {e}" if name else str(e)) from e
    except BaseException:
        close()                                    # stops what still waits, and replaces a broken pool
        raise
    r = results[0] if steps[0][0] == "" else sweeps.joined(s, steps, results)
    return dict(study=key, group=s.group, title=s.title, settings=forms[0], version=propagon.__version__, cores=ctx.cores,
                seconds=round(time.perf_counter() - t0, 1), kpis=[[a, b if isinstance(b, str) else str(b)] for a, b in r.get("kpis", [])],
                charts=r.get("charts", []), tables=r.get("tables", []),
                notes=[n for n in r.get("notes", []) if n] + [f"Save results also writes {f}" + (", which Wireshark opens." if f.endswith(".pcap") else ".") for f in r.get("files", [])],
                files=r.get("files", []))
