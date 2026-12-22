"""Long dataset jobs: many small parts on disk instead of one big run in memory.

A job is a folder with ``job.json`` (what to make) and one ``part_00000.npz`` per
part. A part is written under another name first and renamed when it is
complete, so every part in the folder is good and an interrupted job goes on
with the missing ones. Each part depends only on ``job.json`` and its number:
stopping, resuming or using more processes never changes the data.

Two kinds of data:

* ``channels``: OFDM channel matrices of every outdoor point of a grid on the
  map, from ray tracing (:func:`propagon.atlas.generate`).
* the TR 38.843 datasets of :mod:`propagon.ai` (``csi``, ``csi-prediction``,
  ``beam``, ``beam-temporal``, ``positioning``). Every part is a drop of its
  own with the seed ``seed + part``.

The same folder also runs without the window, for example on a server:
``python -m propagon_desktop.jobs run FOLDER --processes 16``.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import propagon

AI_KINDS = {"csi": "CSI compression", "csi-prediction": "CSI prediction", "beam": "Beam prediction in space",
            "beam-temporal": "Beam prediction in time", "positioning": "Indoor positioning"}
RAY_OPTIONS = ("max_depth", "diffraction", "refraction", "scattering", "penetration", "wall_model", "mixed",
               "scattering_coefficient", "roughness", "max_transmissions")
PART_BYTES = 64e6                                  # channel matrices per part, before compression
READ_ME = '''"""Read this dataset part by part. Needs only NumPy."""
import glob
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
for name in sorted(glob.glob(os.path.join(here, "part_*.npz"))):
    with np.load(name) as part:
        print(os.path.basename(name), {k: part[k].shape for k in part.files if not k.startswith("_")})
        break  # remove this line to go through every part
'''


# --------------------------------------------------------------------------- #
# what a job makes
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=2)
def _site(key: str):
    """Scene, tracer and outdoor grid of a channel job; built once per process."""
    from propagon import RayTracer, config
    from propagon.atlas import DeviceSet
    s = json.loads(key)
    scene = config._scene({"scene": s["scene"]}, os.getcwd())
    x0, x1, y0, y1 = s["area"]
    x, y = np.arange(x0, x1 + 1e-9, s["spacing"]), np.arange(y0, y1 + 1e-9, s["spacing"])
    X, Y = np.meshgrid(x, y)
    p = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(s["height"]))]
    p = p[scene.inside(p) < 0]
    return scene, RayTracer(scene, seed=s["seed"], **s["raytrace"]), DeviceSet("grid", p, "grid")


def _site_key(spec: dict) -> str:
    return json.dumps({k: spec[k] for k in ("scene", "area", "spacing", "height", "seed", "raytrace")}, sort_keys=True)


def _ports(a: dict) -> int:
    return int(a["rows"]) * int(a["cols"]) * (2 if a.get("polarization") == "X" else 1)


def plan(spec: dict) -> dict:
    """Check a job and work out its size: ``samples``, ``parts``, ``per_part`` and ``bytes`` before compression
    (``None`` for the AI datasets)."""
    if spec["kind"] == "channels":
        if spec["spacing"] <= 0 or spec["height"] <= 0:
            raise ValueError("the spacing and the height must be above 0")
        area = spec["area"]
        if (area[1] - area[0]) * (area[3] - area[2]) / spec["spacing"] ** 2 > 2e7:
            raise ValueError("this grid has more than 20 million points. Use a larger spacing")
        n = len(_site(_site_key(spec))[2])
        if not n:
            raise ValueError("no point of the grid is outdoors")
        one = 8 * len(spec["transmitters"]) * _ports(spec["tx_array"]) * _ports(spec["rx_array"]) * int(spec["subcarriers"])
        per = int(min(1000, max(1, PART_BYTES // one)))
        return dict(samples=n, per_part=per, parts=math.ceil(n / per), bytes=n * one)
    if spec["kind"] not in AI_KINDS:
        raise ValueError(f"unknown kind of dataset {spec['kind']!r}")
    n, per = int(spec["samples"]), int(spec.get("per_part", 50))
    if n < 1:
        raise ValueError("the dataset needs at least one sample")
    return dict(samples=n, per_part=per, parts=math.ceil(n / per), bytes=None)


def make_part(spec: dict, k: int, path: str) -> int:
    """Compute part ``k`` and write it to ``path``; returns its number of samples."""
    p = spec["plan"]
    n = min(p["per_part"], p["samples"] - k * p["per_part"])
    if spec["kind"] == "channels":
        from propagon import atlas
        scene, tracer, grid = _site(_site_key(spec))
        lo = k * p["per_part"]
        rx = atlas.DeviceSet("grid", grid.positions[lo:lo + n], "grid")
        sc = atlas.trace_scenario("job", scene, {"bs": np.asarray(spec["transmitters"], float)}, {"grid": rx},
                                  carriers=[spec["fc"]], tracer=tracer)
        ds = atlas.generate(sc, dict(tx_array=dict(spec["tx_array"]), rx_array=dict(spec["rx_array"]),
                                     ofdm=dict(subcarriers=int(spec["subcarriers"]), spacing=float(spec["subcarrier_spacing"]))))
        ds.rx_index = ds.rx_index + lo             # the number of the point in the whole job
        if not spec.get("paths"):
            ds.paths = {}
        ds.save(path)
        return n
    from propagon import ai
    kind, seed = spec["kind"], int(spec["seed"]) + k
    if kind.startswith("csi"):
        d = ai.csi_dataset(n, "prediction" if kind.endswith("prediction") else "compression", seed=seed)
    elif kind.startswith("beam"):
        d = ai.beam_dataset(n, "temporal" if kind.endswith("temporal") else "spatial", seed=seed)
    else:
        d = ai.positioning_dataset(n, seed=seed)
    d.save(path)
    return n


# --------------------------------------------------------------------------- #
# job folders
# --------------------------------------------------------------------------- #
def create(spec: dict, folder) -> Path:
    """Make a new job folder. The map is copied into it, so the folder is complete on its own."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder.name} is not empty")
    spec = json.loads(json.dumps(spec))
    spec["raytrace"] = {k: v for k, v in (spec.get("raytrace") or {}).items() if k in RAY_OPTIONS}
    spec["plan"] = plan(spec)
    if spec["kind"] == "channels" and spec["tx_array"].get("orientation") == "toward_center":
        # fixed now for the whole job: a part must not turn the antennas towards its own points
        tx, c = np.asarray(spec["transmitters"], float), _site(_site_key(spec))[2].positions.mean(0)
        d = c - tx
        down = np.degrees(np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1])))
        spec["tx_array"]["orientation"] = np.c_[np.degrees(np.arctan2(d[:, 1], d[:, 0])), down, 0 * down].tolist()
    folder.mkdir(parents=True, exist_ok=True)
    need, free = (spec["plan"]["bytes"] or 0), shutil.disk_usage(folder).free
    if need > free:
        raise ValueError(f"this dataset can need {need / 1e9:.0f} GB and the disk has {free / 1e9:.0f} GB free")
    for key in ("geojson", "osm", "mesh"):
        src = (spec.get("scene") or {}).get(key)
        if src:
            shutil.copy(src, folder / Path(src).name)
            spec["scene"][key] = Path(src).name
    spec["propagon"] = propagon.__version__
    _write(folder / "read_dataset.py", READ_ME)
    _write(folder / "job.json", json.dumps(spec, indent=1))
    return folder


def _write(path: Path, text: str):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load(folder) -> dict:
    """The job of a folder, with the path of its map made absolute."""
    folder = Path(folder).resolve()
    try:
        spec = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{folder.name} holds no dataset job (job.json is missing)") from None
    for key in ("geojson", "osm", "mesh"):
        if key in (spec.get("scene") or {}):
            spec["scene"][key] = str(folder / Path(spec["scene"][key]).name)
    return spec


def part_path(folder, k: int) -> Path:
    return Path(folder) / f"part_{k:05d}.npz"


def missing(folder, spec) -> list:
    return [k for k in range(spec["plan"]["parts"]) if not part_path(folder, k).exists()]


def status(folder) -> dict:
    spec = load(folder)
    p = spec["plan"]
    done = [k for k in range(p["parts"]) if part_path(folder, k).exists()]
    return dict(folder=str(folder), kind=spec["kind"], samples=p["samples"], parts=p["parts"], done=len(done),
                done_samples=sum(min(p["per_part"], p["samples"] - k * p["per_part"]) for k in done),
                size=sum(part_path(folder, k).stat().st_size for k in done))


def default_processes(kind: str) -> int:
    """Ray tracing already uses every core; the AI datasets run one part per core and leave one free."""
    return 1 if kind == "channels" else max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
def _work(folder, spec, todo, results, parent):
    """One process: take the next part until none is left (or until the app is gone)."""
    from propagon_desktop import system
    system.prepare()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    while os.getppid() == parent:
        try:
            k = todo.get_nowait()
        except queue.Empty:
            return
        path, t0 = part_path(folder, k), time.perf_counter()
        tmp = Path(folder) / f"writing_{k:05d}.npz"
        try:
            n = make_part(spec, k, str(tmp))
            os.replace(tmp, path)
            results.put(("done", k, n, time.perf_counter() - t0))
        except Exception as e:
            tmp.unlink(missing_ok=True)
            results.put(("error", k, "not enough memory" if isinstance(e, MemoryError) else str(e) or type(e).__name__, 0))
            return


class Job:
    """Runs a job folder in the background; ``state()`` is what the window shows."""

    def __init__(self, folder, processes: int | None = None):
        self.folder, self.spec = Path(folder).resolve(), load(folder)
        self.processes = int(processes or default_processes(self.spec["kind"]))
        self.error, self.running, self._stop = None, True, threading.Event()
        self._t0, self._samples = time.time(), 0
        for f in self.folder.glob("writing_*.npz"):
            f.unlink()                             # half a part of an interrupted run
        self._status = status(self.folder)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        ctx = mp.get_context("spawn")
        todo, results = ctx.Queue(), ctx.Queue()
        parts = missing(self.folder, self.spec)
        for k in parts:
            todo.put(k)
        n = min(self.processes, len(parts))
        time.sleep(0.2 if parts else 0)            # let the queue fill, get_nowait must not find it empty
        procs = [ctx.Process(target=_work, args=(str(self.folder), self.spec, todo, results, os.getpid()), daemon=True)
                 for _ in range(n)]
        awake = _keep_awake()
        try:
            for p in procs:
                p.start()
            left = len(parts)
            while left and not self._stop.is_set() and not self.error:
                try:
                    what, k, value, _ = results.get(timeout=0.3)
                except queue.Empty:
                    if not any(p.is_alive() for p in procs) and results.empty():
                        self.error = ("the job ended unexpectedly, most often because the computer ran out of memory. "
                                      "Finished parts are kept")
                    continue
                if what == "error":
                    self.error = f"part {k + 1} failed: {value}"
                    break
                left -= 1
                self._samples += value
                self._status = status(self.folder)
        except Exception as e:
            self.error = str(e)
        finally:
            for p in procs:
                if p.pid and p.is_alive():
                    p.terminate()
            for p in procs:
                if p.pid:
                    p.join(5)
            for f in self.folder.glob("writing_*.npz"):
                f.unlink(missing_ok=True)
            awake()
            self._status = status(self.folder)
            self.seconds = time.time() - self._t0
            self.running = False

    def state(self) -> dict:
        s = dict(self._status, running=self.running, error=self.error, processes=self.processes,
                 finished=self._status["done"] == self._status["parts"])
        s["seconds"] = time.time() - self._t0 if self.running else self.seconds
        rate = self._samples / s["seconds"] if self._samples else None
        s["rate"] = rate
        s["left"] = (s["samples"] - s["done_samples"]) / rate if rate and self.running else None
        return s

    def stop(self):
        self._stop.set()
        self._thread.join(15)


def _keep_awake():
    """Keep the computer from going to sleep during a job; returns the function that ends this."""
    if sys.platform == "darwin":
        p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        return p.terminate
    if sys.platform == "win32":
        import ctypes
        set_state = ctypes.windll.kernel32.SetThreadExecutionState      # valid for the calling thread
        set_state(0x80000001)                      # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        return lambda: set_state(0x80000000)
    return lambda: None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m propagon_desktop.jobs", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("run", "status"))
    ap.add_argument("folder")
    ap.add_argument("--processes", type=int)
    a = ap.parse_args(argv)
    if a.command == "status":
        print(json.dumps(status(a.folder), indent=1))
        return 0
    job, shown = Job(a.folder, a.processes), -1
    try:
        while job.running:
            s = job.state()
            if s["done"] != shown:
                shown = s["done"]
                print(f"{s['done']}/{s['parts']} parts, {s['done_samples']}/{s['samples']} samples"
                      + (f", {s['left'] / 60:.0f} min left" if s["left"] else ""), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        job.stop()
        print("stopped; run the same command again to go on")
        return 130
    s = job.state()
    print(s["error"] or f"finished: {s['done_samples']} samples, {s['size'] / 1e6:.1f} MB")
    return 0 if s["finished"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
