"""The city library: 100 ray-traced cities, downloaded one by one and used offline.

The files are those of ``propagon.atlas`` (GitHub release ``atlas-1``, also on
Zenodo, DOI 10.5281/zenodo.25509358) in the folder that the Python package uses
too, so ``atlas.load("atlas-1/chicago-loop")`` finds what the app downloaded.
"""
from __future__ import annotations

import json
import shutil
import threading
import traceback
from pathlib import Path

from . import system

DOI = "10.5281/zenodo.25509358"
STARTER = ("chicago-loop", "new-york-lower-manhattan", "rome-centro", "vienna-innere-stadt", "tokyo-marunouchi", "seoul-gangnam",
           "sydney-cbd", "tunis-centre", "quito-la-mariscal")
ARRAYS = {"1x1": (1, 1), "1x2": (1, 2), "2x2": (2, 2), "4x4": (4, 4), "4x8": (4, 8), "8x8": (8, 8), "8x16": (8, 16)}


def _index() -> dict:
    """The 100 cities of library 1. The index of the package also has the other libraries, which this app does not offer."""
    from propagon import atlas
    return dict(atlas.library_index()["by_library"]["atlas-1"])


def _file(entry) -> Path:
    from propagon.atlas import library
    return library.cache_dir() / entry["file"]


def _have(entry) -> bool:
    f = _file(entry)
    return f.exists() and f.stat().st_size == entry["bytes"]


class Library:
    """What is on this computer, and one download after another in the background."""

    def __init__(self, folder=None):
        self._state = Path(folder or system.cache_dir()) / "library.json"
        self._choice = self._state.with_name("library-choice.txt")      # written by the Windows installer
        self._lock = threading.RLock()
        self._thread, self._stop = None, False
        self._now, self._error = None, None
        self._queue, self.asked = [], False
        try:
            s = json.loads(self._state.read_text(encoding="utf-8"))
            self._queue, self.asked = [n for n in s["queue"] if n in _index()], bool(s["asked"])
        except (OSError, ValueError, KeyError):
            pass

    def _save(self):
        try:
            self._state.parent.mkdir(parents=True, exist_ok=True)
            self._state.write_text(json.dumps(dict(asked=self.asked, queue=self._queue)), encoding="utf-8")
        except OSError:
            traceback.print_exc()

    def start(self):
        """Take the choice made in the installer, and go on with downloads that were not finished."""
        try:
            choice = self._choice.read_text(encoding="utf-8").strip()
            self._choice.unlink()
        except OSError:
            choice = None
        if choice:
            self.choose(choice)
        elif self._queue:
            self.get([])

    def choose(self, what: str):
        """``"none"``, ``"starter"`` or ``"all"``: the answer to the question of the first start."""
        self.asked = True
        self._save()
        if what in ("starter", "all"):
            self.get(list(STARTER) if what == "starter" else list(_index()))
        return self.state()

    def cities(self) -> dict:
        idx = _index()
        rows = [dict(name=n, city=e["city"], country=e["country"], continent=e["continent"], environment=e["environment"].replace("-", " "),
                     users=e["rx_sets"]["grid"], buildings=e["n_buildings"], bytes=e["bytes"], los=round(100 * e["los_share"]["3.5GHz"]),
                     carriers=e["carriers_ghz"], sites=e["tx_sets"]["bs"]) for n, e in idx.items()]
        return dict(cities=rows, total=sum(e["bytes"] for e in idx.values()), starter=[n for n in STARTER if n in idx], starter_bytes=sum(idx[n]["bytes"] for n in STARTER if n in idx),
                    doi=DOI, **self.state())

    def state(self) -> dict:
        with self._lock:
            now, idx = self._now, _index()
            have = [n for n, e in idx.items() if _have(e)]
            left = sum(idx[n]["bytes"] for n in self._queue) - (now["done"] if now else 0)
            return dict(have=have, queue=list(self._queue), now=dict(now) if now else None, left=max(0, left), error=self._error, asked=self.asked,
                        first=not self.asked and not have and not self._queue, folder=str(_file(next(iter(idx.values()))).parent))

    def get(self, names) -> dict:
        idx = _index()
        with self._lock:
            new = [n for n in names if n in idx and n not in self._queue and not _have(idx[n])]
            need = sum(idx[n]["bytes"] for n in self._queue + new)
            free = shutil.disk_usage(_file(next(iter(idx.values()))).parent).free
            if new and need > free - 1e9:
                raise ValueError(f"this needs {need / 1e9:.1f} GB and the disk has {free / 1e9:.1f} GB free")
            self._queue += new
            self.asked, self._error, self._stop = True, None, False
            self._save()
            if self._queue and not (self._thread and self._thread.is_alive()):
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
        return self.state()

    def _work(self):
        from propagon import atlas

        class Cancelled(Exception):
            pass
        while True:
            with self._lock:
                if self._stop or not self._queue:
                    self._now, self._thread = None, None
                    return
                name = self._queue[0]
                self._now = dict(name=name, done=0, total=_index()[name]["bytes"])

            def progress(done, total, name=name):
                self._now = dict(name=name, done=done, total=total)
                if self._stop or self._queue[:1] != [name]:
                    raise Cancelled                # the part that is there is used next time
            try:
                atlas.download(name, progress=progress, library="atlas-1")      # the files of the cities shown
            except Cancelled:
                continue
            except Exception as e:
                traceback.print_exc()
                with self._lock:                   # keep the queue: Download again goes on from here
                    self._error = f"The download stopped: {e}. Finished cities are kept."
                    self._now, self._thread = None, None
                    return
            with self._lock:
                if name in self._queue:
                    self._queue.remove(name)
                self._save()

    def cancel(self) -> dict:
        with self._lock:
            self._stop, self._queue, self._error = True, [], None
            self._save()
        return self.state()

    def pause(self):
        """At the end of the app: the queue stays for the next start."""
        self._stop = True

    def remove(self, name) -> dict:
        e = _index()[name]
        with self._lock:
            if name in self._queue:
                self._queue.remove(name)
                self._save()
            _file(e).unlink(missing_ok=True)
            _file(e).with_suffix(".pgs.part").unlink(missing_ok=True)
        return self.state()


# --------------------------------------------------------------------------- #
# in the simulation process
# --------------------------------------------------------------------------- #
_OPEN = {}


def _load(name):
    from propagon import atlas
    if name not in _OPEN:
        _OPEN.clear()
        _OPEN[name] = atlas.load(str(_file(_index()[name])))
    return _OPEN[name]


def view(name, carrier=None, site=-1, report=None) -> dict:
    """The gain map and the statistics of a downloaded city, drawn like a study."""
    import numpy as np

    from propagon import atlas

    from .studies import cdf, fmt, heat, table
    from .studies.system import _outlines
    e, sc = _index()[name], _load(name)
    fc = float(carrier or 28.0)
    ds = atlas.generate(sc, dict(scenario=dict(tx_set="bs", rx_set="grid", carrier=fc * 1e9), output=dict(kind="paths")))
    st, g, gain = ds.stats(), ds.grid, np.where(np.isfinite(ds.gain_db), ds.gain_db, np.nan)
    tx = None if int(site) < 0 else int(site)
    m = heat("Path gain" + (" of the best base station" if tx is None else f" of base station {tx + 1}"), "East (m)", "North (m)", ds.gain_map(tx), g["x"], g["y"], "dB",
             [("Base stations", ds.tx_positions[:, 0], ds.tx_positions[:, 1])])
    x, y = _outlines([b.footprint for b in sc.scene().buildings])
    m["outline"] = dict(x=[None if v != v else round(float(v), 1) for v in x], y=[None if v != v else round(float(v), 1) for v in y])
    med = lambda v, u: "–" if v is None else f"{fmt(v)} {u}"                           # noqa: E731
    kinds = st["paths_by_kind"]
    return dict(title=f"{e['city']}, {e['country']}", carriers=[c / 1e9 for c in sc.carriers], sites=len(ds.tx_positions), attribution=sc.meta.get("attribution", []),
                kpis=[["Users in line of sight", f"{100 * st['los_share']:.0f} %"], ["Median path gain", med(st["path_gain_db"]["median"], "dB")], ["Median delay spread", med(st["delay_spread_ns"]["median"], "ns")], ["Paths", f"{sum(kinds.values()):,}"]],
                charts=[m, cdf("Path gain of each base station", "dB", [(f"Base station {i + 1}", row) for i, row in enumerate(gain)])],
                tables=[table("Paths by kind", ["Kind", "Paths", "Share (%)"], [[k, v, 100 * v / max(1, sum(kinds.values()))] for k, v in kinds.items()])],
                notes=[f"{e['n_buildings']} buildings and {e['rx_sets']['grid']:,} users, traced with reflections, diffraction and scattering."])


def dataset(name, folder, spec, report=None) -> dict:
    """Channels of a city, one file per base station, in ``folder``."""
    import numpy as np

    from propagon import atlas

    from .studies.pool import memory_gb
    sc = _load(name)
    (tr, tc), (rr, rc) = ARRAYS[spec["tx"]], ARRAYS[spec["rx"]]
    pol, kind = spec["polarization"], spec["output"]
    subcarriers, spacing, users = int(spec["subcarriers"]), float(spec["spacing"]) * 1e3, int(spec["users"])
    if not 1 <= subcarriers <= 4096 or spacing <= 0 or users < 0:
        raise ValueError("the numbers of subcarriers and users and the spacing must be positive")
    ports, n = 2 if pol == "X" else 1, len(sc.rx_sets["grid"])
    pick = "all" if not users or users >= n else np.sort(np.random.default_rng(int(spec.get("seed", 1))).choice(n, users, False)).tolist()
    n = n if pick == "all" else len(pick)
    size = 0 if kind == "paths" else n * tr * tc * rr * rc * ports ** 2 * (subcarriers if kind == "ofdm" else 32)
    if size * 8 > 0.25e9 * memory_gb():
        raise ValueError(f"this makes {8 * size / 1e9:.1f} GB per base station, too much for this computer. Use fewer users, antennas or subcarriers")
    out, files, shape = Path(folder), [], None
    out.mkdir(parents=True, exist_ok=True)
    sites = len(sc.tx_sets["bs"])
    for i in range(sites):
        if report:
            report(i / sites, f"Base station {i + 1} of {sites}")
        ds = atlas.generate(sc, dict(scenario=dict(tx_set="bs", rx_set="grid", carrier=float(spec["carrier"]) * 1e9, tx_index=[i], rx_index=pick),
                                     tx_array=dict(rows=tr, cols=tc, polarization=pol, element="3gpp", orientation="toward_center"), rx_array=dict(rows=rr, cols=rc, polarization=pol, element="omni"),
                                     ofdm=dict(subcarriers=subcarriers, spacing=spacing), output=dict(kind=kind)), max_elements=max(20_000_000, size + 1))
        files.append(ds.save(out / f"base_station_{i + 1}.npz"))
        shape = None if ds.H is None else list(ds.H.shape)
    (out / "read_me.txt").write_text(
        f"Channels of {name} from the Propagon Atlas (DOI {DOI}).\nSettings: {json.dumps(spec)}\n\n"
        "import numpy as np\nd = np.load('base_station_1.npz')\nprint({k: d[k].shape for k in d.files if k != '_meta'})\n\n"
        "H has the axes base station, user, user ports, base station ports, subcarriers. Without H the file holds the paths.\n"
        + "\n".join(str(a) for a in sc.meta.get("attribution", [])) + "\n", encoding="utf-8")
    return dict(folder=str(out), files=len(files), shape=shape, users=n, bytes=sum(Path(f).stat().st_size for f in files))


def as_setup(name, folder, report=None) -> dict:
    """The buildings and base stations of a city as a setup of the Channel workspace."""
    import numpy as np

    from propagon.scene import latlon_from_enu
    sc, e = _load(name), _index()[name]
    origin, out = sc.meta["origin"], []
    for b in sc.scene().buildings:
        f = np.asarray(b.footprint, float)
        lat, lon = latlon_from_enu(f[:, 0], f[:, 1], origin)
        ring = [[round(float(o), 8), round(float(a), 8)] for a, o in zip(np.atleast_1d(lat), np.atleast_1d(lon))]
        out.append(dict(type="Feature", properties=dict(height=round(b.top - max(0.0, b.base), 2)), geometry=dict(type="Polygon", coordinates=[ring + ring[:1]])))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.geojson"
    path.write_text(json.dumps(dict(type="FeatureCollection", attribution=sc.meta.get("attribution", []), features=out)), encoding="utf-8")
    tx = [[round(float(v), 1) for v in p] for p in sc.tx_sets["bs"].positions]
    r = np.asarray(sc.rx_sets["grid"].positions)
    los = r[np.argsort(np.linalg.norm(r[:, :2] - np.array(tx[0][:2]), axis=1))][[len(r) // 40, len(r) // 12, len(r) // 5]]
    return dict(scene=dict(geojson=str(path), center=list(origin), radius_m=float(sc.meta["radius_m"]) + 60), transmitters=[dict(position=p) for p in tx],
                receivers=[[round(float(v), 1) for v in p[:2]] + [1.5] for p in los], city=e["city"])
