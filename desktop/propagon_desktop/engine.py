"""What the window asks the simulator to do: JSON in, JSON out.

These functions only use the public ``propagon`` package and hold no state, so
every number in the app is what ``propagon run setup.toml`` gives for the same
setup file.
"""
from __future__ import annotations

import json
import os
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

import propagon
from propagon import config

SAMPLES = Path(__file__).resolve().parent / "samples"
CHICAGO = SAMPLES / "chicago_south_loop.geojson"
MAP_KEYS = ("geojson", "osm", "mesh")
MAP_TYPES = {".geojson": "geojson", ".json": "geojson", ".osm": "osm", ".xml": "osm", ".obj": "mesh", ".ply": "mesh"}
CREDITS = {
    "osm": "Map data © OpenStreetMap contributors, ODbL.",
    "chicago": "Buildings: Overture Maps Foundation and © OpenStreetMap contributors (ODbL), including Microsoft "
               "Global ML Building Footprints (ODbL) and USGS 3DEP heights.",
}
MAX_DRAWN_LINKS = 400      # paths and profiles sent to the window; every link is in the saved results


def _r(a, n=2):
    """Rounded list of plain floats, with ``None`` for values JSON cannot hold."""
    return [round(float(v), n) if np.isfinite(v) else None for v in np.asarray(a, float).ravel()]


def _finite(o):
    """Replace NaN and infinity by ``None`` in nested results: they are not valid JSON."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


# --------------------------------------------------------------------------- #
# maps
# --------------------------------------------------------------------------- #
def sample_scene() -> dict:
    """The [scene] section of the bundled Chicago map."""
    return {"geojson": str(CHICAGO), "center": [41.8685, -87.6244], "radius_m": 160}


def scene_from_file(path) -> dict:
    """The [scene] section for a map file."""
    kind = MAP_TYPES.get(Path(path).suffix.lower())
    if kind is None:
        raise ValueError(f"cannot read {Path(path).name}: use GeoJSON, OSM, OBJ or PLY")
    if Path(path).suffix.lower() == ".json":       # Overpass answers are JSON too
        with open(path, encoding="utf-8") as f:
            if '"elements"' in f.read(4000):
                kind = "osm"
    return {kind: str(path)}


def scene_info(scene: dict, base: str | None = None) -> dict:
    """Outlines, heights and extent of a [scene] section, for drawing."""
    sc = config._scene({"scene": scene}, base or os.getcwd())
    buildings = []
    for b in sc.buildings:
        f = np.asarray(b.footprint, float)
        buildings.append(dict(x=_r(f[:, 0]), y=_r(f[:, 1]), b=round(b.base, 1), h=round(b.top, 1), walls=str(getattr(b.material, "name", b.material)), roof=str(getattr(b.roof_material or b.material, "name", b.roof_material or b.material))))
    if sc.n_triangles:
        lo, hi = (np.asarray(v, float) for v in sc.bounds())
        extent = [lo[0], hi[0], lo[1], hi[1]]
    else:
        extent = [-200, 200, -200, 200]
    pad = 0.04 * max(extent[1] - extent[0], extent[3] - extent[2])
    mesh = []
    if not buildings and sc.n_triangles:           # a mesh file has no footprints: draw its triangles from above
        T = np.asarray(sc.triangles()[0] if isinstance(sc.triangles(), tuple) else sc.triangles(), float)
        mesh = np.round(T[:: max(1, len(T) // 20000), :, :2], 1).tolist()
    credit = CREDITS["osm"] if "osm" in scene else ""
    if Path(str(scene.get("geojson", ""))).name == CHICAGO.name:
        credit = CREDITS["chicago"]
    return dict(buildings=buildings, mesh=mesh, credit=credit,
                extent=_r([extent[0] - pad, extent[1] + pad, extent[2] - pad, extent[3] + pad], 1))


def download_map(lat: float, lon: float, radius_m: float, folder) -> dict:
    """Download the buildings around a place from OpenStreetMap and keep the file."""
    from propagon.scene import fetch_osm
    lat, lon, radius_m = float(lat), float(lon), float(radius_m)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("latitude must be between -90 and 90 and longitude between -180 and 180")
    if not 20 <= radius_m <= 2000:
        raise ValueError("the radius must be between 20 and 2000 m")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"osm_{lat:.5f}_{lon:.5f}_{radius_m:.0f}m.json"
    try:
        sc = fetch_osm(lat, lon, radius_m, cache=str(path))
    except OSError as e:
        path.unlink(missing_ok=True)
        raise ValueError(f"the map could not be downloaded ({e}). Check the internet connection and try again") from e
    except Exception:
        path.unlink(missing_ok=True)               # never keep a broken answer: it would be reused
        raise
    if not sc.n_buildings:
        path.unlink(missing_ok=True)
        raise ValueError("OpenStreetMap has no buildings there. Try a larger radius")
    return {"osm": str(path)}


# --------------------------------------------------------------------------- #
# setup files
# --------------------------------------------------------------------------- #
def resolve_paths(cfg: dict, base) -> dict:
    """Make map paths absolute, so a run does not depend on the working folder."""
    s = cfg.get("scene") or {}
    for k in MAP_KEYS:
        if k in s and not os.path.isabs(s[k]):
            s[k] = os.path.normpath(os.path.join(str(base), s[k]))
    for t in cfg.get("transmitters") or []:
        if t.get("pattern"):
            t["pattern"] = os.path.normpath(os.path.join(str(base), t["pattern"]))
    return cfg


def antenna_file(path) -> dict:
    """What the window shows of a manufacturer's antenna file."""
    f = propagon.PatternFile.read(path)
    return dict(path=str(path), name=f.name, gain=round(f.gain_dbi, 2), mhz=f.frequency_hz and f.frequency_hz / 1e6,
                width=f.beamwidth_deg(), height=f.beamwidth_deg("vertical"))


def relative_paths(cfg: dict, folder) -> dict:
    """The opposite, for saving: maps beside or below the setup get a relative path,
    so that a folder can be moved or shared."""
    cfg = json.loads(json.dumps(cfg))
    for s, k in [(cfg.get("scene") or {}, k) for k in MAP_KEYS] + [(t, "pattern") for t in cfg.get("transmitters") or []]:
        if k in s and os.path.isabs(s[k]):
            try:
                rel = os.path.relpath(s[k], folder)
            except ValueError:                     # another drive on Windows
                continue
            if not rel.startswith(".."):
                s[k] = Path(rel).as_posix()
    return cfg


def open_setup(path, unpack_to=None) -> dict:
    """Read a setup file, or a zip that holds one next to its map."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        dest = Path(unpack_to) / path.stem
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == "setup.toml"]
            if not names:
                raise ValueError(f"{path.name} has no setup.toml")
            z.extractall(dest)                     # zipfile drops absolute and '..' parts
        path = dest / min(names, key=len)
    cfg = config.validate(config._parse(path.read_text(encoding="utf-8"), path.suffix.lower()))
    return resolve_paths(cfg, path.parent.resolve())


def save_setup(setup: dict, path) -> None:
    """Write a setup as TOML (or JSON when the name ends in .json)."""
    path = Path(path)
    cfg = relative_paths(config.load_config(setup), path.parent.resolve())
    text = json.dumps(cfg, indent=2) if path.suffix.lower() == ".json" else config.to_toml(cfg)
    path.write_text(text, encoding="utf-8")


def toml(setup: dict) -> str:
    """The setup as the text of a TOML file; raises ``ValueError`` when it is not valid."""
    return config.to_toml(config.load_config(setup))


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
def warm_up() -> None:
    """Compile (or load from the cache) the ray-tracing kernels, so that the first run is as fast as the next ones."""
    config.run_config({"simulation": {"model": "coverage", "fc": 3.5e9}, "scene": {"city_grid": {"n_x": 2, "n_y": 2}},
                       "transmitters": [{"position": [0, 0, 10]}],
                       "receivers": {"grid": {"x": [-60, 60, 4], "y": [-60, 60, 4]}}}, write=False)


def run(setup: dict, out_dir, report=None, cores=None) -> dict:
    """Run a setup, write its files to ``out_dir`` and return what the window draws."""
    t0 = time.perf_counter()
    cfg = config.load_config(setup)
    cfg["output"]["dir"] = str(out_dir)
    from .parallel import all_cores
    with warnings.catch_warnings(record=True) as caught, all_cores(report, cores):
        warnings.simplefilter("always")
        res = config.run_config(cfg, base_dir=str(out_dir))
    notes = list(dict.fromkeys(str(w.message) for w in caught
                               if not issubclass(w.category, (DeprecationWarning, RuntimeWarning))))
    out = dict(version=propagon.__version__, seconds=round(time.perf_counter() - t0, 2), notes=notes,
               summary=_finite(res["summary"]), files=[os.path.relpath(f, out_dir) for f in res["files"]])
    rays, links = [], []
    for k, p in enumerate(res.get("paths", [])):
        gain = p.path_gain()
        for i in range(p.n_rx):
            if len(links) >= MAX_DRAWN_LINKS:
                break
            ok = p.valid[i] & (gain[i] > 0)
            g = 10 * np.log10(gain[i, ok])
            d = p.delay[i, ok] * 1e9
            links.append(dict(tx=k, rx=i, delay=_r(d - d.min() if d.size else d), power=_r(g)))
            paths = []
            for j in np.nonzero(ok)[0]:
                mid = p.points[i, j]
                mid = mid[np.isfinite(mid[:, 0])]
                pts = np.vstack([p.tx[None], mid, p.rx[i][None]])
                if p.kind[i, j] in (0, 1, 2, 3) or len(mid):
                    paths.append(dict(kind=int(p.kind[i, j]), pts=np.round(pts, 1).tolist()))
            rays.append(paths)
    n_rx = res["summary"]["n_rx"]
    for k, c in enumerate(res.get("channels") or []):
        if len(links) >= MAX_DRAWN_LINKS:
            break
        P = np.abs(c.coeff[0, 0, 0]) ** 2
        d = c.delays[0] * 1e9
        links.append(dict(tx=k // n_rx, rx=k % n_rx, delay=_r(d - d.min()),
                          power=_r(10 * np.log10(np.maximum(P, 1e-30)))))
    out["links"], out["rays"] = links, rays
    cov = res.get("coverage")
    if cov is not None:
        ny, nx = cov.best_rx_dbm.shape
        layer = lambda a: [_r(row, 1) for row in np.asarray(a, float)]          # noqa: E731
        ds = np.where(cov.best_server >= 0, cov.serving("delay_spread") * 1e9, np.nan)
        out["coverage"] = dict(servers=[s.name for s in cov.sites], x=_r(cov.x, 1), y=_r(cov.y, 1), nx=nx, ny=ny,
                               layers=dict(power=layer(cov.best_rx_dbm), sinr=layer(cov.sinr_db),
                                           server=layer(np.where(cov.best_server < 0, np.nan, cov.best_server)),
                                           delay_spread=layer(ds)))
        more = _maps(cfg, cov, out_dir)
        out["files"] += more
        if more:
            out["notes"].append("Save results also writes coverage.kmz, which Google Earth opens, and GeoTIFFs for mapping software.")
    out["kpis"], out["charts"] = _kpis(out["summary"]), _charts(out["summary"], out.get("coverage"))
    return out


def _maps(cfg, cov, out_dir) -> list:
    """The coverage map as files for Google Earth and GIS programs, when the scene has a place on Earth."""
    from .geo import export
    scene = cfg.get("scene") or {}
    if not any(k in scene for k in ("geojson", "osm")):
        return []
    origin = config._scene(cfg, str(out_dir)).origin
    chicago = Path(str(scene.get("geojson", ""))).name == CHICAGO.name
    return export(out_dir, cov, cfg["transmitters"], origin, CREDITS["chicago"] if chicago else CREDITS["osm"] if "osm" in scene else "") if origin else []


def _gain(link):
    return link["gain_db"] if link.get("gain_db") is not None else -link["loss_db"] if link.get("loss_db") is not None else None


def _kpis(s) -> list:
    show = lambda v, unit, n=1: "none" if v is None else f"{v:.{n}f} {unit}".replace("-", "\u2212")          # noqa: E731
    c = s.get("coverage")
    if c:
        return [["area above \u2212100 dBm", f"{100 * c['coverage_rx']:.0f} %"],
                ["median received power", show(c["median_rx_dbm"], "dBm")], ["median SINR", show(c["median_sinr_db"], "dB")],
                ["median delay spread", show(c.get("median_delay_spread_ns"), "ns", 0)], ["outdoor points", f"{int(c['points']):,}"]]
    L = s["links"]
    g = sorted(v for v in map(_gain, L) if v is not None)
    return [["link" if len(L) == 1 else "links", f"{len(L):,}"],
            ["in line of sight", str(sum(bool(q["los"]) if q.get("los") is not None else q.get("state") == "LOS" for q in L))],
            ["median path gain", show(g[len(g) // 2], "dB") if g else "none"], ["paths", f"{sum(q['n_paths'] for q in L):,}"]]


def _charts(s, cover) -> list:
    """The distribution over a coverage map or over many links; a bar per link when there are few."""
    from .studies import bars, cdf
    if cover:
        flat = lambda k: [v for row in cover["layers"][k] for v in row if v is not None]        # noqa: E731
        return [cdf(t, x, [("Outdoor points", flat(k))]) for t, x, k in
                (("Received power", "Received power (dBm)", "power"), ("Signal quality", "SINR (dB)", "sinr"),
                 ("Delay spread", "Delay spread (ns)", "delay_spread")) if flat(k)]
    L, n = s["links"], s["n_rx"]
    gain, ds = [_gain(q) for q in L], [q["delay_spread_ns"] if q["n_paths"] else None for q in L]
    if not any(v is not None for v in gain):
        return []
    if len(L) > 24:
        full = lambda a: [v for v in a if v is not None]                                        # noqa: E731
        return [cdf("Path gain", "Path gain (dB)", [("Links", full(gain))]), cdf("Delay spread", "Delay spread (ns)", [("Links", full(ds))])]
    nan = lambda a: [np.nan if v is None else v for v in a]                                      # noqa: E731
    names, tx = [f"RX{i + 1}" for i in range(n)], range(len(L) // n)
    per = lambda a: [(f"TX{k + 1}", nan(a[k * n:(k + 1) * n])) for k in tx]                      # noqa: E731
    return [bars("Path loss", "Path loss (dB)", names, per([None if v is None else -v for v in gain])),
            bars("Delay spread", "Delay spread (ns)", names, per(ds))]
