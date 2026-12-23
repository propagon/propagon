"""Functions behind the Propagon phone app.

Each one takes and returns plain JSON types and calls the public ``propagon``
package, which runs unchanged inside the app (Python compiled to WebAssembly).
The module also runs on normal Python, which is how ``tests/`` compares the
phone's numbers with the desktop's.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import shutil
import tempfile
import time
import warnings
import zipfile

import numpy as np

import propagon as pg
from propagon import config as pc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PROPAGON_MOBILE_DATA", os.path.join(HERE, "data"))
WORK = os.path.join(tempfile.gettempdir(), "propagon-mobile")
CHICAGO = (41.8685, -87.6244)          # 1130 S Michigan Ave, where JuliaSpace was born
MAP_FILE = "map.json"                  # downloaded OpenStreetMap buildings, next to setup.toml

BUILTIN = {
    "city": dict(name="City grid", scene={"city_grid": {"n_x": 3, "n_y": 3, "block": 60, "street": 20}},
                 tx=[40, -40], rx=[[40, 80], [0, -40], [-40, 40]], credit=""),
    "chicago": dict(name="Chicago, South Loop",
                    scene={"geojson": "chicago_1130_s_michigan.geojson", "center": list(CHICAGO), "radius_m": 150},
                    tx=[12, -20], rx=[[40, 60], [60, 40], [40, -60]], credit="overture"),
}
MAX_PATHS_DRAWN = 40
MAX_PATHS_WALK = 12                    # for each of the many points along a walk


def _r(x, nd=2):
    """Rounded list; gaps (NaN, inf) become null."""
    return [round(float(v), nd) if math.isfinite(v) else None for v in np.asarray(x, float).ravel()]


def _num(x, nd=1):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def info() -> dict:
    return dict(version=pg.__version__, numpy=np.__version__)


# --------------------------------------------------------------------------- #
# data rate
# --------------------------------------------------------------------------- #
_PRB, _SCS = 273, 30e3                 # the 100 MHz carrier that the rate table is made for
_RATE = None


def rate_table() -> dict:
    """Data rate (Mbit/s) of one 5G user against SINR: 273 resource blocks at 30 kHz, one layer and
    the MCS that suits the SINR, from the block error curves of Propagon Link."""
    from propagon.link.abstraction import system_abstraction
    ab = system_abstraction(table=2)
    x = np.arange(-12.0, 40.5, 0.5)
    y = np.zeros(len(x))
    for m in ab.mcs:
        tb = ab.tbs(m.index, _PRB)
        if tb:
            ok = 1 - np.asarray(ab.bler(10 ** (x / 10), m.index, tb, ab.n_re(_PRB)), float)
            y = np.maximum(y, np.where(ok >= 0.5, ok, 0) * tb / 0.5e-3)
    return dict(sinr=_r(x, 1), mbps=_r(y / 1e6, 3))


def _mbps(sinr_db, bandwidth: float) -> np.ndarray:
    """Data rate with the whole carrier for one user; the build ships the table with the app."""
    global _RATE
    if _RATE is None:
        fn = os.path.join(DATA, "rate.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                _RATE = json.load(f)
        else:
            _RATE = rate_table()
    s = np.asarray(sinr_db, float)
    n = max(1, int(bandwidth * 0.9 // (12 * _SCS)))
    return np.interp(np.where(np.isfinite(s), s, -99.0), _RATE["sinr"], _RATE["mbps"], left=0.0) * n / _PRB


def _users(links: list, cfg: dict) -> list:
    """What each receiver gets: its strongest antenna, with all the others sending at the same time."""
    from propagon.coverage import noise_dbm
    bw = float(cfg["simulation"]["bandwidth"])
    power = [float(t.get("power_dbm", 30.0)) for t in cfg["transmitters"]]
    level = np.full((len(power), 1 + max(q["rx"] for q in links)), -np.inf)
    for q in links:
        if q["gain_db"] is not None:
            level[q["tx"], q["rx"]] = q["gain_db"] + power[q["tx"]]
    lin = 10 ** (level / 10)
    best = np.argmax(level, axis=0)
    top = lin.max(0)
    with np.errstate(divide="ignore"):
        sinr = 10 * np.log10(top / (lin.sum(0) - top + 10 ** (noise_dbm(bw) / 10)))
    rate = _mbps(sinr, bw)
    return [dict(tx=int(best[i]), dbm=_num(level[best[i], i]), sinr_db=_num(sinr[i]), mbps=_num(rate[i]))
            for i in range(level.shape[1])]


# --------------------------------------------------------------------------- #
# maps
# --------------------------------------------------------------------------- #
def _base_for(scene: dict, osm_text: str | None) -> str:
    """Folder that the map file of ``scene`` is relative to."""
    if "osm" in scene:
        os.makedirs(WORK, exist_ok=True)
        fn = os.path.join(WORK, os.path.basename(scene["osm"]))
        if osm_text is None:
            raise ValueError("this setup needs its map file; open the .zip that was shared, not only setup.toml")
        with open(fn, "w", encoding="utf-8") as f:
            f.write(osm_text)
        return WORK
    return DATA


def _describe(scene: dict, base: str) -> tuple:
    sc = pc._scene({"scene": scene}, base)
    lo, hi = sc.bounds()
    return dict(scene=scene,
                buildings=[dict(x=_r(b.footprint[:, 0], 1), y=_r(b.footprint[:, 1], 1), h=round(float(b.top), 1),
                                n=b.name or "") for b in sc.buildings],
                extent=[round(float(v), 1) for v in (lo[0] - 15, hi[0] + 15, lo[1] - 15, hi[1] + 15)],
                origin=None if sc.origin is None else [float(sc.origin[0]), float(sc.origin[1])]), sc


def load_builtin(key: str) -> dict:
    """One of the maps that ship inside the app."""
    m = BUILTIN[key]
    out, _ = _describe(m["scene"], DATA)
    credit = pg.scene.ATTRIBUTION[m["credit"]] if m["credit"] else ""
    return dict(out, key=key, name=m["name"], tx=m["tx"], rx=m["rx"], credit=credit)


def overpass_query(lat: float, lon: float, radius_m: float) -> dict:
    """The OpenStreetMap request for the buildings around a point."""
    return dict(query=pg.scene.overpass_query(float(lat), float(lon), float(radius_m)))


def _free_spot(sc, xy, r_max=120.0):
    """The point closest to ``xy`` that is outside every building."""
    xy = np.asarray(xy, float)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = np.arange(0.0, r_max, 3.0)
    P = np.array([[xy[0] + q * np.cos(t), xy[1] + q * np.sin(t)] for q in r for t in (a if q else a[:1])])
    out = sc.inside(np.c_[P, np.full(len(P), 1.5)]) < 0
    p = P[np.argmax(out)] if out.any() else xy
    return [round(float(p[0]), 1), round(float(p[1]), 1)]


def load_osm(text: str, lat: float, lon: float, name: str = "Around me") -> dict:
    """Buildings downloaded from OpenStreetMap, with a first layout around the user."""
    scene = {"osm": MAP_FILE}
    out, sc = _describe(scene, _base_for(scene, text))
    x, y = pg.scene.enu_from_latlon(np.array([lat]), np.array([lon]), sc.origin)
    me = [float(x[0]), float(y[0])]
    tx = _free_spot(sc, me)
    rx = [_free_spot(sc, [me[0] + d * np.cos(t), me[1] + d * np.sin(t)]) for d, t in ((45, 0.4), (70, 2.4), (90, 4.6))]
    return dict(out, key="osm", name=name, me=[round(v, 1) for v in me], tx=tx, rx=rx,
                credit=pg.scene.ATTRIBUTION["osm"])


def load_scene(scene: dict, osm_text: str | None = None) -> dict:
    """The map of a setup that was opened from a file."""
    for key, m in BUILTIN.items():
        if m["scene"] == scene:
            return load_builtin(key)
    if "geojson" in scene and not os.path.exists(os.path.join(DATA, scene["geojson"])):
        raise ValueError(f"the map file {scene['geojson']} is not part of the app")
    out, _ = _describe(scene, _base_for(scene, osm_text))
    credit = pg.scene.ATTRIBUTION["osm"] if "osm" in scene else ""
    return dict(out, key="osm" if "osm" in scene else "custom", name="Opened map", tx=None, rx=None, credit=credit)


# --------------------------------------------------------------------------- #
# setups and runs
# --------------------------------------------------------------------------- #
def setup_toml(setup: dict) -> dict:
    """The setup as the TOML file that ``propagon run`` reads."""
    return dict(toml=pc.to_toml(pc.load_config(setup)))


def open_file(name: str, data: str) -> dict:
    """Read a shared file (base64): ``setup.toml``/``.json``, or the results ``.zip``."""
    raw = base64.b64decode(data)
    osm = None
    ext = os.path.splitext(name)[1].lower()
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = {os.path.basename(n): n for n in z.namelist()}
            if "setup.toml" not in names:
                raise ValueError("no setup.toml in this zip file")
            text, ext = z.read(names["setup.toml"]).decode("utf-8"), ".toml"
            if MAP_FILE in names:
                osm = z.read(names[MAP_FILE]).decode("utf-8")
    else:
        text = raw.decode("utf-8")
    cfg = pc.validate(pc._parse(text, ext))
    if "scene" in cfg:
        load_scene(cfg["scene"], osm)          # fail here if the map is missing
    return dict(setup=cfg, osm=osm)


def run(setup: dict, osm_text: str | None = None, live: bool = False) -> dict:
    """Run a setup. Returns the links with their paths for the map, or the
    coverage map, plus the result files as a zip (base64). ``live`` leaves the files
    out: it follows a finger that drags a marker."""
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    cfg = pc.load_config(json.loads(json.dumps(setup)))
    out = os.path.join(WORK, "out")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    folder = cfg["output"]["dir"]
    cfg["output"]["dir"] = out
    if live:
        cfg["output"]["formats"] = []
    base = _base_for(cfg.get("scene", {}), osm_text)
    res = pc.run_config(cfg, base_dir=base)
    ms = round(1e3 * (time.perf_counter() - t0))
    cfg["output"]["dir"] = folder              # the shared setup keeps the user's folder name
    toml = pc.to_toml(cfg)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("setup.toml", toml)
        for f in [] if live else res["files"]:
            rel = os.path.relpath(f, out).replace(os.sep, "/")
            if rel != "setup.toml":
                z.write(f, "results/" + rel)
        if osm_text is not None and "osm" in cfg.get("scene", {}):
            z.writestr(os.path.basename(cfg["scene"]["osm"]), osm_text)
        elif "geojson" in cfg.get("scene", {}):
            z.write(os.path.join(base, cfg["scene"]["geojson"]), cfg["scene"]["geojson"])
    r = dict(version=pg.__version__, ms=ms, model=cfg["simulation"]["model"], toml=toml,
             zip=base64.b64encode(buf.getvalue()).decode(), links=[], coverage=None)

    from propagon.raytrace import KIND_NAMES
    for k, p in enumerate(res.get("paths", [])):
        gain, ds, los = p.gain_db(), p.delay_spread(), p.los()
        for i in range(p.n_rx):
            g = p.path_gain()[i]
            idx = np.nonzero(p.valid[i] & (g > 0))[0]
            # strongest first; mirror-image paths tie, so their points decide (same order on every device)
            idx = np.array(sorted(idx, key=lambda j: (round(-10 * math.log10(g[j]), 3), round(p.delay[i, j] * 1e9, 3),
                                                      np.nan_to_num(p.points[i, j]).round(2).ravel().tolist())), int)
            first = p.delay[i, idx].min() if len(idx) else 0.0
            rays = []
            for j in idx[:MAX_PATHS_WALK if p.n_rx > 20 else MAX_PATHS_DRAWN]:
                pts = [p.tx.tolist()] + [q.tolist() for q in p.points[i, j] if np.all(np.isfinite(q))] + [p.rx[i].tolist()]
                kind = int(p.kind[i, j])
                rays.append(dict(kind=KIND_NAMES.get(kind, "cluster"),
                                 pts=[[round(c, 1) for c in q] for q in pts],
                                 ns=round(float(p.delay[i, j] - first) * 1e9, 2),
                                 db=round(float(10 * np.log10(g[j])), 2)))
            r["links"].append(dict(tx=k, rx=i, gain_db=_num(gain[i]), los=bool(los[i]), n_paths=int(len(idx)),
                                   ds_ns=_num(ds[i] * 1e9) if len(idx) else None,
                                   first_ns=round(float(first) * 1e9, 1), rays=rays))
    n_rx = len((cfg["receivers"].get("positions") or []))
    for k, c in enumerate(res.get("channels") or []):
        pw = c.path_powers(0)
        d = c.delays[0]
        idx = np.argsort(-pw)
        idx = idx[pw[idx] > 0]
        first = float(d[idx].min())
        mean = float(np.sum(pw * d) / np.sum(pw))
        r["links"].append(dict(tx=k // max(n_rx, 1), rx=k % max(n_rx, 1), gain_db=_num(10 * np.log10(pw.sum())),
                               los=bool(c.los), n_paths=int(len(idx)),
                               ds_ns=_num(math.sqrt(max(np.sum(pw * (d - mean) ** 2) / np.sum(pw), 0)) * 1e9),
                               first_ns=round(first * 1e9, 1),
                               rays=[dict(kind="cluster", pts=[], ns=round(float(d[j] - first) * 1e9, 2),
                                          db=round(float(10 * np.log10(pw[j])), 2)) for j in idx[:MAX_PATHS_DRAWN]]))
    if r["links"]:
        r["users"] = _users(r["links"], cfg)
    cov = res.get("coverage")
    if cov is not None:
        rate = np.where(cov.indoor, np.nan, _mbps(cov.sinr_db, cov.bandwidth))
        z = cov.best_rx_dbm
        s = res["summary"]["coverage"]
        ok = np.isfinite(z)
        r["coverage"] = dict(x=_r(cov.x, 1), y=_r(cov.y, 1), z=[_r(row, 1) for row in z],
                             indoor=[[bool(v) for v in row] for row in cov.indoor],
                             mbps=[_r(row, 1) for row in rate], server=cov.best_server.tolist(),
                             median_mbps=_num(np.nanmedian(rate)) if (~cov.indoor).any() else None,
                             share=[_num(100 * np.sum(cov.best_server == k) / max(np.sum(~cov.indoor), 1), 0)
                                    for k in range(cov.n_sites)],
                             median_dbm=_num(np.median(z[ok])) if ok.any() else None,
                             noise_dbm=_num(cov.noise_dbm), above_100=_num(100 * s["coverage_rx"], 0))
    return r


def best_spot(setup: dict, move: int = 0, osm_text: str | None = None) -> dict:
    """The place for antenna ``move`` that gives the streets the highest mean data rate while the other
    antennas stay where they are: above every roof of 10 m or more, or on a mast in the street."""
    from propagon import coverage as pv
    warnings.simplefilter("ignore")
    cfg = pc.load_config(json.loads(json.dumps(setup)))
    sc = pc._scene(cfg, _base_for(cfg["scene"], osm_text))
    sim, tx = cfg["simulation"], cfg["transmitters"]
    lo, hi = sc.bounds()
    side = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    x, y = (np.linspace(lo[k] - 10, hi[k] + 10, max(8, round(18 * float(hi[k] - lo[k]) / side))) for k in (0, 1))
    power = float(tx[move].get("power_dbm", 30.0))
    street = float(min(tx[move]["position"][2], 10.0))
    spots = np.vstack([pv.roof_candidates(sc, max_sites=16),
                       pv.grid_candidates(x[1:-1], y[1:-1], street, scene=sc, spacing=max(side / 7, 15.0))[:36]])
    others = [pv.Site(np.asarray(t["position"], float), power_dbm=float(t.get("power_dbm", 30.0)))
              for i, t in enumerate(tx) if i != move]
    now = pv.Site(np.asarray(tx[move]["position"], float), power_dbm=power)
    sites = others + [now] + [pv.Site(p, power_dbm=power) for p in spots]
    n, ray, args = len(others), dict(cfg.get("raytrace", {})), dict(fc=sim["fc"], scene=sc, bandwidth=sim["bandwidth"], seed=int(sim["seed"]))

    def scores(which, x, y, **kw):
        cm = pv.coverage_map(others + [sites[i] for i in which], x, y, **args, **kw)
        ok = ~cm.indoor
        return np.array([np.mean(_mbps(cm.subset([*range(n), n + j]).sinr_db[ok], sim["bandwidth"])) for j in range(len(which))])
    # all places by the direct path, the better ones with single reflections, the best as the map will be computed
    pool = np.arange(n + 1, len(sites))
    for keep, kw in ((12, dict(max_depth=0, diffraction=False)), (3, dict(max_depth=1, diffraction=False))):
        if len(pool) > keep:
            pool = pool[np.argsort(-np.round(scores(pool, x, y, **{**ray, **kw}), 6), kind="stable")[:keep]]
    last = [n, *pool.tolist()]
    score = scores(last, x, y, **ray)
    k = int(np.argmax(np.round(score, 6)))
    if score[k] < 1.02 * score[0]:              # not worth moving for
        k = 0
    p = sites[last[k]].position
    b = int(sc.inside(np.array([[p[0], p[1], 1.0]]))[0])
    return dict(position=_r(p, 1), roof=sc.buildings[b].name or "" if b >= 0 else None, stay=k == 0,
                tried=len(spots), mbps=_num(score[k]), before=_num(score[0]))


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def lab_pathloss(scenario="UMa", fc_ghz=3.5) -> dict:
    """TR 38.901 path loss against distance."""
    sc = pg.get_scenario(scenario)
    fc, h_bs, h_ut = float(fc_ghz), sc.h_bs_default, 1.5
    far = 150.0 if sc.indoor else 5000.0 if sc.name in ("RMa", "SMa") else 1000.0
    d = np.geomspace(1.0 if sc.indoor else 10.0, far, 90)
    d3 = np.hypot(d, h_bs - h_ut)
    los, _ = sc.pathloss(d, d3, h_bs, h_ut, fc, True)
    nlos, _ = sc.pathloss(d, d3, h_bs, h_ut, fc, False)
    p = sc.los_probability(d, h_ut)
    fs = 20 * np.log10(4 * np.pi * d3 * fc * 1e9 / pg.SPEED_OF_LIGHT)
    at = 50.0 if sc.indoor else 200.0
    k = int(np.argmin(np.abs(d - at)))
    return dict(kpis=[[f"{los[k]:.0f} dB", f"loss at {d[k]:.0f} m, in sight"], [f"{nlos[k]:.0f} dB", f"loss at {d[k]:.0f} m, blocked"],
                      [f"{100 * p[k]:.0f} %", f"chance of line of sight at {d[k]:.0f} m"]],
                charts=[dict(type="line", title="Path loss", x_label="Distance (m)", y_label="Loss (dB)", x_log=True,
                             series=[dict(name="Line of sight", x=_r(d, 1), y=_r(los)), dict(name="Blocked", x=_r(d, 1), y=_r(nlos)),
                                     dict(name="Free space", x=_r(d, 1), y=_r(fs), dash=True)]),
                        dict(type="line", title="Chance of line of sight", x_label="Distance (m)", y_label="Probability (%)", x_log=True,
                             y_range=[0, 100], series=[dict(name="Line of sight", x=_r(d, 1), y=_r(100 * p, 1))])])


def lab_drive(scenario="UMa", fc_ghz=3.5, speed_kmh=30, seed=1) -> dict:
    """Small-scale fading of a user who moves two metres."""
    sc = pg.get_scenario(scenario)
    fc, v, dist = float(fc_ghz) * 1e9, float(speed_kmh) / 3.6, 2.0
    lam = pg.wavelength(fc)
    sim = pg.Simulation(sc, fc=fc, seed=int(seed))
    bs = pg.Transmitter([0, 0, sc.h_bs_default], pg.AntennaArray(1, 1, "V", "3gpp"))
    start = 20.0 if sc.indoor else 150.0
    tr = pg.Track.linear([start, -dist / 2, 1.0 if sc.indoor else 1.5], heading=90, distance=dist, speed=v,
                         spacing=max(lam / 8, dist / 500), face_heading=False)
    ch = sim.run(bs, pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni")))
    H = ch.frequency_response(20e6, 48)[:, :, 0, 0]
    s = np.linspace(0, dist, ch.n_snapshots)
    nb = 10 * np.log10(np.abs(H[:, 24]) ** 2 + 1e-30)
    wb = 10 * np.log10(np.mean(np.abs(H) ** 2, axis=1) + 1e-30)
    step = max(1, len(s) // 160)
    f = (np.arange(48) - 24) * 20 / 48
    return dict(kpis=[[f"{nb.max() - nb.min():.0f} dB", "swing on one subcarrier"], [f"{v / lam:.0f} Hz", "largest Doppler shift"],
                      [f"{ch.rms_delay_spread() * 1e9:.0f} ns", "delay spread"], ["yes" if ch.los else "no", "line of sight"]],
                charts=[dict(type="line", title="Signal along the way", x_label="Position (m)", y_label="Channel gain (dB)",
                             series=[dict(name="One subcarrier", x=_r(s, 3), y=_r(nb)), dict(name="20 MHz average", x=_r(s, 3), y=_r(wb))]),
                        dict(type="heat", title="Gain over position and frequency", x_label="Position (m)", y_label="Frequency (MHz)",
                             unit="dB", x=_r(s[::step], 3), y=_r(f), z=[_r(q, 1) for q in 10 * np.log10(np.abs(H[::step].T) ** 2 + 1e-30)])])


def lab_beam(rows=4, cols=8, azimuth=25, elevation=-10) -> dict:
    """Radiated power of a planar array steered at one direction."""
    from propagon.plotting import mrt_pattern
    arr = pg.AntennaArray(int(rows), int(cols), "V", "3gpp", v_spacing=0.5, h_spacing=0.5)
    a0, e0 = float(azimuth), float(elevation)
    g = np.arange(-90.0, 90.1, 2.0)
    db = 10 * np.log10(np.maximum(mrt_pattern(arr, a0, e0, g, g, fc=3.5e9), 1e-9))
    fine = np.arange(-90.0, 90.1, 0.5)
    cut = 10 * np.log10(np.maximum(mrt_pattern(arr, a0, e0, fine, [e0], fc=3.5e9)[0], 1e-9))
    i = int(np.argmax(cut))
    lo, hi = i, i
    while lo > 0 and cut[lo] > cut[i] - 3:
        lo -= 1
    while hi < len(cut) - 1 and cut[hi] > cut[i] - 3:
        hi += 1
    return dict(kpis=[[f"{db.max():.1f} dBi", "peak gain"], [f"{fine[hi] - fine[lo]:.0f}°", "beam width across"],
                      [str(int(rows) * int(cols)), "antenna elements"]],
                charts=[dict(type="heat", title="Beam over all directions", x_label="Azimuth (deg)", y_label="Elevation (deg)", unit="dBi",
                             x=_r(g), y=_r(g), z=[_r(np.maximum(q, db.max() - 35), 1) for q in db]),
                        dict(type="line", title=f"Cut at {e0:.0f}° elevation", x_label="Azimuth (deg)", y_label="Gain (dBi)",
                             series=[dict(name="Gain", x=_r(fine), y=_r(np.maximum(cut, cut.max() - 40)))])])


def lab_ris(n=32, fc_ghz=28, profile="focus", bits=0) -> dict:
    """A smart surface that brings signal to a user behind a corner."""
    fc = float(fc_ghz) * 1e9
    bs, tgt = np.array([0.0, 0.0, 10.0]), np.array([40.0, -30.0, 1.5])
    srf = pg.RIS([40.0, 30.0, 6.0], rows=int(n), cols=int(n), fc=fc, orientation=(-90, 0, 0))
    if profile == "mirror":
        srf.specular()
    else:
        srf.focus(bs, tgt, bits=int(bits) or None)

    def power(pts):
        out = np.empty(len(pts))
        for i in range(0, len(pts), 600):
            q = pts[i:i + 600]
            c, _ = srf.cascade(np.repeat(bs[None], len(q), 0), q, fc)
            out[i:i + 600] = np.abs(c.sum(1)) ** 2
        return 10 * np.log10(out + 1e-30)
    xs, ys = np.arange(-10, 90.1, 2.0), np.arange(-60, 25.1, 2.0)
    X, Y = np.meshgrid(xs, ys)
    p = power(np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]).reshape(X.shape)
    at = float(power(tgt[None])[0])
    w, h = srf.size
    return dict(kpis=[[f"{at:.0f} dB", "gain at the user"], [f"{100 * w:.0f} x {100 * h:.0f} cm", "surface size"],
                      [f"{int(n) ** 2}", "cells"]],
                charts=[dict(type="heat", title="Signal through the surface", x_label="East (m)", y_label="North (m)", unit="dB",
                             x=_r(xs), y=_r(ys), z=[_r(q, 1) for q in p], lo=float(p.max() - 60),
                             marks=[dict(x=0, y=0, name="Antenna"), dict(x=float(tgt[0]), y=float(tgt[1]), name="User")])])


def lab_satellites(lat=41.87, lon=-87.62, orbit="550", min_elevation=25, epoch="2026-12-12T08:00:00Z") -> dict:
    """Satellites of an example constellation above a place, for 20 minutes."""
    C = pg.Constellation
    con = (C.walker_delta(1200e3, 87.9, 18, 36, 1, epoch=epoch) if str(orbit) == "1200" else
           C.walker_delta(550e3, 53.0, 24, 22, 1, epoch=epoch))
    t = np.arange(0.0, 1201.0, 15.0)
    me = float(min_elevation)
    v = con.ue_perspective(float(lat), float(lon), 0.0, t, min_elevation_deg=me)
    s = con.serving(float(lat), float(lon), t, min_elevation_deg=me)
    n = v["visible"].sum(0)
    seen = np.nonzero(v["visible"].any(1))[0]
    seen = seen[np.argsort(-v["visible"][seen].sum(1), kind="stable")][:4]
    hand = int(np.sum((s[1:] != s[:-1]) & (s[1:] >= 0) & (s[:-1] >= 0)))
    fd = np.array([-v["radial_velocity"][k, i] / pg.SPEED_OF_LIGHT * 2e9 / 1e3 if k >= 0 else np.nan for i, k in enumerate(s)])
    m = t / 60
    charts = [dict(type="line", title="Satellites in view", x_label="Time (min)", y_label="Satellites", y_range=[0, max(4, int(n.max()) + 1)],
                   series=[dict(name="In view", x=_r(m), y=_r(n, 0))])]
    if len(seen):
        charts.append(dict(type="line", title="How high they climb", x_label="Time (min)", y_label="Elevation (deg)", y_range=[0, 90],
                           series=[dict(name=f"Satellite {j + 1}", x=_r(m),
                                        y=_r(np.where(v["elevation"][k] > 0, v["elevation"][k], np.nan), 1)) for j, k in enumerate(seen)]))
        charts.append(dict(type="line", title="Doppler of the serving satellite at 2 GHz", x_label="Time (min)", y_label="Doppler (kHz)",
                           series=[dict(name="Doppler", x=_r(m), y=_r(fd))]))
    return dict(kpis=[[f"{n.mean():.1f}", "satellites in view on average"], [str(hand), "satellite changes in 20 min"],
                      [f"{100 * np.mean(s >= 0):.0f} %", "of the time covered"], [str(con.n_sat), "satellites in the constellation"]], charts=charts)


def lab_air(humidity=7.5, temperature=15, rain=10) -> dict:
    """What air and rain take from the signal between 1 and 1,000 GHz."""
    from propagon.environment import rain_loss
    f = np.geomspace(1.0, 1000.0, 260)
    air = dict(temperature_k=273.15 + float(temperature), humidity_gm3=float(humidity))
    gas = np.asarray(pg.specific_attenuation(f, **air))
    wet = np.asarray(rain_loss(f * 1e9, float(rain), 1000.0)) if float(rain) > 0 else None
    at = {q: float(pg.specific_attenuation(q, **air)) for q in (28.0, 60.0, 140.0)}
    series = [dict(name="Air", x=_r(f, 2), y=_r(np.maximum(gas, 1e-3), 4))]
    if wet is not None:
        series.append(dict(name="Rain", x=_r(f, 2), y=_r(np.maximum(wet, 1e-3), 4)))
    return dict(kpis=[[f"{v:.2g} dB/km", f"air at {q:.0f} GHz"] for q, v in at.items()],
                charts=[dict(type="line", title="Loss per kilometre", x_label="Frequency (GHz)", y_label="Loss (dB/km)", x_log=True, y_log=True,
                             series=series)])


def lab_sensing(target="human", speed=1.5, seed=1) -> dict:
    """A base station used as a radar (TR 38.901 Clause 7.9)."""
    from propagon import isac as I
    fc, v = 30e9, float(speed)
    sim = I.ISACSimulation("UMi", fc, seed=int(seed))
    trp = I.SensingNode([0, 0, 10.0], "trp")
    a = np.deg2rad(200.0)
    tg = I.SensingTarget(np.array([36.0, 12.0, 0.0]), target, velocity=v * np.array([np.cos(a), np.sin(a), 0.0]), orientation=(200.0, 0, 0))
    lam = pg.SPEED_OF_LIGHT / fc
    ch = sim.run(trp, None, [tg], times=np.arange(64) * lam / 4 / max(2 * v, 1.0))
    rng, dop, rd = ch.range_doppler(400e6, 256)
    rng = rng / 2
    keep = rng <= 90
    top = rd[:, keep].max()
    d = float(np.linalg.norm(tg.scattering_points()[0][0] - trp.position))
    p = ch.path_powers()
    i = int(np.argmax(np.where(ch.component == 0, p, 0)))
    return dict(kpis=[[f"{d:.0f} m", "true distance"], [f"{ch.doppler[i] * lam / 2:.1f} m/s", "speed towards the antenna"],
                      [f"{ch.power_db(0):.0f} dB", "echo of the target"], [f"{ch.power_db(-1):.0f} dB", "echo of the surroundings"]],
                charts=[dict(type="heat", title="Distance and speed map", x_label="Speed (m/s)", y_label="Distance (m)", unit="dB",
                             x=_r(dop * lam / 2), y=_r(rng[keep]), z=[_r(np.maximum(q - top, -60.0), 1) for q in rd[:, keep].T])])


def lab_mimo(rows=4, cols=4, ue=2, scenario="UMa", fc_ghz=3.5, seed=1) -> dict:
    """Data rate of one antenna and of a MIMO link in the same place."""
    sc = pg.get_scenario(scenario)
    sim = pg.Simulation(sc, fc=float(fc_ghz) * 1e9, seed=int(seed))
    at = [15, 8, 1.0] if sc.indoor else [80, 40, 1.5]
    ch = sim.run(pg.Transmitter([0, 0, sc.h_bs_default], pg.AntennaArray(int(rows), int(cols), "X", "3gpp")),
                 pg.Receiver(position=at, array=pg.AntennaArray(1, int(ue), "X", "omni")))
    H = ch.frequency_response(100e6, 48)[0]                    # (F, U, S)
    H = H / np.sqrt(np.mean(np.abs(H) ** 2))
    sv = np.linalg.svd(H, compute_uv=False) ** 2               # (F, min(U, S))
    snr = np.arange(-10.0, 31.0, 2.0)
    n_t = H.shape[2]
    mimo = np.array([np.log2(1 + 10 ** (q / 10) * sv / n_t).sum(1).mean() for q in snr])
    siso = np.array([np.log2(1 + 10 ** (q / 10) * np.abs(H[:, 0, 0]) ** 2).mean() for q in snr])
    sm = 10 * np.log10(sv.mean(0) / sv.mean(0).max())
    k = int(np.argmin(np.abs(snr - 20)))
    return dict(kpis=[[f"{mimo[k]:.1f}", "bit/s/Hz with MIMO at 20 dB"], [f"{siso[k]:.1f}", "bit/s/Hz with one antenna"],
                      [f"{H.shape[2]} x {H.shape[1]}", "antenna ports"], [str(int(np.sum(sm > -20))), "useful streams"]],
                charts=[dict(type="line", title="Capacity", x_label="Signal-to-noise ratio (dB)", y_label="Capacity (bit/s/Hz)",
                             series=[dict(name="MIMO", x=_r(snr), y=_r(mimo)), dict(name="One antenna", x=_r(snr), y=_r(siso))]),
                        dict(type="bars", title="Strength of the parallel streams", x_label="Stream", y_label="Power (dB)",
                             x=[str(j + 1) for j in range(len(sm))], y=_r(np.maximum(sm, -60), 1))])


def lab_apps(mbps=20, downloads=3, priority="on", seconds=4.0) -> dict:
    """A game, a video and a web page on three phones, next to phones that
    download, in one 5G cell with every protocol from the radio to TCP."""
    from propagon.stack import Download, Game, ProtocolBench, Video, WebPage
    first = priority == "on"
    apps = [Game(user=0, qos=7 if first else 9, rate=10e6), Video(user=1), WebPage(user=2, start=0.5)]
    apps += [Download(user=3 + i) for i in range(int(downloads))]
    bits = float(mbps) * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11      # 17 groups, 53 of 70 symbols, a tenth is sent twice
    r = ProtocolBench(apps=apps, n_users=len(apps), duration=seconds, dl_bits=bits, ul_bits=bits / 2,
                      scheduler="qos" if first else "pf").run().apps
    game, video, web = r["game"], r["video"], r["web"]
    q = game.quality()
    wait = 1e3 * (q["up"] + q["down"])
    ok = q["shown"] >= 5 and math.isfinite(wait)
    load = web.load_time
    t = np.array([f[0] for f in game.frames if f[0] < seconds - 0.5])
    d = np.array([1e3 * (f[2] - f[0]) if f[3] else np.nan for f in game.frames if f[0] < seconds - 0.5])
    edges = np.arange(0.0, seconds - 0.45, 0.1)
    x, y = [], []
    for a, b in zip(edges[:-1], edges[1:]):                        # ten points a second are enough for a phone
        k = (t >= a) & (t < b) & np.isfinite(d)
        if k.any():
            x.append(round(float(a + 0.05), 2))
            y.append(round(float(d[k].mean()), 1))
    kpis = [[f"{wait:,.0f} ms" if ok else "none", "delay of the game over the network" if ok else "playable pictures of the game arrive"],
            [f"{q['shown']:.0f}", "game pictures a second"],
            [f"{load:.1f} s" if load == load else f"over {seconds - 0.5:.0f} s", "to open a web page"],
            [f"{video.startup:.1f} s" if video.startup is not None else f"over {seconds:.0f} s", "until the video starts"]]
    charts = [dict(type="line", title="How late each game picture arrives", x_label="Time (s)", y_label="Delay (ms)",
                   y_range=[0, max(50.0, 1.05 * max(y, default=0.0))], series=[dict(name="Delay", x=x, y=y)])]
    loads = [a for k, a in r.items() if k.startswith("download")]
    if loads:
        rates = [a.rate(0.25) for a in loads]
        charts.append(dict(type="line", title="What all downloads get together", x_label="Time (s)", y_label="Speed (Mbit/s)",
                           series=[dict(name="Downloads", x=_r(rates[0][0], 3), y=_r(sum(q[1] for q in rates) / 1e6, 2))]))
    return dict(kpis=kpis, charts=charts)
