"""Compares ray traces of central London with Ofcom's measurements of 2017 at six frequencies, nothing adjusted to them.

    python tools/check_city.py OFCOM_DIR LIDAR_DIR --json docs/city-measurements.json

``OFCOM_DIR`` holds ``london449.csv``, ``915``, ``1802``, ``2695``, ``3602`` and ``5850`` of "UK radiowave propagation
measurement data for frequencies below 6 GHz" (Ofcom). ``LIDAR_DIR`` holds the GeoTIFFs of the Environment Agency's LIDAR
Composite 2022 at 1 m, squares TQ28se and TQ38sw: ``*FZ_DSM_1m.tif`` (surface) and ``*DTM_1m.tif`` (ground), from
https://environment.data.gov.uk/survey (Open Government Licence). Neither is passed on here: only the errors are stored.
Needs numba, rasterio, pyproj, matplotlib and pandas. A trace takes some 4 minutes with 4 cores and 7 GB of memory.

What is compared: the mean path loss at places (positions rounded to 0.0001 degrees) 30 to 1,000 m from the transmitter,
25 m above the ground at 51.5305, -0.13399, with the settings of the city libraries, once with the heights of the city library
("map heights") and once with measured ones ("laser heights"). The elevation pattern of the transmitter is that of a uniform
line with the gain of the document. The radiated powers are those of its Table 3: the headers of the files repeat the
link budget of another town. At 1802 MHz the transmitter was off for a while: values more than 25 dB below the 2695 MHz
value of the same place are left out. ``error`` is the predicted minus the measured signal, positive when it is predicted too strong.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from propagon.atlas import city
from propagon.atlas.heights import LIBRARY_HEIGHTS
from propagon.raytrace import RayTracer
from propagon.scenarios import get_scenario
from propagon.wideband import _Memo

LAT, LON, HEIGHT, HALF = 51.5305, -0.13399, 25.0, 1150
EIRP = {449.425: 40.3, 915.95: 47.3, 1802.5: 48.0, 2695.0: 47.6, 3602.5: 70.0, 5850.0: 92.5}       # dBm, Table 3
GAIN = {449.425: 5.4, 915.95: 6.1, 1802.5: 8.0, 2695.0: 9.0, 3602.5: 9.0, 5850.0: 11.0}              # dBi, Annex 1
NOISE = {449.425: -122, 915.95: -124, 1802.5: -124, 2695.0: -120, 3602.5: -109, 5850.0: -91}         # dBm
M_LAT, M_LON = 111_320.0, 111_320.0 * np.cos(np.radians(LAT))


def measured(folder):
    """Mean path loss per place and frequency."""
    out = []
    for f, p in EIRP.items():
        file = Path(folder) / f"london{int(f)}.csv"
        skip = 1 + next(i for i, line in enumerate(file.read_text("latin-1").splitlines()) if line.startswith("Date"))
        t = pd.read_csv(file, skiprows=skip, header=None, usecols=[2, 3, 4], names=["d", "t", "lat", "lon", "p"], encoding="latin-1")
        t = t.apply(pd.to_numeric, errors="coerce").dropna()
        g = t.assign(lat=t.lat.round(4), lon=t.lon.round(4), low=t.p < NOISE[f] + 6).groupby(["lat", "lon"]).agg(p=("p", "mean"), low=("low", "max"))
        out.append(g[~g.low].assign(f=f, loss=p - g.p).reset_index())
    g = pd.concat(out)
    ref = g[g.f == 2695.0].set_index(["lat", "lon"]).loss.reindex(pd.MultiIndex.from_frame(g[["lat", "lon"]])).to_numpy()
    g = g[~((g.f == 1802.5) & (g.loss - ref > 25))]
    x, y = (g.lon - LON) * M_LON, (g.lat - LAT) * M_LAT
    return g.assign(x=x, y=y, far=np.hypot(x, y)).query("30 <= far < 1000")


def laser(folder):
    """Surface and ground heights (m) on a 1 m grid around the transmitter."""
    import pyproj
    import rasterio
    a = np.arange(-HALF, HALF + 1.0)
    x, y = np.meshgrid(a, a)
    e, n = pyproj.Transformer.from_crs(4326, 27700, always_xy=True).transform(LON + x / M_LON, LAT + y / M_LAT)
    out = []
    for kind in ("FZ_DSM", "DTM"):
        grid = np.full(x.shape, np.nan)
        for file in sorted(Path(folder).glob(f"*_{kind}_1m.tif")):
            with rasterio.open(file) as s:
                r, c = (np.floor(v).astype(int) for v in ((s.bounds.top - n) / s.res[0], (e - s.bounds.left) / s.res[1]))
                m = (r >= 0) & (r < s.height) & (c >= 0) & (c < s.width)
                r0, c0 = r[m].min(), c[m].min()
                grid[m] = s.read(1, window=((r0, r[m].max() + 1), (c0, c[m].max() + 1)))[r[m] - r0, c[m] - c0]
        out.append(np.where(grid < -100, np.nan, grid))
    return out


def laser_heights(scene, surface, ground):
    """Median height of the measured surface over each footprint, ``{building: m}``."""
    from matplotlib.path import Path as Outline
    a, out = np.arange(-HALF, HALF + 1), {}
    for i, b in enumerate(scene.buildings):
        lo = np.clip(np.floor(b.footprint.min(0)).astype(int) + HALF, 0, 2 * HALF)
        hi = np.clip(np.ceil(b.footprint.max(0)).astype(int) + HALF + 1, 0, 2 * HALF + 1)
        x, y = np.meshgrid(a[lo[0]:hi[0]], a[lo[1]:hi[1]])
        inside = Outline(b.footprint).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape) if x.size else np.zeros(x.shape, bool)
        h = (surface - ground)[lo[1]:hi[1], lo[0]:hi[0]][inside]
        if h.size and np.nanmedian(h) >= 2:
            out[i] = float(np.nanmedian(h))
    return out


def in_view(surface, ground, places):
    """True where nothing of the laser survey, trees included, stands in the direct line."""
    at = lambda xy: ground[(xy[..., 1].round().astype(int) + HALF, xy[..., 0].round().astype(int) + HALF)]
    top, s, out = at(np.zeros(2)) + HEIGHT, np.linspace(0, 1, 2200), np.zeros(len(places), bool)
    for i, p in enumerate(places):
        q = p * s[:, None]
        z = surface[q[:, 1].round().astype(int) + HALF, q[:, 0].round().astype(int) + HALF]
        out[i] = not np.any((z > top + (at(p) + 1.5 - top) * s + 0.3) & (np.hypot(*p) * (1 - s) > 1.5))
    return out


def places_on_the_road(scene, xy):
    """Receivers 1.5 m above the ground; those up to 12 m inside a footprint move to 1 m in front of it."""
    import shapely
    xy, z = xy.copy(), np.array([scene.floor(*p) for p in xy]) + 1.5
    ok = np.ones(len(xy), bool)
    for i in np.flatnonzero((b := scene.inside(np.c_[xy, z])) >= 0):
        edge, p = shapely.Polygon(scene.buildings[b[i]].footprint).exterior, shapely.Point(xy[i])
        d, o = edge.distance(p), np.array(edge.interpolate(edge.project(p)).coords[0])
        xy[i] = o + (o - xy[i]) / max(d, 1e-6)
        z[i] = scene.floor(*xy[i]) + 1.5
        ok[i] = d <= 12 and scene.inside(np.r_[xy[i], z[i]][None])[0] < 0
    return np.c_[xy, z], ok


def predicted(scene, xy, log=print):
    """Path loss (dB, NaN without a path) and view of the transmitter for each place, a column per frequency."""
    rx, ok = places_on_the_road(scene, xy)
    tx = np.array([0, 0, scene.floor(0, 0) + HEIGHT])
    rt = RayTracer(scene, **city.LIBRARY_TRACER)
    rt._lit_tiles(tx)
    loss, view = np.full((len(rx), len(EIRP)), np.nan), np.zeros(len(rx), bool)
    todo = np.flatnonzero(ok)
    for k in range(0, len(todo), 50):
        i, rt._memo = todo[k:k + 50], _Memo()                     # the geometry is kept for all six frequencies
        for j, f in enumerate(EIRP):
            p = rt.trace(tx, rx[i], f * 1e6)
            up = np.clip(p.dod[..., 2], -1, 1)
            size = 10 ** (GAIN[f] / 10) / 2                        # length of the line in wavelengths
            pattern = np.maximum((np.sinc(size * up) ** 2) * (1 - up ** 2), 0.01)
            w = np.where(p.valid, np.nan_to_num(p.path_gain("V")) * pattern, 0).sum(1)
            loss[i[w > 0], j] = -10 * np.log10(w[w > 0])
            view[i] = np.any(p.valid & (p.kind == 0), 1)
        rt._memo = None
        if k % 1000 == 0:
            log(f"  {k} of {len(todo)} places", flush=True)
    return loss, view, ok


def errors(e):
    e = e[np.isfinite(e)]
    return dict(n=len(e), mean_db=round(float(e.mean()), 1), spread_db=round(float(e.std()), 1), rms_db=round(float(np.sqrt((e ** 2).mean())), 1))


def compare(g, places, loss, view, ok, seen):
    """Errors of the ray tracer and of the urban macro path loss of TR 38.901 with the view of the same map."""
    i = pd.MultiIndex.from_frame(places[["lat", "lon"]]).get_indexer(pd.MultiIndex.from_frame(g[["lat", "lon"]]))
    j = g.f.map({f: k for k, f in enumerate(EIRP)}).to_numpy()
    g = g.assign(ray=loss[i, j], view=view[i], seen=seen[i], ok=ok[i])[ok[i]]
    none, g = float(g.ray.isna().mean()), g[g.ray.notna()]
    d3, uma = np.hypot(g.far, HEIGHT - 1.5).to_numpy(), np.zeros(len(g))
    for f, k in g.groupby("f").indices.items():
        size, up = 10 ** (GAIN[f] / 10) / 2, (HEIGHT - 1.5) / d3[k]
        uma[k] = get_scenario("UMa").pathloss(g.far.to_numpy()[k], d3[k], HEIGHT, 1.5, f / 1e3, g["view"].to_numpy()[k])[0]
        uma[k] -= 10 * np.log10(np.maximum(np.sinc(size * up) ** 2 * (1 - up ** 2), 0.01))
    e = {"propagon": (g.loss - g.ray).to_numpy(), "TR 38.901 UMa": g.loss.to_numpy() - uma}
    far, v, s = g.far.to_numpy(), g["view"].to_numpy(), g.seen.to_numpy()
    groups = {"all": far > 0, "blocked": ~v & ~s, "in view": v & s, "in view on the map alone": v & ~s}
    groups |= {f"blocked, {a} to {b} m": groups["blocked"] & (far >= a) & (far < b) for a, b in ((30, 300), (300, 700), (700, 1000))}
    groups |= {f"blocked, {f:g} MHz": groups["blocked"] & (g.f == f).to_numpy() for f in EIRP}
    return dict(places=int(g.groupby(["lat", "lon"]).ngroups), without_a_path=round(none, 3),
                errors={k: {m: errors(x[w]) for m, x in e.items()} for k, w in groups.items()})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ofcom"), a.add_argument("lidar"), a.add_argument("--json")
    a.add_argument("--places", type=int, help="only this many places, drawn at random")
    a = a.parse_args()
    g = measured(a.ofcom)
    places = g.drop_duplicates(["lat", "lon"])[["lat", "lon", "x", "y"]].sort_values(["lat", "lon"])
    places = places.sample(min(a.places or len(places), len(places)), random_state=0).reset_index(drop=True)
    g = g.merge(places[["lat", "lon"]], on=["lat", "lon"])
    xy, (surface, ground) = places[["x", "y"]].to_numpy(), laser(a.lidar)
    seen = in_view(surface, ground, xy)
    scene, _ = city.city_scene(LAT, LON, 1100.0, heights=LIBRARY_HEIGHTS)
    out = {"measurements": "Ofcom, central London, 2017, 449 to 5850 MHz", "heights": "Environment Agency LIDAR Composite 2022, 1 m",
           "adjusted_to_the_measurements": "nothing"}
    h = laser_heights(scene, surface, ground)
    old = np.array([scene.buildings[i].height for i in h])
    kinds, new = np.array([scene.buildings[i].height_source or "assumed" for i in h]), np.array(list(h.values()))
    out["heights_of_the_map_minus_laser"] = {k: errors((old - new)[kinds == k]) for k in sorted(set(kinds))}
    for name in ("map heights", "laser heights"):
        if name == "laser heights":
            scene.set_building_heights(h)
        print(name, flush=True)
        out[name] = compare(g, places, *predicted(scene, xy), seen)
        print(json.dumps(out[name]["errors"]["all"]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
