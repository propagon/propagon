"""Compares waves over hills with trees and houses (propagon.fullwave.LandWave) with exact fields, with the solver for
bare hills and with two measured drives over farm land.

    python tools/check_landcover.py --json docs/fullwave-landcover-benchmark.json      # flat, hills, back, screens
    python tools/check_landcover.py denmark --data road.npz      # 10 km of road in Denmark at 970 MHz
    python tools/check_landcover.py farm --data farm.npz         # the roads of a farm in North Carolina at 915 MHz

The two drives need points read off published figures, which are not ours to pass on: only the resulting errors are
stored. ``road.npz``: ``x, z`` (the profile, m), ``r, loss`` (measured), ``place`` (latitude, longitude, bearing).
``farm.npz``: ``lat, lon`` (places of the route), one table ``(distance in m, level in dBm)`` per receiver and
``<receiver>_at`` with its latitude and longitude. Trees come from the open map of Meta and the World Resources Institute,
houses from Overture Maps, the ground of the farm from the Terrain Tiles on AWS; nothing is adjusted to the measurement.

    [1] Hviid, Andersen, Toftgard, Bojer, "Terrain-based propagation model for rural area", IEEE Trans. AP 43 (1995)
    [2] Vargas Villar, Singh, Ozdemir, Sichitiu, Guvenc, "Real-world LoRaWAN performance and propagation modeling", arXiv:2604.06444 (CC BY-SA 4.0)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from propagon import fullwave as fw
from propagon.geometry import SPEED_OF_LIGHT as C
from propagon.terrain import fetch_tree_heights

M_PER_DEG = 111_320.0
WAYS = {"bare ground": (False, False), "with trees": (True, False), "with trees and houses": (True, True)}


def flat():
    """Flat metal ground: the field of the antenna and of its mirror image."""
    fc, h1, h2 = 970e6, 10.4, 2.4
    k, x = 2 * np.pi * fc / C, np.array([-100.0, 11000.0])
    d = np.r_[np.arange(80.0, 1500, 13), np.arange(1500, 10900, 331.0)]
    r1, r2 = np.hypot(d, h1 - h2), np.hypot(d, h1 + h2)
    out = {}
    for pol, sign in (("vertical", 1), ("horizontal", -1)):
        e = np.abs(fw.LandWave(x, 0 * x, fc, h1, ground="itu-metal").field(d, h2, pol) - (1 + sign * r1 / r2 * np.exp(-1j * k * (r2 - r1))))
        out[pol] = dict(rms=round(float(np.sqrt(np.mean(e ** 2))), 4), worst=round(float(e.max()), 3))
    return out


def hills():
    """Bare rounded hills: the solver of version 8.0, which works in another way (sources on the ground)."""
    x = np.arange(-200.0, 4001.0, 100.0)
    z = 12 * np.sin(x / 400) + 5 * np.sin(x / 170 + 1)
    d, fine, out = np.arange(150.0, 3950.0, 23.0), np.arange(-200.0, 4000.1, 5.0), {}
    for fc in (450e6, 900e6):
        other = fw.TerrainWave(x, z, fc, 15.0, radius=8.5e6)
        for pol in ("vertical", "horizontal"):
            a = other.loss_db(d, 2.0, pol)
            e = np.abs(a - fw.LandWave(fine, other.surface(fine), fc, 15.0, radius=8.5e6).loss_db(d, 2.0, pol))
            out[f"{fc / 1e6:.0f} MHz {pol}"] = dict(median_db=round(float(np.median(e)), 2), p95_db=round(float(np.percentile(e, 95)), 2),
                                                    deepest_loss_db=round(float(a.max()), 0))
    return out


def back():
    """The way there and the way back lose the same, over random hills with woods and houses."""
    e = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x, end = np.arange(-200.0, 2201.0, 100.0), 2000.0
        z = np.convolve(rng.normal(0, 20, len(x) + 8), np.ones(9) / 9, "valid")
        at = np.sort(rng.uniform(100, 1850, 5))
        land = [fw.Cover(s, s + w, h, k) for s, w, h, k in zip(at, rng.uniform(5, 60, 5), rng.uniform(4, 18, 5),
                                                             ("trees", "house", "trees", 0.3, "trees"))]
        turn = [fw.Cover(end - c.end, end - c.start, c.height, c.kind) for c in land]
        there = fw.LandWave(x, z, 900e6, 10.0, cover=land).path_gain_db(end, 3.0)[0]
        e.append(there - fw.LandWave(end - x[::-1], z[::-1], 900e6, 3.0, cover=turn).path_gain_db(end, 10.0)[0])
    return dict(worst_db=round(float(np.abs(e).max()), 2))


def screens():
    """A high wood of known loss, and a dark screen against Fresnel's integral."""
    from scipy.special import fresnel
    x = np.array([-50.0, 1200.0])
    bare, wood = (fw.LandWave(x, 0 * x, 900e6, 10.0, top=60.0, cover=c).loss_db(1000, 2)[0]
                  for c in ((), [fw.Cover(300, 340, 200.0, 0.5)]))
    out = dict(wood_db=round(float(wood - bare), 2), wood_expected_db=20.0, screens=[])
    for up in (-4.0, 0.0, 8.0, 16.0):
        S, C_ = fresnel(up * math.sqrt(2 * 1000.0 / (C / 900e6 * 500.0 * 500.0)))
        w = fw.LandWave(x, 0 * x, 900e6, 60.0, top=140.0, cover=[fw.Cover(499.8, 500.2, 60.0 + up, 200.0)])
        out["screens"].append(dict(above_the_line_m=up, loss_db=round(float(w.loss_db(np.linspace(960, 1040, 41), 60.0).mean()), 1),
                                   formula_db=round(-20 * math.log10(abs((1 + 1j) / 2 * ((0.5 - C_) - 1j * (0.5 - S)))), 1)))
    return out


# ---- measured drives -------------------------------------------------------------------------------------------------
class Houses:
    """Heights of the buildings of Overture Maps at places; those without a height count as ``unknown`` m."""

    def __init__(self, south, west, north, east, cache=None, unknown=5.5):
        import shapely
        from shapely.geometry import shape

        from propagon.scene import fetch_overture
        found = fetch_overture(south, west, north, east, cache_dir=cache)["features"]
        self.tree = shapely.STRtree([shape(f["geometry"]) for f in found])
        self.heights = np.array([f["properties"].get("height") or 3.0 * (f["properties"].get("num_floors") or 0) or unknown for f in found])

    def __call__(self, lat, lon):
        import shapely
        out = np.zeros(np.size(lat))
        i, k = self.tree.query(shapely.points(np.ravel(lon), np.ravel(lat)), predicate="within")
        out[i] = self.heights[k]
        return out


def cover(s, trees, houses, way, clear=()):
    """Land cover along a slice; ``clear``: (from, to) stretches that are kept free, such as the road under the car."""
    t, b = np.array(trees, float), np.array(houses, float)
    for a, e in clear:
        t[(s >= a) & (s <= e)] = b[(s >= a) & (s <= e)] = 0
    return (fw.cover_from_heights(s, np.where(b > 0, 0, t)) if way[0] else []) + (fw.cover_from_heights(s, b, "house") if way[1] else [])


def _road(job, x, z, s, r, soil):
    trees, houses, way = job
    w = fw.LandWave(x, z, 970e6, 10.4, ground=soil, radius=8.5e6, cover=cover(s, trees, houses, way, [(-1, 60)]))
    q = np.clip(r[:, None] + (np.arange(40) + 0.5) - 20, 25, x[-1] - 10)
    p = np.abs(w.field(q.ravel(), 2.4).reshape(q.shape)) ** 2
    full = np.convolve(((trees >= 2) & way[0]) | ((houses > 0) & way[1]), np.ones(9), "same") > 0       # not inside a crown or a house
    free = ~full[np.round(q).astype(int)]
    return np.where(free, p, 0).sum(1), free.sum(1)


def denmark(data, cache=None, workers=3):
    """Hjørringvej [1]: 10 km, antennas 10.4 and 2.4 m high; seven slices up to 30 m beside the line, mean over 40 m.
    With slices within 12 m the woods take 1.3 dB more and the houses 1.8 dB more: how much passes beside them matters."""
    d = np.load(data)
    lat, lon, bearing = d["place"]
    r = np.arange(100.0, 9950.0, 50.0)
    s, off, b = np.arange(10000.0), np.arange(-30, 31, 10.0), math.radians(bearing)
    la = lat + (s[:, None] * math.cos(b) - off * math.sin(b)) / M_PER_DEG
    lo = lon + (s[:, None] * math.sin(b) + off * math.cos(b)) / (M_PER_DEG * math.cos(math.radians(lat)))
    trees = fetch_tree_heights(la, lo)
    houses = Houses(la.min(), lo.min(), la.max(), lo.max(), cache)(la, lo).reshape(la.shape)
    run = partial(_road, x=d["x"], z=d["z"], s=s, r=r, soil=fw.LayeredGround([(4.5 * (1 - 0.07j), None)]))
    want, out = np.interp(r, d["r"], d["loss"]), {}
    with ProcessPoolExecutor(workers) as pool:
        for name, way in WAYS.items():
            parts = list(pool.map(run, [(trees[:, i], houses[:, i], way) for i in (range(len(off)) if any(way) else (3,))]))
            p, n = sum(a for a, _ in parts), sum(m for _, m in parts)
            ok = n > 0
            out[name] = _errors(20 * np.log10(4 * np.pi * r[ok] * 970e6 / C) - 10 * np.log10(p[ok] / n[ok]) - want[ok])
    return out


def _errors(e):
    return dict(mean_db=round(float(np.mean(e)), 1), spread_db=round(float(np.std(e)), 1), rms_db=round(float(np.sqrt(np.mean(np.square(e)))), 1), n=len(e))


def _tiles(south, west, north, east, zoom=14):
    """Ground above sea level from the Terrain Tiles on AWS (3DEP in the United States), as a function of latitude and longitude."""
    import io
    import urllib.request

    from PIL import Image
    from scipy.ndimage import map_coordinates
    n = 2 ** zoom
    col = lambda lon: (np.asarray(lon) + 180) / 360 * n                                                        # noqa: E731
    row = lambda lat: (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n                                  # noqa: E731

    def tile(i, j):
        with urllib.request.urlopen(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{i}/{j}.png", timeout=60) as f:
            a = np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"), float)
        return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    c0, r0 = int(col(west)), int(row(north))
    z = np.block([[tile(i, j) for i in range(c0, int(col(east)) + 1)] for j in range(r0, int(row(south)) + 1)])
    return lambda lat, lon: map_coordinates(z, [(row(lat) - r0) * 256 - 0.5, (col(lon) - c0) * 256 - 0.5], order=1)


def _farm(job):
    d, s, z, trees, houses, height = job
    q = d + np.linspace(-2.5, 2.5, 6)
    out = []
    for way in WAYS.values():
        w = fw.LandWave(np.r_[s[::15], s[-1] + 15], np.r_[z[::15], z[-1]], 915e6, height, radius=8.5e6,
                        cover=cover(s, trees, houses, way, [(-1, 8), (d - 4, d + 4)]))
        out.append(20 * math.log10(4 * math.pi * d * 915e6 / C) - 10 * math.log10(np.mean(np.abs(w.field(q, 1.8)) ** 2)))
    return d, *out


def farm(data, cache=None, workers=3, places=45, heights=(6.0, 10.0, 15.0)):
    """Lake Wheeler [2]: a car with a LoRa transmitter of 20 dBm. The gains of the antennas and the height of the receivers
    are not published: 0 dB in sum, and three heights. Medians over eight ranges of distance per receiver are compared,
    because the figures give distances, not places."""
    from scipy.ndimage import gaussian_filter1d
    d, rng, out = np.load(data), np.random.default_rng(0), {}
    box = d["lat"].min() - 0.004, d["lon"].min() - 0.004, d["lat"].max() + 0.004, d["lon"].max() + 0.004
    ground, houses = _tiles(*box), Houses(*box, cache, unknown=5.0)
    slices = {}
    for g in [k[:-3] for k in d.files if k.endswith("_at")]:
        la0, lo0 = d[g + "_at"]
        far = np.hypot(d["lat"] - la0, (d["lon"] - lo0) * math.cos(math.radians(la0))) * M_PER_DEG
        seen = d[g][:, 0]
        slices[g] = []
        for i in rng.permutation(np.flatnonzero((far > seen.min() - 5) & (far < seen.max() + 5)))[:places]:
            s = np.arange(int(far[i]) + 40.0)
            la, lo = la0 + (d["lat"][i] - la0) * s / far[i], lo0 + (d["lon"][i] - lo0) * s / far[i]
            slices[g].append((far[i], s, gaussian_filter1d(ground(la, lo), 8), fetch_tree_heights(la, lo), houses(la, lo)))
    with ProcessPoolExecutor(workers) as pool:
        for h in heights:
            rows = []
            for g, jobs in slices.items():
                got, seen = np.array(list(pool.map(_farm, [(*j, h) for j in jobs]))), d[g]
                edge = np.geomspace(seen[:, 0].min() - 1, seen[:, 0].max() + 1, 9)
                for a, b in zip(edge[:-1], edge[1:]):
                    u, v = (seen[:, 0] >= a) & (seen[:, 0] < b), (got[:, 0] >= a) & (got[:, 0] < b)
                    if u.sum() > 1 and v.sum() > 1:
                        rows.append(np.median(got[v, 1:], axis=0) - (20 - np.median(seen[u, 1])))
            out[f"receivers {h:g} m high"] = {name: _errors(e) for name, e in zip(WAYS, np.array(rows).T)}
    return out


def main():
    parts = {f.__name__: f for f in (flat, hills, back, screens, denmark, farm)}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--data", type=Path, help="the points of denmark or farm")
    p.add_argument("--cache", help="folder with the index of Overture Maps")
    p.add_argument("--json", type=Path, help="write (or update) this file")
    a = p.parse_args()
    out = {}
    for name in a.part or ["flat", "hills", "back", "screens"]:
        t = time.time()
        out[name] = parts[name](a.data, a.cache) if name in ("denmark", "farm") else parts[name]()
        print(name, f"({time.time() - t:.0f} s)", json.dumps(out[name], indent=1), flush=True)
    if a.json:
        old = json.loads(a.json.read_text(encoding="utf-8")) if a.json.exists() else {}
        a.json.write_text(json.dumps({**old, **out}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
