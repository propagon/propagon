"""Checks of trees, forests, rain, snow and fog in propagon.particles, propagon.volumes and the ray tracer (7.5).

    python tools/check_volumes.py particles   # drops, leaves and branches against exact solutions
    python tools/check_volumes.py weather     # rain and fog against ITU-R P.838-3 and P.840-9
    python tools/check_volumes.py transfer    # random walks: power is kept, and the forest model of ITU-R P.833-10
    python tools/check_volumes.py species     # loss per metre of trees against twelve measured species
    python tools/check_volumes.py forest      # a forest of single conifers at 28 GHz against published fits
    python tools/check_volumes.py wind        # fading of a 40 GHz link behind a tree in the wind
    python tools/check_volumes.py link        # one year of a 38 GHz link in rain (downloads 343 MB)

Each prints a table and, with ``--json FILE``, updates its entry in the file. ``--web FILE`` writes the data of the website's
page instead, from the benchmark file and two recorded rain events.

Recordings (CC BY 4.0, downloaded, not copied into Propagon):

* link: A. Spackova, V. Bares, M. Fencl, M. Schleiss, J. Jaffrain, A. Berne and J. Rieckermann, "A year of attenuation data from a
  commercial dual-polarized duplex microwave link with concurrent disdrometer, rain gauge, and weather observations", Earth Syst.
  Sci. Data 13, 4219-4240, 2021; data: Zenodo, doi:10.5281/zenodo.4923125 (Duebendorf, Switzerland, 1.85 km, 38 GHz).

Published fits:

* forest: Y. Zhang et al., "Propagation modeling through foliage in a coniferous forest at 28 GHz", IEEE Wireless Commun. Lett. 8,
  2019 (arXiv:1902.06798): loss beyond free space 38.04 (1 - exp(-4.47 d / 38.04)) dB (model B), or 2.39 dB/m for 14 m and 0.12 dB/m
  after that (model A-I), over the metres d of foliage on the straight way; horns of 22 dBi and 15 degrees.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import propagon as pg
import propagon.environment
from propagon import dielectrics, particles, volumes
from propagon.geometry import SPEED_OF_LIGHT
from propagon.raytrace import RayTracer
from propagon.scene import Scene

CACHE = Path.home() / ".cache" / "propagon" / "volumes"
LINK = "https://zenodo.org/api/records/4923125/files/Common_dataset.zip/content"


def dB(x):
    return 10 * np.log10(np.maximum(x, 1e-300))


def free_space(tx, rx, fc):
    return 20 * np.log10(SPEED_OF_LIGHT / fc / (4 * np.pi * np.linalg.norm(np.atleast_2d(rx) - tx, axis=1)))


# --------------------------------------------------------------------------- #
# particles
# --------------------------------------------------------------------------- #
def one_particle(args):
    from propagon.fullwave import mom, shapes
    from propagon.fullwave.mie import sphere_scattering
    from propagon.radar import _basis
    out = {}
    # 1. drops: a round one is the Mie series, a flat one without loss scatters all that it takes away
    fc, r = 38e9, 2e-3
    eps, k = complex(dielectrics.water(fc, 15.0)), 2 * np.pi * fc / SPEED_OF_LIGHT
    a = np.deg2rad(np.arange(0.0, 181.0, 20.0))
    S = np.abs(particles.Spheroid(r, 1.0, eps, fc).amplitude(np.pi / 2, np.pi / 2, a))
    s1, s2 = (np.abs(x) / k for x in sphere_scattering(r, fc, a, eps))
    e = max(np.abs(S[:, 0, 0] - s1).max() / s1.max(), np.abs(S[:, 1, 1] - s2).max() / s2.max())
    ext, sca = particles.Spheroid(r, 0.7, 4.0, fc).cross_sections(np.pi / 2)
    out["round drop"] = dict(difference=float(f"{e:.0e}"))
    out["flat drop"] = dict(taken_away_against_scattered=float(f"{np.abs(ext / sca - 1).max():.0e}"))
    # 2. branches: infinite cylinders without loss keep the power at slanting incidence
    b = particles.Branches(0.01, 0.5, 1.0, 45.0, permittivity=5.0)
    o = b.optics(11e9)
    out["branch without loss"] = dict(share_scattered=round(float(o.albedo), 4))
    # 3. a leaf of 3.7 cm radius and 0.2 mm against the method of moments for a thin sheet
    rad, t = 0.037, 0.0002
    leaf = particles.Leaves(rad, t, 1.0)
    for fc in (3.5e9, 11e9, 20e9):
        eps, k = complex(dielectrics.leaf(fc)), 2 * np.pi * fc / SPEED_OF_LIGHT
        M = mom.Model([shapes.revolve(np.array([[0.0, 0.0], [rad, 0.0]]), SPEED_OF_LIGHT / fc / 9)])
        Z = M.matrix(fc, "efie")
        mom._add_gram(Z, M.metal, 1 / (2j * np.pi * fc * 8.8541878128e-12 * (eps - 1) * t))
        factor = mom.Factor(Z)
        row = {}
        for angle in (0, 45, 70):
            c, s_ = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            ki = np.array([[s_, 0, -c]])
            sol = M.solve(fc, incident=ki, factor=factor)
            n = 1500
            q = np.arange(n) + 0.5
            z, ph = 1 - 2 * q / n, np.pi * (1 + 5 ** 0.5) * q
            G = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
            F = sol.scattering(G)[0]
            P = np.sqrt(4 * np.pi) * leaf.amplitude(np.repeat(ki, n, 0), G, np.repeat([[0, 0, 1.0]], n, 0), np.repeat(_basis(-ki), n, 0), _basis(G), fc)
            exact, model = ((np.abs(X) ** 2).sum(1).mean(0) for X in (F, P))
            row[f"{angle} degrees"] = dict(field_difference=round(float(np.sqrt((np.abs(F - P) ** 2).sum() / (np.abs(F) ** 2).sum())), 2),
                                           scattered_power_db=[round(float(x), 2) for x in dB(model / exact)])
        out[f"leaf at {fc / 1e9:g} GHz"] = row
    for name, v in out.items():
        print(f"{name:22s} {v}")
    return out


# --------------------------------------------------------------------------- #
# weather against the recommendations
# --------------------------------------------------------------------------- #
def weather(args):
    out = dict(rain=[], fog=[])
    print("rain    GHz  mm/h   dB/km computed V, H    ITU-R P.838-3 V, H")
    for f in (10, 20, 28, 38, 60, 80, 100):
        for rate in (5, 25, 100):
            o = volumes.rain(rate, 20.0).optics(f * 1e9)
            mine = [1e3 * o.loss_db(q) for q in "VH"]
            itu = [float(pg.environment.rain_loss(f * 1e9, rate, 1e3, 0.0, q)) for q in "VH"]
            out["rain"].append([f, rate] + [round(float(x), 3) for x in mine + itu])
            print(f"      {f:5d} {rate:5d}   {mine[0]:8.2f} {mine[1]:8.2f}      {itu[0]:8.2f} {itu[1]:8.2f}")
    print("fog     GHz   C    dB/km for 1 g/m3, computed, ITU-R P.840-9")
    for f in (28, 60, 100, 140, 200):
        for celsius in (0.0, 15.0):
            # P.840-9, eq. (2) to (10)
            u = 300 / (celsius + 273.15) - 1
            e0 = 77.66 + 103.3 * u
            e1, e2, fp = 0.0671 * e0, 3.52, 20.20 - 146 * u + 316 * u ** 2
            fs = 39.8 * fp
            im = f * (e0 - e1) / (fp * (1 + (f / fp) ** 2)) + f * (e1 - e2) / (fs * (1 + (f / fs) ** 2))
            re = (e0 - e1) / (1 + (f / fp) ** 2) + (e1 - e2) / (1 + (f / fs) ** 2) + e2
            itu = 0.819 * f / (im * (1 + ((2 + re) / im) ** 2))
            mine = 1e3 * volumes.fog(1.0, celsius).loss_db(f * 1e9)
            out["fog"].append([f, celsius, round(float(mine), 3), round(float(itu), 3)])
            print(f"      {f:5d} {celsius:4.0f}   {mine:8.3f} {itu:8.3f}")
    r = np.array(out["rain"])
    d = dB(r[:, 2:4] / r[:, 4:6]) / dB(np.e) * 100
    out["rain_difference_percent"] = {f"{int(f)} GHz": [round(float(d[r[:, 0] == f].min())), round(float(d[r[:, 0] == f].max()))] for f in np.unique(r[:, 0])}
    print(out["rain_difference_percent"])
    return out


# --------------------------------------------------------------------------- #
# random walks
# --------------------------------------------------------------------------- #
DEPTHS = (1.0, 3.0, 6.0, 10.0, 15.0)
CASES = {"narrow lobe, narrow beam": (0.441, 0.95, 0.95, 18, 10), "narrow lobe, wide beam": (0.441, 0.95, 0.95, 18, 40),
         "mostly in all directions": (0.498, 0.5, 0.25, 2, 10), "wide lobe": (0.56, 0.75, 0.95, 78, 10)}


def _transfer(name):
    k, w, a, b, bw = CASES[name]
    half, D, fc, rays, tx = 40.0, 2000.0, 28e9, 300, np.array([-2000.0, 0, 1000])
    sc = Scene()
    sc.ground_plane = False
    sc.add_volume(volumes.Volume.box(volumes.Medium("fitted", volumes.Fitted(k, w, a, b)), (0, -half, 1000 - half), (45, half, 1000 + half)))
    rng, A = np.random.default_rng(1), []
    for seed in range(6):
        rt = RayTracer(sc, max_depth=0, diffraction=False, ground=False, volume_walks=5000, volume_rays=rays, seed=seed)
        yz, row = rng.uniform(-half / 4, half / 4, (6, 2)), []
        for z in DEPTHS:
            rx = np.c_[np.full(len(yz), z), yz + [0, 1000]]
            p = rt.trace(tx, rx, fc)
            angle = np.arccos(np.clip(p.doa @ np.array([-1.0, 0, 0]), -1, 1))
            g = np.where(p.valid, p.path_gain(), 0) * np.exp(-(angle / (0.6 * np.deg2rad(bw))) ** 2)
            row.append(g.sum(1).mean() / (SPEED_OF_LIGHT / fc / (4 * np.pi * (D + z))) ** 2)
        A.append(row)
    A = np.array(A)
    return name, -dB(A.mean(0)), 100 * A.std(0) / A.mean(0) / np.sqrt(len(A) - 1), volumes.ret_loss(np.array(DEPTHS), k, w, a, b, bw)


def transfer(args):
    out = {}
    # power around a ball of particles that take up nothing: what goes in comes out
    n, R = 400, 500.0
    q = np.arange(n) + 0.5
    z, ph = 1 - 2 * q / n, np.pi * (1 + 5 ** 0.5) * q
    G = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
    c = np.array([0, 0, 1000.0])
    for name, k in (("thin", 0.05), ("dense", 0.8)):
        sc = Scene()
        sc.ground_plane = False
        sc.add_volume(volumes.Volume.ellipsoid(volumes.Medium("m", volumes.Fitted(k, 1.0, 0.5, 60)), c, 6.0))
        rt = RayTracer(sc, max_depth=0, diffraction=False, ground=False, volume_walks=6000, volume_rays=64)
        p = rt.trace(c, c + R * G, 10e9)
        total = np.where(p.valid, p.path_gain(), 0).sum(1).mean() / (SPEED_OF_LIGHT / 10e9 / (4 * np.pi * R)) ** 2
        out[f"power around a {name} cloud without loss"] = round(float(total), 3)
        print(f"power around a {name} cloud that takes up nothing: {total:.3f} of the power sent")
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, walks, noise, itu in pool.map(_transfer, CASES):
            out[name] = dict(depth_m=list(DEPTHS), walks_db=[round(float(x), 2) for x in walks], itu_db=[round(float(x), 2) for x in itu],
                             noise_percent=[round(float(x)) for x in noise])
            print(f"{name:26s} walks {np.round(walks, 1)}  ITU-R P.833-10 {np.round(itu, 1)} dB, noise {np.round(noise).astype(int)} %")
    return out


# --------------------------------------------------------------------------- #
# trees
# --------------------------------------------------------------------------- #
def species(args):
    """Loss per metre: measured on twelve species and computed from leaves and branches."""
    kinds = {"in leaf": volumes.oak(), "out of leaf": volumes.oak(False), "conifer": volumes.conifer()}
    rows = []
    for name, seasons in volumes._p833().items():
        for season, table in seasons.items():
            for f, _, _, w, k in table:
                kind = "conifer" if name in ("korean pine", "himalayan cedar") else season
                o = kinds[kind].optics(f * 1e9)
                rows.append((f, name, kind, k * 4.343, w, o.extinction * 4.343, o.albedo))
    out = dict(points=[[f, n, k] + [round(float(x), 3) for x in v] for f, n, k, *v in sorted(rows)], bands=[])
    for kind in kinds:
        for lo, hi in ((1, 3), (3, 6), (10, 13), (30, 65)):
            q = [r for r in rows if r[2] == kind and lo <= r[0] < hi]
            if q:
                m = np.array([r[3] for r in q])
                c = np.array([r[5] for r in q])
                out["bands"].append([kind, lo, hi, len(q), round(float(np.median(m)), 2), round(float(m.min()), 2), round(float(m.max()), 2), round(float(np.median(c)), 2)])
                print(f"{kind:12s} {lo:3d}-{hi:3d} GHz, {len(q):2d} fits: measured {np.median(m):.2f} dB/m ({m.min():.2f} to {m.max():.2f}), computed {np.median(c):.2f}")
    f = np.geomspace(1, 100, 21)
    out["curves"] = dict(f=[round(float(x), 3) for x in f], **{k: [round(float(m.optics(x * 1e9).extinction * 4.343), 3) for x in f] for k, m in kinds.items()})
    return out


def _wood(seed, needles=0.3, per_hectare=350.0, X=130.0, Y=50.0, n_rx=36, fc=28e9):
    """Loss beyond free space at places in a forest of single conifers, for a horn of 15 degrees at both ends that point at each other."""
    rng = np.random.default_rng(seed)
    sc, m, feet = Scene(), volumes.conifer(needles), []
    for _ in range(rng.poisson(per_hectare * X * Y / 1e4)):
        height, width = rng.uniform(8, 14), rng.uniform(3, 5.5)
        feet.append((rng.uniform(0, X), rng.uniform(-Y / 2, Y / 2)))
        sc.add_tree(feet[-1], height=height, width=width, crown_base=1.0, medium=m, shape="cone")
    tx, rx = np.array([-15.0, 0, 2.0]), np.c_[rng.uniform(2, X, n_rx), rng.uniform(-8, 8, n_rx), np.full(n_rx, 1.6)]
    rx = rx[np.min(np.linalg.norm(rx[:, None, :2] - np.array(feet)[None], axis=2), 1) > 0.35]        # not inside a trunk
    depth = sum(v.depth(tx, rx) for v in sc.volumes.values())
    p = RayTracer(sc, max_depth=1, volume_walks=3000, volume_rays=96, seed=seed).trace(tx, rx, fc)
    u = (tx - rx) / np.linalg.norm(tx - rx, axis=1)[:, None]

    def horn(d, u):
        angle = np.arccos(np.clip(np.einsum("rpi,ri->rp", np.nan_to_num(d), u), -1, 1))
        return np.maximum(np.exp(-4 * np.log(2) * (angle / np.deg2rad(15)) ** 2), 1e-3)
    g, fs = np.where(p.valid, p.path_gain(), 0), free_space(tx, rx, fc)
    return depth, fs - dB(g.sum(1)), fs - dB((g * horn(p.doa, u) * horn(p.dod, -u)).sum(1))


def forest(args):
    with ProcessPoolExecutor(args.jobs) as pool:
        depth, omni, horns = (np.concatenate(x) for x in zip(*pool.map(_wood, range(1, 5))))
    fit_b = lambda d: 38.04 * (1 - np.exp(-4.47 * d / 38.04))     # noqa: E731
    fit_a = lambda d: np.where(d < 14, 2.39 * d, 14 * 2.39 + 0.12 * (d - 14))     # noqa: E731
    out = dict(loss_db_per_m=round(volumes.conifer().loss_db(28e9), 2), points=[[round(float(x), 1) for x in r] for r in zip(depth, omni, horns)], bins=[])
    print("metres of foliage, places: computed with horns (spread), without direction; published fits A-I, B")
    for lo, hi in ((0.5, 6), (6, 10), (10, 20), (20, 30), (30, 45), (45, 70)):
        q = (depth >= lo) & (depth < hi)
        if q.any():
            row = [round(float(x), 1) for x in (depth[q].mean(), horns[q].mean(), horns[q].std(), omni[q].mean(), fit_a(depth[q]).mean(), fit_b(depth[q]).mean())]
            out["bins"].append([lo, hi, int(q.sum())] + row)
            print(f"{row[0]:6.1f} m {q.sum():3d}:  {row[1]:5.1f} ({row[2]:4.1f})  {row[3]:5.1f}    {row[4]:5.1f}  {row[5]:5.1f} dB")
    return out


def _sway(speed):
    """Mean loss, spread (dB) and seconds to half the correlation of a 40 GHz link behind trees in the wind."""
    fc, T, u, rows = 40e9, np.arange(0, 6, 0.04), np.array([1.0, 0, 0]), []
    for width in (2.8, 5.0):
        for seed in range(3):
            sc = Scene()
            sc.add_tree((15, 0), height=6, width=width, crown_base=0.5, wind=speed, trunk_radius=0)
            rt = RayTracer(sc, max_depth=0, volume_rays=96, seed=seed)
            level = []
            for p in rt.trace_series((0, 0, 3.0), [[30.0, 0, 3.0]], fc, T):
                v = p.valid[0]
                angle = [np.arccos(np.clip(x[0, v] @ y, -1, 1)) for x, y in ((p.dod, u), (p.doa, -u))]
                g = np.exp(-2 * np.log(2) * (angle[0] ** 2 + angle[1] ** 2) / np.deg2rad(20) ** 2)            # antennas of 20 degrees
                level.append(abs(np.sum(p.a[0, v, 0, 0] * g * np.exp(-2j * np.pi * fc * p.delay[0, v]))))
            level = np.array(level)
            x = level - level.mean()
            r = np.array([np.mean(x[:len(x) - q] * x[q:]) for q in range(60)]) / max(x.var(), 1e-30)
            rows.append((free_space(np.zeros(3), [[30.0, 0, 0]], fc)[0] - 2 * dB(level).mean(), 2 * dB(level).std(), 0.04 * int(np.argmax(r < 0.5))))
    return np.mean(rows, 0)


def wind(args):
    speeds = (2, 5, 10, 15, 20)
    out = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for v, (mean, spread, half) in zip(speeds, pool.map(_sway, speeds)):
            out.append([v, round(float(mean), 1), round(float(spread), 2), round(float(half), 2), v / 4])
            print(f"wind {v:2d} m/s: loss {mean:4.1f} dB, spread {spread:.2f} dB, ITU-R P.833-10 eq. (57) {v / 4:.2f} dB, half correlation after {half:.2f} s")
    return dict(speed_loss_spread_time_itu=out)


# --------------------------------------------------------------------------- #
# one year of a 38 GHz link
# --------------------------------------------------------------------------- #
COUNTERS = ("P40", "P41", "P22", "P21", "P20")
ALONG = np.array([402.7, 402.7, 678.8, 1484.3, 1838.3])                       # metres from site 1, from the coordinates
LENGTH, MOST = 1850.0, 28.0                                                   # metres; dB of loss that the receivers can still show
CHANNELS = ((38.6575, "H"), (38.6505, "V"), (37.3975, "H"), (37.3905, "V"))    # GHz; the first two from site 1 to 5
EDGES = np.cumsum(np.r_[0, [0.125] * 10, [0.25] * 5, [0.5] * 5, [1.0] * 5])    # mm, size classes of the counters
SIZE, WIDTH = ((EDGES[1:] + EDGES[:-1]) / 2)[:22], np.diff(EDGES)[:22]


def archive():
    f = CACHE / "Common_dataset.zip"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        print("downloading the recordings of the link (343 MB) ...")
        part = f.with_suffix(".part")
        urllib.request.urlretrieve(LINK, part)
        part.rename(f)
    return f


def _number(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def _day(job):
    """One day per minute: loss of the four channels, drops per m3 and mm at five places, one gauge, temperature."""
    path, day = job
    ymd = day.replace("-", "")
    link, count = np.zeros((1440, 4)), np.zeros((1440, 4))
    drops, records = np.zeros((1440, 5, 22)), np.zeros((1440, 5))
    gauge, warm = np.zeros(1440), {}
    minute = lambda s: 60 * int(s[11:13]) + int(s[14:16])     # noqa: E731
    with zipfile.ZipFile(path) as z:
        def lines(name):
            try:
                return z.read("Raw_datafiles/" + name).decode("latin1").splitlines()
            except KeyError:
                return []
        for row in lines(f"CML/CML_{ymd}.dat")[1:]:
            q = [x.strip() for x in row.split('"')[1::2]]
            if len(q) >= 9:
                v = np.array([_number(x) for x in q[1:9]])
                loss = v[0::2] - v[1::2]
                ok = np.isfinite(loss) & (v[1::2] > -95)
                link[minute(q[0])] += np.where(ok, loss, 0)
                count[minute(q[0])] += ok
        for i, c in enumerate(COUNTERS):
            for row in lines(f"Disdrometers/{c}/{c[1:]}_ascii_{ymd}.dat"):
                q = row.split('"')[1::2]
                n = np.array([_number(x) for x in q[18].split(",")[:22]]) if len(q) > 18 else np.zeros(0)
                if len(n) == 22 and np.isfinite(n).all():
                    drops[minute(q[0]), i] += np.where(n > -9, 10 ** np.minimum(n, 8), 0)
                    records[minute(q[0]), i] += 1
        for q in list(csv.reader(io.StringIO("\n".join(lines(f"Rain_gauges/RG03/RG03_{day}.dat")))))[1:]:
            gauge[minute(q[0])] = np.nan_to_num(_number(q[3]))
        for row in lines(f"MeteoSwiss_weather_stations/Kloten/Kloten_{day}.dat")[1:]:
            q = [x.strip('" ') for x in row.split(",")]
            if len(q) > 2:
                warm[minute(q[1])] = _number(q[2])
    with np.errstate(invalid="ignore"):
        link, drops = link / count, drops / records[..., None]
    t = np.interp(np.arange(1440), sorted(warm), [warm[k] for k in sorted(warm)]) if warm else np.full(1440, np.nan)
    return link.astype(np.float32), drops.astype(np.float32), gauge.astype(np.float32), t.astype(np.float32)


def _class_loss(job):
    """dB per km for one drop per m3 in each size class."""
    f, pol, celsius = job
    water = functools.partial(dielectrics.water, temperature_c=celsius)
    one = [particles.Drops(np.eye(22)[i] / (WIDTH * 1e-3), water, particles.drop_axis_ratio, classes=(SIZE * 1e-3, WIDTH * 1e-3)) for i in range(22)]
    return [1e3 * o.optics(f * 1e9).loss_db(pol) for o in one]


def link(args, series=None):
    first, days = dt.date(2011, 3, 18), 369
    path = args.link or archive()
    dates = [str(first + dt.timedelta(i)) for i in range(days)]
    with ProcessPoolExecutor(args.jobs) as pool:
        L, N, G, T = (np.concatenate(x) for x in zip(*pool.map(_day, [(path, d) for d in dates], chunksize=8)))
        jobs = [(f, p, c) for c in (5.0, 15.0, 25.0) for f, p in CHANNELS]
        table = np.array(list(pool.map(_class_loss, jobs))).reshape(3, 4, 22)
    have = np.isfinite(N[:, :, 0])
    N = np.nan_to_num(N)
    speed = np.maximum(9.65 - 10.3 * np.exp(-0.6 * SIZE), 0.1)
    rate = 6e-4 * np.pi * (N * SIZE ** 3 * speed * WIDTH).sum(2)                # mm/h at each counter
    wet = np.nonzero((rate > 0.1).any(1))[0]
    events, rows, minutes = np.split(wet, np.nonzero(np.diff(wet) > 60)[0] + 1), [], []
    clock = lambda i: f"{dates[i // 1440]} {i % 1440 // 60:02d}:{i % 60:02d}"     # noqa: E731
    for e in events:
        s = slice(e[0], e[-1] + 1)
        total, counted = float(G[s].sum()), rate[s].sum(0) / 60
        # rain, not snow; and counters that ran all the time and agree with the rain gauge within a factor of 1.5
        good = (have[s].mean(0) > 0.95) & (np.abs(np.log(np.maximum(counted, 1e-3) / max(total, 1e-3))) < np.log(1.5))
        if total < 4 or good.sum() < 2 or not np.nanmin(T[s]) >= 4:
            continue
        before = L[max(e[0] - 180, 0):max(e[0] - 10, 1)]
        if np.isfinite(before).sum(0).min() < 30:
            continue
        base = np.nanmedian(before, 0)
        M = L[s] - base
        alive = np.isfinite(base) & (np.ptp(np.nan_to_num(M), 0) > 0.5)         # one direction stood still for weeks
        on = (np.nan_to_num(M[:, alive], nan=99) < MOST).all(1) if alive.any() else np.zeros(len(M), bool)
        if on.sum() < 60:
            continue
        # every place of the way takes the drops of the nearest counter
        x = np.unique(ALONG[good])
        cuts, w = np.r_[0, (x[1:] + x[:-1]) / 2, ALONG[-1]], np.zeros(5)
        for i, q in enumerate(x):
            here = good & (ALONG == q)
            w[here] = (cuts[i + 1] - cuts[i]) / ALONG[-1] / here.sum()
        t = np.clip((np.nanmean(T[s]) - 5) / 10, 0, 2)
        loss = (1 - t % 1) * table[int(t)] + t % 1 * table[min(int(t) + 1, 2)]
        S = np.einsum("p,tpi,i,ci->tc", w, N[s], WIDTH, loss) * LENGTH / 1e3
        five = lambda y: np.array([y[i:i + 5].mean(0) for i in range(0, len(y) - 4, 5)])     # noqa: E731
        mean_rate = rate[s] @ w
        q = on & (mean_rate > 1)
        if q.sum() < 20:
            continue
        shields = dates[e[0] // 1440] >= "2011-10-06"
        for a, b in ((0, 1), (2, 3)):
            if alive[a] and alive[b]:
                minutes.append(np.c_[np.full(on.sum(), shields), M[on][:, [a, b]], S[on][:, [a, b]]])
        r = dict(start=clock(e[0]), minutes=int(len(M)), rain_mm=round(total, 1), shields=shields,
                 temperature=round(float(np.nanmean(T[s])), 1), counters=[c for c, g in zip(COUNTERS, good) if g], channels={})
        for c in np.nonzero(alive)[0]:
            fit = np.polyfit(S[q, c], M[q, c], 1)
            r["channels"][f"{CHANNELS[c][0]:g} {CHANNELS[c][1]}"] = dict(
                correlation=round(float(np.corrcoef(five(M[on, c]), five(S[on, c]))[0, 1]), 3), slope=round(float(fit[0]), 2), offset_db=round(float(fit[1]), 2),
                mean_measured=round(float(M[q, c].mean()), 2), mean_computed=round(float(S[q, c].mean()), 2),
                largest_measured=round(float(np.nanmax(M[:, c])), 1), largest_computed=round(float(S[:, c].max()), 1))
        rows.append(r)
        if series is not None and r["start"][:10] in series:
            series[r["start"][:10]] = dict(start=r["start"], measured=M, computed=S, rate=mean_rate, alive=alive)
    out = dict(events=rows, bins=[])
    m = np.concatenate(minutes)
    print("computed loss, measured without and with rain shields (dB); computed and measured difference of H and V without shields")
    for lo, hi in ((0.25, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 14), (14, 28)):
        q = (m[:, 3] >= lo) & (m[:, 3] < hi)
        a, b = m[q & (m[:, 0] == 0)], m[q & (m[:, 0] == 1)]
        row = [lo, hi, len(a), len(b)] + [round(float(x), 2) for x in (a[:, 3].mean(), a[:, 1].mean(), a[:, 1].std(), b[:, 3].mean() if len(b) > 20 else np.nan,
                                                                        b[:, 1].mean() if len(b) > 20 else np.nan, (a[:, 3] - a[:, 4]).mean(), (a[:, 1] - a[:, 2]).mean())]
        out["bins"].append([None if x != x else x for x in row])
        print(f"{lo:5.2f}-{hi:5.2f}: {row[4]:5.2f} {row[5]:5.2f} (spread {row[6]:4.2f}, {len(a)} min)   {row[7]:5.2f} {row[8]:5.2f} ({len(b)} min)   {row[9]:5.2f} {row[10]:5.2f}")
    for shields in (False, True):
        v = [c for r in rows if r["shields"] == shields for c in r["channels"].values()]
        n = sum(r["shields"] == shields for r in rows)
        med = {k: round(float(np.median([c[k] for c in v])), 2) for k in ("correlation", "slope", "offset_db")}
        out["with shields" if shields else "without shields"] = dict(events=n, **med)
        print(f"antennas {'with' if shields else 'without'} rain shields, {n} rain events: median correlation {med['correlation']}, "
              f"slope {med['slope']}, constant part (wet antennas) {med['offset_db']} dB")
    for r in rows:
        c = r["channels"].get("37.3975 H") or next(iter(r["channels"].values()))
        print(r["start"], f"{r['rain_mm']:5.1f} mm, correlation {c['correlation']:.2f}, largest loss {c['largest_measured']:5.1f} measured {c['largest_computed']:5.1f} computed, "
              f"slope {c['slope']:.2f}, constant {c['offset_db']:.2f} dB")
    return out


def web(args):
    bench = json.loads(args.json.read_text())
    series = {"2011-07-07": None, "2011-12-02": None}
    link(args, series)
    out = {k: bench[k] for k in ("particles", "weather", "transfer", "species", "forest", "wind")}
    out["link"] = {k: v for k, v in bench["link"].items()}
    out["series"] = {}
    for day, s in series.items():
        c = 2 if not s["alive"][0] else 0
        out["series"][day] = dict(start=s["start"], channel=f"{CHANNELS[c][0]:g} GHz", rate=[round(float(x), 1) for x in s["rate"]],
                                  measured=[[None if not np.isfinite(x) else round(float(x), 2) for x in s["measured"][:, j]] for j in (c, c + 1)],
                                  computed=[[round(float(x), 2) for x in s["computed"][:, j]] for j in (c, c + 1)])
    out["notice"] = ("Measured rain events: A. Spackova et al., Earth Syst. Sci. Data 13, 4219-4240, 2021, data doi:10.5281/zenodo.4923125, CC BY 4.0, "
                     "averaged over minutes. Tree parameters: ITU-R P.833-10, Tables 5 to 8 and eq. (57).")
    args.web.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", args.web, args.web.stat().st_size, "bytes")


def main():
    parts = {"particles": one_particle, "weather": weather, "transfer": transfer, "species": species, "forest": forest, "wind": wind, "link": link}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--json", type=Path)
    p.add_argument("--web", type=Path, help="write the data file of the website")
    p.add_argument("--link", type=Path, help="Common_dataset.zip, if it is already here")
    p.add_argument("--jobs", type=int, default=4, help="processes at the same time")
    args = p.parse_args()
    if args.web:
        return web(args)
    for name in args.part or parts:
        t = time.time()
        print(f"--- {name}")
        r = parts[name](args)
        print(f"({time.time() - t:.0f} s)")
        if args.json:
            d = json.loads(args.json.read_text()) if args.json.exists() else {}
            d[name] = r
            args.json.write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    main()
