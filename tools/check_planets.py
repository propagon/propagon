"""Checks of 8.0: antennas on layered ground, waves over hills and round worlds, the Moon and Mars.

    python tools/check_planets.py exact        # flat ground and balls, against exact solutions
    python tools/check_planets.py hills        # rugged ground, against the exact field (waves in all directions)
    python tools/check_planets.py shadows      # deep behind real hills of the Moon, against the exact field, and from either end
    python tools/check_planets.py joined       # the ray tracer over hills: from either end, and against plain rays
    python tools/check_planets.py sites        # real hills of the Moon and Mars, against the formula of ITU-R P.526
    python tools/check_planets.py resolution   # how fine a height map must be
    python tools/check_planets.py coverage     # maps of 8 x 8 km around a mast at the south pole and in the Apollo 17 valley
    python tools/check_planets.py echoes       # what the slopes throw back, against the wave over the ground
    python tools/check_planets.py p2170        # the ITU model of the Moon against waves over real ground
    python tools/check_planets.py maps         # independent height maps of the same places
    python tools/check_planets.py warmth       # the Moon as radio telescopes see it
    python tools/check_planets.py air          # what the air and the dust of Mars take
    python tools/check_planets.py relays       # planned relay satellites over the south pole of the Moon
    python tools/check_planets.py atlas --data pe_reference.json   # the reference calculation of LunarRF, an atlas of the south pole of the Moon
    python tools/check_planets.py apollo --data a17.json     # measured: the radio experiment of Apollo 17 (1972)
    python tools/check_planets.py denmark --data hills.json  # measured: 10 km of road in Denmark at 970 MHz

Each prints a table and, with ``--json FILE``, updates its entry in the file; ``--web FILE`` does
the same with the curves for the website. ``sites``, ``resolution``, ``coverage``, ``echoes``, ``p2170``, ``maps`` and
``relays`` download parts of public height maps.

``pe_reference.json`` is in the data that LunarRF publishes (arXiv:2610.34554, CC BY 4.0, folder figures/validation).
The two sets of measurements are not part of the package, because the papers that print them do
not allow copies. ``a17.json``: ``{"4.0V": [[distance in m, level in dB, 1.0], ...], ...}`` with the
components V, H and E at 1.0, 2.1, 4.0, 8.1 and 16.0 MHz, read from the figures of arXiv:2611.38758
(last number 0: not used). ``hills.json``: ``hjorringvej`` with ``[distance in m, height in m]`` from
Fig. 3 of arXiv:2603.02529 and ``measured`` with ``[distance in m, path loss in dB]`` from Fig. 11 of
arXiv:2611.32698; the measurement is that of Hviid et al., IEEE Trans. Antennas Propag. 43, 1995.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import exact_ground
import numpy as np

import propagon as pg
from propagon import fullwave as fw
from propagon import planets as pp
from propagon.fullwave.ground import _free_field
from propagon.fullwave.mie import sphere_dipole
from propagon.itu.path_profile import PathProfile, delta_bullington
from propagon.terrain import Terrain

C = pg.SPEED_OF_LIGHT
SOIL = 3 - 0.03j


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-30))


def rms(e):
    return round(float(np.sqrt(np.mean(np.square(e)))), 2) if np.size(e) else None


# --------------------------------------------------------------------------- #
def _dipole(lam):
    """Point sources on a line that send like a short upright wire."""
    angle, at = np.linspace(0, np.pi / 2, 200), np.array([0, 0.125, 0.25, 0.375])
    A = np.where(at == 0, 1, 2) * np.cos(2 * np.pi * at * np.sin(angle)[:, None])
    c = np.linalg.lstsq(A, np.cos(angle), rcond=None)[0]
    return [(0, c[0])] + [(s * q * lam, w) for q, w in zip(at[1:], c[1:]) for s in (1, -1)]


def exact(fc=1e9):
    """Flat ground (Sommerfeld's integrals) and balls (Mie's series) at 1 GHz."""
    lam, k, dry = C / fc, 2 * np.pi * fc / C, fw.LayeredGround([(SOIL, None)])
    out, web = {}, {}
    for kind, soil, ht, hr in (("flat", dry, 5.0, 1.5), ("flat", dry, 0.6, 0.3), ("flat sea water", fw.LayeredGround([(70 - 90j, None)]), 5.0, 1.5)):
        r = np.geomspace(2.4 * ht, 1000, 60)
        pts = np.c_[r, 0 * r, 0 * r + hr]
        for pol, ax, el in (("vertical", (0, 0, 1.0), _dipole(lam)), ("horizontal", (0, 1.0, 0), ((0, 1),))):
            E, H = soil.field(fc, (0, 0, ht), ax, pts)
            Ef, Hf = _free_field(k, pts - [0, 0, ht], np.array(ax))
            want = H[:, 1] / Hf[:, 1] if pol == "vertical" else E[:, 1] / Ef[:, 1]
            got = fw.TerrainWave([0, 1200.0], [0, 0], fc, ht, ground=soil, elements=el).field(r, hr, pol)
            if pol == "vertical":
                got = got / np.cos(np.arctan2(hr - ht, r))
            out[f"{kind}, {ht:g} m to {hr:g} m, {pol}"] = dict(rms_db=rms(db(got) - db(want)), worst_field=round(float(np.abs(got - want).max()), 3))
    for a, ht, hr in ((60.0, 3.0, 1.0), (200.0, 3.0, 1.0), (200.0, 0.5, 0.3)):
        d = np.linspace(6, 0.5 * a, 40)
        turn = d / a
        src, obs = np.array([0, 0, a + ht]), np.c_[(a + hr) * np.sin(turn), 0 * d, (a + hr) * np.cos(turn)]
        r, horizon = np.linalg.norm(obs - src, axis=1), np.sqrt(2 * a * ht) + np.sqrt(2 * a * hr)
        for pol, ax, el in (("vertical", (0, 0, 1.0), _dipole(lam)), ("horizontal", (0, 1.0, 0), ((0, 1),))):
            E = sphere_dipole(a, fc, src, obs, ax, SOIL)
            want = db((np.linalg.norm(E, axis=1) if pol == "vertical" else np.abs(E[:, 1])) * r)
            got = db(fw.TerrainWave([0, 0.6 * a], [0, 0], fc, ht, ground=dry, radius=a, elements=el).field(d, hr, pol)) - 10 * np.log10(np.sin(turn) / turn)
            see, dark = d < horizon, (d >= horizon) & (want > -60)
            out[f"ball of {a:g} m, {ht:g} m to {hr:g} m, {pol}"] = dict(seen_rms_db=rms((got - want)[see]), shadow_rms_db=rms((got - want)[dark]),
                                                                        horizon_m=round(float(horizon), 1))
            web[f"{a:g} {ht:g} {pol}"] = dict(d=d.round(2).tolist(), exact=want.round(2).tolist(), ours=got.round(2).tolist(), horizon=round(float(horizon), 1))
    for k_, v in out.items():
        print(f"{k_:44s}", v)
    return dict(fc_ghz=fc / 1e9, permittivity=[SOIL.real, SOIL.imag], cases=out, _web=web)


# --------------------------------------------------------------------------- #
class _Plain(fw.TerrainWave):
    """The same surface impedance at every angle and no spreading to the sides, as in the exact solution."""
    soil = SOIL

    def _impedance(self):
        return np.stack([np.full(self.panels, v) for v in (np.sqrt(self.soil - 1) / self.soil, np.sqrt(self.soil - 1))])

    def visible(self, x, z):
        return np.zeros(np.shape(x), bool)


def hills(fc=1e9):
    """60 m of rugged ground at 1 GHz. The waves of the package run only forward."""
    imp, out, web = (np.sqrt(SOIL - 1) / SOIL, np.sqrt(SOIL - 1)), {}, {}
    for seed, amp in ((1, 0.5), (2, 0.5), (1, 1.0), (2, 1.0)):
        rng = np.random.default_rng(seed)
        x = np.arange(-8.0, 64.01, 1.0)
        z = sum(amp * L / 12 * np.sin(2 * np.pi * x / L + rng.uniform(0, 2 * np.pi)) * rng.uniform(0.5, 1) for L in (7.0, 11.0, 17.0, 29.0, 43.0))
        z -= np.interp(0, x, z)
        steep = float(np.degrees(np.arctan(np.abs(np.diff(z)))).max())
        t = time.time()
        full, n = exact_ground.solve(exact_ground.ground(x, z), -7.0, 63.0, 6.0, fc, 2.0, imp, 8)
        r = np.linspace(4, 52, 241)
        want, t1 = full(r, 1.5), time.time() - t
        t = time.time()
        w = _Plain(x, z, fc, 2.0, ground=fw.LayeredGround([(SOIL, None)]))
        got, t2 = np.stack([w.field(r, 1.5, p) for p in ("vertical", "horizontal")]), time.time() - t
        see = fw.TerrainWave.visible(w, r, w.surface(r) + 1.5)

        def over(v, n=11):                                                     # power over 2 m
            return np.stack([10 * np.log10(np.convolve(np.abs(p) ** 2, np.ones(n) / n, "valid")) for p in v])
        e = db(got) - db(want)
        name = f"slopes up to {steep:.0f} degrees, ground {seed}"
        out[name] = dict(seen_rms_db=rms(e[:, see]), shadow_rms_db=rms(e[:, ~see]), over_2m_rms_db=rms(over(got) - over(want)),
                         mean_level_db=round(float(db(want).mean()), 1), unknowns=[w.panels, n], seconds=[round(t2, 2), round(t1, 1)])
        print(f"{name:40s}", out[name])
        web[f"{steep:.0f}"] = dict(x=r[::2].round(2).tolist(), z=w.surface(r[::2]).round(2).tolist(), exact=db(want[0, ::2]).round(2).tolist(), ours=db(got[0, ::2]).round(2).tolist())
    return dict(fc_ghz=fc / 1e9, cases=out, _web=web)


class _Dry(_Plain):
    soil = exact_ground.SOIL


def shadows():
    """16 steep slices of the Moon with the exact field (``tests/data/exact_hills.npz``) down to 93 dB below free space, and links over a mountain from either end."""
    data, out = np.load(Path(__file__).parents[1] / "tests/data/exact_hills.npz"), {}
    names, limits = sorted({k.rsplit("/", 1)[0] for k in data.files}), ((-30, 40), (40, 60), (60, 80), (80, 100))
    for group in sorted({n.split("/")[0] for n in names}):
        for detail in (0.2, 0.15, 0.1, 0.075, 0.05):
            e, t = [], time.time()
            mine = [n for n in names if n.startswith(group + "/")]
            for n in mine:
                x, z, r, loss, (fc, ht, hr, radius) = *(data[f"{n}/{v}"] for v in ("x", "z", "r", "loss_db")), data[f"{n}/setup"][:4]
                k = (x >= 0) & (x < r.max() + 16)
                w = _Dry(x[k], z[k], fc, ht, ground=fw.LayeredGround([(_Dry.soil, None)]), detail=detail, radius=radius or None)
                e.append(np.stack([loss, [w.loss_db(r, hr, p) - q for p, q in zip(("vertical", "horizontal"), loss)]]).reshape(2, -1))
            loss, e = np.concatenate(e, 1)
            row = out.setdefault(group, dict(slices=len(mine))).setdefault(f"detail {detail:g}", {})
            for a, b in limits:
                k = (loss >= a) & (loss < b)
                if k.any():
                    row[f"{max(a, 0)} to {b} dB"] = dict(places=int(k.sum()), median_db=round(float(np.median(e[k])), 2), rms_db=rms(e[k]), worst_db=round(float(np.abs(e[k]).max()), 1))
            row["per_slice_ms"] = round(1000 * (time.time() - t) / len(mine))
            print(f"{group:50s} {detail:<6g}", " | ".join(f"{k}: {v['rms_db']} rms, {v['worst_db']} at most" for k, v in row.items() if k != "per_slice_ms"))
    name = "450 MHz/apollo17_210_322"
    n, worst = exact_ground.again(name, data)
    out["solved again"] = dict(slice=name, points=n, largest_difference_db=round(worst, 3))
    print("solved again", out["solved again"])
    # the shadow of balls of 60 to 500 m radius, against the exact series, which has nothing in common with the equation of TerrainWave
    for detail in (0.1, 0.05):
        E, W = [], []
        for fc, a, ht, hr, far in ((0.45e9, 60.0, 3.0, 1.0, 1.3), (0.45e9, 500.0, 3.0, 1.0, 0.6), (1e9, 60.0, 3.0, 1.0, 1.0), (1e9, 200.0, 3.0, 1.0, 0.7),
                                   (1e9, 200.0, 0.5, 0.3, 0.6), (2.4e9, 100.0, 3.0, 1.0, 0.8)):
            d = np.linspace(np.sqrt(2 * a * ht) + np.sqrt(2 * a * hr), far * a, 80)
            turn, src = d / a, np.array([0, 0, a + ht])
            obs = np.c_[(a + hr) * np.sin(turn), 0 * d, (a + hr) * np.cos(turn)]
            for pol, ax, el in (("vertical", (0, 0, 1.0), _dipole(C / fc)), ("horizontal", (0, 1.0, 0), ((0, 1),))):
                F = sphere_dipole(a, fc, src, obs, ax, SOIL)
                W.append(-db((np.linalg.norm(F, axis=1) if pol == "vertical" else np.abs(F[:, 1])) * np.linalg.norm(obs - src, axis=1)))
                w = fw.TerrainWave([0, (far + 0.1) * a], [0, 0], fc, ht, ground=fw.LayeredGround([(SOIL, None)]), radius=a, elements=el, detail=detail)
                E.append(10 * np.log10(np.sin(turn) / turn) - db(w.field(d, hr, pol)) - W[-1])
        E, W = np.concatenate(E), np.concatenate(W)
        row = out.setdefault("behind a ball", {})[f"detail {detail:g}"] = {
            f"{a} to {b} dB": dict(places=int(k.sum()), median_db=round(float(np.median(E[k])), 2), rms_db=rms(E[k]), worst_db=round(float(np.abs(E[k]).max()), 1))
            for a, b in ((0, 40), (40, 60), (60, 70), (70, 80), (80, 90), (90, 100)) for k in ((W >= a) & (W < b),) if k.any()}
        print(f"{'behind a ball':50s} {detail:<6g}", " | ".join(f"{k}: {v['rms_db']} rms, {v['worst_db']} at most" for k, v in row.items()))
    # the same links from either end: up to 2 km over the South Massif of Apollo 17, from 10 m above the ground to 1.5 m, at 450 MHz
    soil, R, rng, e = pp.lunar_soil(26), pp.MOON.effective_radius, np.random.default_rng(1), []

    def loss(x, z, a, b, ht, hr):
        """From point ``a`` of the line to the points ``b``, all on one side of it, with 80 m of ground beyond both ends."""
        side = 1 if b[0] > a else -1
        i = np.arange(a - 4 * side, b.max() + 5 if side > 0 else b.min() - 5, side)
        w = fw.TerrainWave(side * (x[i] - x[a]), z[i], 0.45e9, ht, ground=soil, radius=R)
        return np.stack([w.loss_db(np.abs(x[b] - x[a]), hr, p) for p in ("vertical", "horizontal")])
    for azimuth in np.arange(8) * 45.0:
        x, z = pp.fetch_profile("moon", (20.02, 30.55), azimuth=azimuth, length=6000.0, spacing=20.0, source="moon-59m")
        for a in rng.integers(10, len(x) - 110, 3):
            b = np.arange(a + 10, a + 100)
            there = loss(x, z, a, b, 10.0, 1.5)
            for low, high in limits[1:]:
                near = np.flatnonzero((there[0] >= low) & (there[0] < high))
                for j in rng.permutation(near)[:2]:
                    e.append([there[:, j], loss(x, z, b[j], np.array([a]), 1.5, 10.0)[:, 0]])
    e = np.array(e)
    mean, apart = e.mean(1).ravel(), (e[:, 0] - e[:, 1]).ravel()
    out["from either end"] = {f"{a} to {b} dB": dict(links=int(k.sum()), rms_db=rms(apart[k]), worst_db=round(float(np.abs(apart[k]).max()), 1))
                              for a, b in limits[1:] for k in ((mean >= a) & (mean < b),) if k.any()}
    print("from either end", out["from either end"])
    return out


# --------------------------------------------------------------------------- #
def _land(rms_m, scale, size=400.0, step=4.0, seed=3):
    rng = np.random.default_rng(seed)
    n = int(size / step) + 1
    x = np.arange(n) * step - size / 2
    k = np.fft.fftfreq(n, step) * 2 * np.pi
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(k[None] ** 2 + k[:, None] ** 2) * scale ** 2 / 8)).real
    return Terrain(x, x, z * rms_m / z.std())


def _sum(p, i, k):
    v = p.valid[i]
    return (p.a[i, v] * np.exp(-1j * k * C * p.delay[i, v])[:, None, None]).sum(0)


def joined():
    """RayTracer(terrain_waves=True) over random hills."""
    out = {}
    ter, sc, fc = _land(6.0, 60.0), pg.Scene(), 1e9
    ter.add_to(sc, mesh=False)
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-170, 170, (12, 2)), rng.uniform(1.5, 4, 12)]
    pts[:, 2] += ter.height(pts[:, 0], pts[:, 1])
    rt, k, e, level = pg.RayTracer(sc, terrain_waves=True), 2 * np.pi * fc / C, [], []
    for a in range(11):
        there = rt.trace(pts[a], pts[a + 1:], fc)
        for j, b in enumerate(range(a + 1, 12)):
            A, B = _sum(there, j, k), _sum(rt.trace(pts[b], pts[a:a + 1], fc), 0, k)
            e.append(np.abs(db(np.diag(A)) - db(np.diag(B))))
            level.append(db(np.diag(A)) - db(C / fc / (4 * np.pi * np.linalg.norm(pts[a] - pts[b]))))
    e, level = np.array(e), np.array(level)
    out["there_and_back"] = dict(links=len(e), median_db=round(float(np.median(e)), 3), worst_above_minus_20_db=round(float(e[level > -20].max()), 2),
                                 worst_above_minus_40_db=round(float(e[level > -40].max()), 2))
    # a transmitter high above: solved from the transmitter, or from every receiver
    ter, sc = _land(8.0, 120.0, 2400.0, 8.0), pg.Scene()
    ter.add_to(sc, mesh=False)
    rx = np.c_[rng.uniform(-1000, 1000, (30, 2)), np.full(30, 2.0)]
    rx[:, 2] += ter.height(rx[:, 0], rx[:, 1])
    for high in (60.0, 400.0):
        tx = np.array([-1100.0, 300.0, float(ter.height(-1100, 300)) + high])
        A, B = (pg.RayTracer(sc, terrain_waves=dict(afar=v)).trace(tx, rx, fc) for v in (False, True))
        free = C / fc / (4 * np.pi * np.linalg.norm(rx - tx, axis=1))
        err = [np.abs(np.abs(np.diag(_sum(A, i, k))) - np.abs(np.diag(_sum(B, i, k)))).max() / free[i] for i in range(30)]
        out[f"from_the_receivers_{high:.0f}_m"] = dict(median_field=round(float(np.median(err)), 4), worst_field=round(float(np.max(err)), 3), seen=round(float(A.los().mean()), 2))
    # against plain rays on the triangles of the map
    ter, fc = _land(3.0, 80.0), 2.4e9
    g = np.arange(-190, 191, 10.0)
    tx = np.array([-120.0, 0, float(ter.height(-120, 0)) + 8])
    maps = []
    for mesh, kw in ((False, dict(terrain_waves=True)), (True, dict(max_depth=2))):
        sc = pg.Scene()
        ter.add_to(sc, mesh=mesh)
        t = time.time()
        maps.append(pg.RayTracer(sc, **kw).coverage(tx, g, g, 1.5, fc))
        maps[-1]["seconds"] = round(time.time() - t, 1)
    d, see = maps[1]["gain_db"] - maps[0]["gain_db"], maps[0]["los"]
    ok = np.isfinite(d)
    out["rays"] = dict(places=int(d.size), seen_mean_db=round(float(d[ok & see].mean()), 1), seen_spread_db=round(float(d[ok & see].std()), 1),
                       hidden_mean_db=round(float(d[ok & ~see].mean()), 1), hidden_spread_db=round(float(d[ok & ~see].std()), 1),
                       without_any_ray_percent=round(100 * float(np.mean(~ok)), 1), seconds_waves=maps[0]["seconds"], seconds_rays=maps[1]["seconds"])
    for k_, v in out.items():
        print(f"{k_:28s}", v)
    return out


# --------------------------------------------------------------------------- #
SITES = {
    "south pole of the Moon": ("moon", (-89.45, -137.3), "moon-south-5m", 5.0),
    "Apollo 17 valley": ("moon", (20.19, 30.77), "apollo17-1.5m", 3.0),
    "Gale crater on Mars": ("mars", (-4.59, 137.44), "gale-1m", 3.0),
}


def _formula(x, z, r, ht, hr, fc, radius):
    """Loss beyond free space by ITU-R P.526 (delta-Bullington)."""
    step, out = x[1] - x[0], []
    for d in r:
        n = int(round(d / step))
        out.append(delta_bullington(PathProfile(x[:n + 1] / 1000, z[:n + 1] - z[:n + 1].min()), ht, hr, fc / 1e9, radius / 1000)["total"])
    return np.array(out)


def _mean_loss(w, r, hr, over=20.0):
    """Loss beyond free space ``(polarization, r)``, from the mean power along 20 m."""
    near = (r[:, None] + (np.arange(16) / 16 - 0.5) * over).ravel()
    F = np.stack(w._radiate(near, hr + w.surface(near))).reshape(2, len(r), -1)
    return -10 * np.log10(np.mean(np.abs(F) ** 2, -1))


def sites(ht=5.0, hr=1.5):
    """4 km in eight directions from nine masts at each of three places, antennas 5 m and 1.5 m high: one mast in the middle and eight around it, 2 km apart.

    The masts differ by several dB, and one alone says little about a place: ``masts`` holds the lowest and the highest median of them. Lines that leave the map are left out."""
    from concurrent.futures import ThreadPoolExecutor
    out, web = {}, {}
    for name, (world, start, source, step) in SITES.items():
        w_, rows = pp._world(world), {}
        soil = pp.lunar_soil(26 if "Apollo" in name else 8) if world == "moon" else pp.martian_soil()
        steps = [(0, 0)] + [(n, e) for n in (-2000, 0, 2000) for e in (-2000, 0, 2000) if n or e]
        masts = [start if not (n or e) else tuple(pp.travel(world, start, np.degrees(np.arctan2(e, n)), np.hypot(n, e))) for n, e in steps]
        jobs = [(k, at, az) for k, at in enumerate(masts) for az in np.arange(8) * 45.0 + 10]

        def heights(job, name=name, world=world, step=step, source=source):
            try:
                return pp.fetch_profile(world, job[1], azimuth=job[2], length=4000, spacing=step, source=source)
            except ValueError:                                                         # outside the map
                return None
        with ThreadPoolExecutor(12) as pool:
            lines = list(pool.map(heights, jobs))
        web[name] = {}
        for (mast, _, az), line in zip(jobs, lines):
            if line is None:
                continue
            x, z = line
            r = np.arange(100, 3900, 100.0)
            keep = {}
            for fc in (0.45e9, 2.4e9):
                t = time.time()
                w = fw.TerrainWave(x, z, fc, ht, ground=soil, radius=w_.effective_radius, detail=0.05)
                L, t = _mean_loss(w, r, hr), time.time() - t
                I = _formula(x, z, r, ht, hr, fc, w_.effective_radius)
                rows.setdefault(fc, []).append(np.c_[r, w.visible(r, hr + w.surface(r)), L.T, I, np.full(len(r), t), np.full(len(r), mast)])
                keep[f"{fc / 1e9:g}"] = dict(wave=L[0].round(1).tolist(), formula=I.round(1).tolist())
            n = int(round(10 / step)) if step < 10 else 1
            if mast == 0:
                web[name][f"{az:.0f}"] = dict(x=(x[::n]).round(0).tolist(), z=(z[::n] - z[0]).round(1).tolist(), r=r.tolist(), **keep)
        out[name] = {}
        for fc, a in rows.items():
            lines = len(a)
            a = np.concatenate(a)
            see, e = a[:, 1] > 0, a[:, 4] - a[:, 2]
            got = dict(lines=lines, seconds_for_4_km=round(float(a[:, 5].mean()), 2))
            for part, sel in (("seen", see), ("hidden, loss below 60 dB", ~see & (a[:, 2] < 60)), ("hidden, loss above 60 dB", ~see & (a[:, 2] >= 60))):
                each = [float(np.median(e[sel & (a[:, 6] == k)])) for k in range(9) if (sel & (a[:, 6] == k)).any()]
                got[part] = dict(places=int(sel.sum()), wave_loss_median_db=round(float(np.median(a[sel, 2])), 1), formula_minus_wave_mean_db=round(float(e[sel].mean()), 1),
                                 formula_minus_wave_median_db=round(float(np.median(e[sel])), 1), spread_db=round(float(e[sel].std()), 1),
                                 masts=[round(min(each), 1), round(max(each), 1)]) if sel.any() else dict(places=0)
            out[name][f"{fc / 1e9:g} GHz"] = got
            print(name, fc / 1e9, "GHz")
            for k_, v in got.items():
                print("   ", k_, v)
    return dict(tx_m=ht, rx_m=hr, places=out, _web=web)


def resolution(ht=5.0, hr=1.5):
    """How fine a height map must be: the loss in the Apollo 17 valley when the map keeps fewer points (means of 1.5 m)."""
    soil, r, rows, out = pp.lunar_soil(26), np.arange(100, 3900, 50.0), {}, {}
    for az in np.arange(8) * 45.0 + 10:
        x, z = pp.fetch_profile("moon", (20.19, 30.77), azimuth=az, length=4000, spacing=1.5, source="apollo17-1.5m")
        for fc in (0.45e9, 2.4e9):
            for n in (1, 4, 8, 16, 32):
                at = np.arange(0, len(x), n)
                w = fw.TerrainWave(x[at], [z[max(0, i - n // 2):i + n // 2 + 1].mean() for i in at], fc, ht, ground=soil, radius=pp.MOON.radius)
                L = _mean_loss(w, r, hr)[0]
                if n == 1:
                    best, see = L, w.visible(r, hr + w.surface(r))
                else:
                    rows.setdefault(f"{fc / 1e9:g} GHz", {}).setdefault(f"{1.5 * n:g} m", []).append(np.c_[L - best, best, see])
    for band, maps_ in rows.items():
        for spacing, a in maps_.items():
            a = np.concatenate(a)
            see, dark = a[:, 2] > 0, (a[:, 2] == 0) & (a[:, 1] < 60)
            out.setdefault(band, {})[spacing] = {k: dict(places=int(s.sum()), median_db=round(float(np.median(a[s, 0])), 1), rms_db=rms(a[s, 0]))
                                                 for k, s in (("seen", see), ("hidden, loss below 60 dB", dark))}
            print(band, spacing, out[band][spacing])
    return out


def _steepest(x, z):
    """Steepest slope in degrees between the start and each point."""
    return np.degrees(np.arctan(np.maximum.accumulate(np.r_[0, np.abs(np.diff(z) / np.diff(x))])))


def atlas(data, ht=4.0, hr=1.5):
    """Another group's reference: the parabolic equation of LunarRF (arXiv:2610.34554) on 160 profiles near the south pole of the Moon, 4 m to 1.5 m, vertical.

    It is used where they trust it, behind slopes of at most 5 or 7 degrees. They computed with heights every 20 m and published every fifth: the second
    table shows how much that changes our own result, on profiles of the same kind from the 5 m map."""
    soil, R = 3.7 * (1 - 0.01j), pp.MOON.radius
    profiles, out = json.loads(Path(data).read_text())["profiles"], {}

    def table(e, see, steep):
        return {f"{k}, slopes up to {n} degrees": dict(places=int(m.sum()), median_db=round(float(np.median(e[m])), 2), mean_db=round(float(e[m].mean()), 2), rms_db=rms(e[m]))
                for n in (5, 7) for k, q in (("in view", see), ("hidden", ~see)) for m in (q & (steep <= n),)}

    for fc in (1.8e9, 5.855e9):
        rows = []
        for p in profiles:
            x, z, steep = np.array(p["dist"]), np.array(p["terrain"], float), np.array(p["max_slope_deg"])
            n = int((steep <= 7).sum())
            if p["band"] == fc and n > 1:
                w = fw.TerrainWave(x[:n + 12], z[:n + 12] - z[0], fc, ht, ground=soil, radius=R, detail=0.05)
                rows.append(np.c_[w.loss_db(x[1:n], hr) - np.array(p["pe"])[1:n], np.array(p["los"])[1:n], steep[1:n]])
        a = np.concatenate(rows)
        out[f"{fc / 1e9:g} GHz"] = dict(profiles=len(rows), **table(a[:, 0], a[:, 1] > 0, a[:, 2]))
        rows = []
        for lat, lon in ((-89.0, 100.0), (-88.6, -60.0), (-88.3, 20.0), (-88.0, 170.0)):
            for az in np.arange(8) * 45.0:
                x, z = pp.fetch_profile("moon", (lat, lon), azimuth=az, length=8000, spacing=20.0, source="moon-south-5m")
                steep = _steepest(x, z)
                n = int((steep <= 7).sum())
                if n > 6:
                    m, at = min(n + 60, len(x)), np.arange(5, n, 5)
                    fine = fw.TerrainWave(x[:m], z[:m], fc, ht, ground=soil, radius=R, detail=0.05)
                    thin = fw.TerrainWave(x[:m:5], z[:m:5], fc, ht, ground=soil, radius=R, detail=0.05)
                    rows.append(np.c_[thin.loss_db(x[at], hr) - fine.loss_db(x[at], hr), fine.visible(x[at], hr + fine.surface(x[at])), steep[at]])
        a = np.concatenate(rows)
        out[f"{fc / 1e9:g} GHz, every fifth height against all of them"] = dict(profiles=len(rows), **table(a[:, 0], a[:, 1] > 0, a[:, 2]))
    for k, v in out.items():
        print(k, v["profiles"], "profiles")
        for name, q in v.items():
            if name != "profiles":
                print("   ", f"{name:36s}", q)
    return out


def coverage(fc=2.4e9):
    """Received power from 1 W on a mast of 10 m, at 1.5 m above the ground, in 100 x 100 places with the average over 40 m."""
    grid, out = np.arange(-3960, 3961, 80.0), dict(fc_ghz=fc / 1e9, places=10000)
    for name, at, step in (("a ridge near the south pole", (-89.45, -137.3), 5.0), ("the Apollo 17 valley", (20.19, 30.77), 6.0)):
        ground, scene = pp.fetch_heights("moon", *at, 8000, spacing=step), pg.Scene()
        ground.add_to(scene, mesh=False)
        t = time.time()
        m = pg.RayTracer(scene, terrain_waves=dict(average=40.0, detail=0.2)).coverage((0, 0, float(ground.height(0, 0)) + 10), grid, grid, 1.5, fc)
        out[name] = dict(in_view=round(float(m["los"].mean()), 3), above_minus_110_dbm=round(float(np.mean(30 + m["gain_db"] > -110)), 3), seconds=round(time.time() - t))
        print(f"{name:28s}", out[name])
    return out


def echoes(fc=2.4e9, places=40):
    """Echoes of the slopes against the wave over the ground, from a mast of 10 m to places 0.3 to 6 km away, at two places of the Moon and two of Mars."""
    from propagon import surface
    rows = []
    for name, world, lat, lon in (("ridge near the lunar south pole", "moon", -89.45, -137.3), ("valley of Apollo 17", "moon", 20.19, 30.77),
                                  ("Jezero crater", "mars", 18.4447, 77.4508), ("Gale crater", "mars", -4.7, 137.4)):
        hills, rng, got = pp.fetch_heights(world, lat, lon, 20e3, spacing=40), np.random.default_rng(1), []
        for _ in range(places):
            r, a = 10 ** rng.uniform(np.log10(300), np.log10(6000)), rng.uniform(0, 2 * np.pi)
            e = surface.echoes(hills, (0, 0, 10), (r * np.sin(a), r * np.cos(a), 1.5), fc, detail=0.05)
            got.append((e.direct_db, e.total_db, e.direct_db - e.loss_db, 1e6 * e.delay_spread(), e.ceiling_db()))
        direct, total, gain, spread, ceiling = np.array(got).T
        view, better = direct < 10, total > -direct
        rows.append(dict(place=name, in_view=float(view.mean()), echoes_in_view_db=float(np.median(total[view])), spread_in_view_us=float(np.median(spread[view])),
                         hidden_loss_db=float(np.median(direct[~view])), echoes_stronger=float(better[~view].mean()),
                         gain_db=float(np.median(gain[better])) if better.any() else None, spread_us=float(np.median(spread[better])) if better.any() else None,
                         ceiling_4g_db=float(np.median(ceiling[better])) if better.any() else None))
        q = rows[-1]
        print(f"{name}: {100 * q['in_view']:.0f} % in view, echoes there {q['echoes_in_view_db']:.0f} dB, spread {q['spread_in_view_us']:.3f} us | hidden: wave over the hill "
              f"{-q['hidden_loss_db']:.0f} dB, echoes stronger at {100 * q['echoes_stronger']:.0f} %"
              + (f", there {q['gain_db']:.0f} dB better with a spread of {q['spread_us']:.1f} us and a ceiling of {q['ceiling_4g_db']:.0f} dB for 4G" if better.any() else ""))
    return dict(fc_ghz=fc / 1e9, places=places, rows=rows, note="no measurements exist to compare with; the strength of the echoes is known within 6 dB")


def p2170():
    """The ITU model of the Moon against the waves over real ground: 16 lines of 5 km at each of four places, a mast of 10 m and receivers of 1.5 m."""
    from propagon import surface
    from propagon.itu import p2170 as model
    from propagon.itu import p2170_area
    fcs, out, every = [433e6, 2.4e9], {}, []
    for name, lat, lon, fine in (("ridge near the south pole", -89.45, -137.3, 5.0), ("high ground beside Haworth crater", -86.88, -21.0, 5.0), ("valley of Apollo 17", 20.19, 30.77, 10.0),
                                 ("plain of Apollo 11", 0.674, 23.473, 10.0)):
        lines = []
        for k, (east, north) in enumerate(((0, 0), (2500, 0), (0, 2500), (-2500, -2500))):
            at = [float(q) for q in pp.travel("moon", (lat, lon), np.degrees(np.arctan2(east, north)), np.hypot(east, north))]
            lines += [pp.fetch_profile("moon", at, azimuth=turn + 45.0 * (k % 2), length=5000.0, spacing=fine) for turn in (0.0, 90.0, 180.0, 270.0)]
        s = surface.ground_lines("moon", fc=fcs, step=50.0, first=500.0, profiles=lines, detail=0.05)
        rough, rows = float(np.median([model(x, z, 433e6, 10, 1.5).roughness for x, z in lines])), []
        for f in fcs:
            waves = s.excess(f)
            for i, (x, z) in enumerate(lines):
                for d in np.arange(750.0, 4800.0, 250.0):
                    j, n = int(np.argmin(abs(s.distance - d))), int(round(d / x[1])) + 1
                    rows.append((s.visible[i, j], waves[i, j], *(model(x[:n], z[:n], f, 10, 1.5, 3.0, heights=h).attenuation - waves[i, j] for h in ("ground", "terrain"))))
        j = int(np.argmin(abs(s.distance - 2000)))
        out[name] = dict(lines=len(lines), roughness_m=round(rough), in_view=round(float(s.visible.mean()), 2), area_2km_2p4ghz_db=dict(
            waves=round(float(np.median(s.excess(2.4e9)[:, j - 2:j + 3])), 1),
            **{k: round(p2170_area(2000.0, 2.4e9, 10, 1.5, roughness=rough, permittivity=3.0, printed=q).attenuation, 1) for k, q in (("older_sign", False), ("printed", True))}))
        print(f"{name}: {out[name]}")
        every += rows
    e = np.array(every, float)
    for name, q in (("in view", e[e[:, 0] == 1]), ("hidden", e[e[:, 0] == 0])):
        out[name] = dict(places=len(q), **{k: dict(median_db=round(float(np.median(q[:, c])), 1), rms_db=round(float(np.sqrt(np.mean(q[:, c] ** 2))), 1)) for k, c in (("ground", 2), ("terrain", 3))})
        print(f"{name}, model minus waves: {out[name]}")
    return out


def maps():
    """Heights of the same places from maps of different missions and methods."""
    out = {}
    for name, world, at, a, b, size, step in (
            ("Apollo 17 valley", "moon", (20.19, 30.77), "apollo17-1.5m", "moon-59m", 3000.0, 60.0),
            ("high ground beside Haworth crater", "moon", (-86.88, -21.0), "haworth-1m", "moon-south-5m", 1000.0, 20.0),
            ("Gale crater", "mars", (-4.59, 137.44), "gale-1m", "mars-200m", 4000.0, 200.0),
            ("Jezero crater", "mars", (18.4447, 77.4508), "jezero-1m", "mars-200m", 1500.0, 100.0),
            ("Valles Marineris", "mars", (-14.0, -59.0), "mars-200m", "mars-463m", 40000.0, 500.0)):
        x = [pp.fetch_profile(world, at, azimuth=az, length=size, spacing=step, source=s)[1] for az in (30.0, 210.0) for s in (a, b)]
        e = np.r_[x[0] - x[1], x[2] - x[3]]
        out[name] = dict(maps=[a, b], mean_m=round(float(e.mean()), 1), spread_m=round(float(e.std()), 1), heights_spread_m=round(float(np.r_[x[0], x[2]].std()), 1))
        print(f"{name:34s}", out[name])
    # the line of hills around Apollo 17, from the fine map of its valley and from the global map alone
    a, b = (pp.skyline("moon", 20.19, 30.77, source=s)[1] for s in (None, "moon-59m"))
    out["hills around Apollo 17"] = dict(maps=["apollo17-1.5m", "moon-59m"], mean_deg=round(float((a - b).mean()), 2), spread_deg=round(float((a - b).std()), 2),
                                         lowest_and_highest_deg=[round(float(a.min()), 1), round(float(a.max()), 1)])
    print("hills around Apollo 17", out["hills around Apollo 17"])
    return out


# --------------------------------------------------------------------------- #
def warmth():
    """Mean temperature of the Moon's disk over its day at 1.4 GHz: radio telescopes measured 233 +- 2 K (Zhang et al. 2012, as quoted in arXiv:1312.5956)."""
    def disk(fc, soil, n=8):
        total = []
        for r in np.sqrt((np.arange(n) + 0.5) / n):
            for ph in (np.arange(8) + 0.5) / 8 * np.pi / 2:
                lat = 5 * round(float(np.degrees(np.arcsin(r * np.sin(ph)))) / 5)
                total.append(np.mean([pp.ground_temperature(fc, "moon", lat, h, soil, elevation=90 - float(np.degrees(np.arcsin(r)))) for h in (0, 6, 12, 18)]))
        return round(float(np.mean(total)), 1)
    hour, depth, T = pp.lunar_temperature(0.0)
    out = dict(disk_at_1p4_ghz_k={f"{s} % iron and titanium": disk(1.4e9, pp.lunar_soil(s)) for s in (5, 8, 15)}, measured_k=[233, 2],
               surface_noon_k=round(float(T[12, 0]), 1), surface_before_dawn_k=round(float(T[6, 0]), 1), at_1p3_m_k=round(float(T[0, -1]), 1),
               ground_seen_from_above_k={f"{f:g} GHz": [round(pp.ground_temperature(f * 1e9, "moon", 0.0, h), 1) for h in (12, 0)] for f in (0.45, 2.4, 8.4, 26.0)},
               whip_antenna_k={f"{f:g} GHz": round(pp.antenna_temperature(f * 1e9, "moon"), 1) for f in (0.45, 2.4, 8.4, 26.0)})
    for k_, v in out.items():
        print(f"{k_:28s}", v)
    return out


def air(fc=32e9):
    """Loss of the air and the dust of Mars in dB per km."""
    cases = {"air": pp.mars_air(), "dust of a normal day": pp.mars_dust(0.5), "storm of 2018": pp.mars_dust(8.5, 4.1),
             "storm of 2018, grains as lossy as the worst published value": pp.mars_dust(8.5, 4.1, permittivity=1.55 - 6.3j)}
    out = dict(fc_ghz=fc / 1e9, db_per_km={k: float(f"{1000 * float(m.loss_db(fc)):.2g}") for k, m in cases.items()})
    for k, v in out["db_per_km"].items():
        print(f"{k:62s} {v:.1e} dB per km")
    return out


LANDERS = {"a ridge near Shackleton crater": (-89.45, -137.3), "the floor of Shackleton crater": (-89.67, 129.78), "the floor of Haworth crater": (-87.45, -5.0)}


def relays(days=30):
    """Four planned relay orbits of the Moon, seen from a ridge at its south pole, and over the hills around three landers."""
    from propagon.orbit import ecef_to_enu, lunar_relays
    c = lunar_relays()
    t = np.arange(0, days * 86400, 600.0)
    v = c.ue_perspective(-89.45, -137.3, 0.0, t, min_elevation_deg=10)
    out = {n: dict(period_h=round(float(p) / 3600, 1), lowest_km=round(float(a * (1 - e) - c.radius) / 1e3), highest_km=round(float(a * (1 + e) - c.radius) / 1e3),
                   above_10_degrees_percent=round(100 * float(s.mean()), 1))
           for n, p, a, e, s in zip(c.names, c.orbit_period(), c.semi_major_axis, c.eccentricity, v["visible"])}
    out["at least one"] = dict(above_10_degrees_percent=round(100 * float(v["visible"].any(0).mean()), 1))
    # over the real hills around three landers
    for place, at in LANDERS.items():
        az, top = pp.skyline("moon", *at, height=5.0)
        ground = pp.fetch_profile("moon", at, azimuth=0.0, length=100)[1][0]
        see = []
        for i in range(len(c.names)):
            e, n, u = np.moveaxis(ecef_to_enu(c.ecef(t)[i], *at, ground + 5.0, c.radius), -1, 0)
            see.append(np.degrees(np.arctan2(u, np.hypot(e, n))) > np.interp(np.degrees(np.arctan2(e, n)) % 360, np.r_[az, 360], np.r_[top, top[0]]))
            out[c.names[i]][f"in view from {place}, percent"] = round(100 * float(see[-1].mean()), 1)
        out["at least one"][f"in view from {place}, percent"] = round(100 * float(np.any(see, 0).mean()), 1)
        out.setdefault("hills in degrees", {})[place] = [round(float(top.min()), 1), round(float(top.max()), 1)]
    for k_, x in out.items():
        print(f"{k_:14s}", x)
    every = slice(None, 48 * 3 + 1)
    return dict(days=days, orbits=out, _web=dict(hours=(t[every] / 3600).round(2).tolist(), elevation={n: e[every].round(1).tolist() for n, e in zip(c.names, v["elevation"])}))


# --------------------------------------------------------------------------- #
def apollo(data):
    """Levels of the Surface Electrical Properties experiment along 1.5 km, against models of the ground."""
    data = {k_: np.array(v) for k_, v in json.loads(Path(data).read_text()).items()}
    ground = {
        "two layers": fw.LayeredGround([(4.27 * (1 - 0.008j), 17.9), (6.03 * (1 - 0.008j), None)]),
        "a change near 18 m": fw.LayeredGround.from_profile(lambda z: (3.88 + 2.16 / (1 + np.exp(-(z - 18.1) / 3.3))) * (1 - 0.001j), 50, 80),
        "gradual": fw.LayeredGround.from_profile(lambda z: (6.02 - 3.47 * np.exp(-z / 12.0)) * (1 - 0.001j), 80, 60),
        "one kind of soil": fw.LayeredGround([(3.0 * (1 - 0.008j), None)]),
    }
    out, web = {}, {}
    for name, g in ground.items():
        rows = {}
        for f in (1.0, 2.1, 4.0, 8.1, 16.0):
            r = data[f"{f}V"][:, 0]
            pts, half = 0 * r + 2.5, C / (f * 1e6) / (2 * np.sqrt(2.15))
            side = g.wire_field(f * 1e6, half, 0.05, np.c_[0 * r, r, pts])[1]                     # beside the wire, and beyond its end
            ahead = g.wire_field(f * 1e6, half, 0.05, np.c_[r, 0 * r, pts])[1]
            level = dict(V=np.abs(side[:, 2]) ** 2, H=np.abs(side[:, 0]) ** 2 + np.abs(side[:, 1]) ** 2, E=np.abs(ahead[:, 0]) ** 2 + np.abs(ahead[:, 1]) ** 2)
            for c, p in level.items():
                m = data[f"{f}{c}"]
                e = (m[:, 1] - 10 * np.log10(p))[m[:, 2] > 0]
                rows[f"{f:g} MHz {c}"] = float(np.std(e))
        use = [v for k_, v in rows.items() if not k_.startswith("1 ")]
        out[name] = dict(rms_db_2_to_16_mhz=rms(use), channels=len(use), worst_db=round(max(use), 1), each={k_: round(v, 1) for k_, v in rows.items()})
        print(f"{name:18s}", {k_: v for k_, v in out[name].items() if k_ != "each"}, out[name]["each"])
    r = np.linspace(30, 1500, 148)
    for f in (4.0, 8.1, 16.0):
        web[f"{f:g}"] = dict(r=r.round(0).tolist())
        for name in ("two layers", "one kind of soil"):
            H = ground[name].wire_field(f * 1e6, C / (f * 1e6) / (2 * np.sqrt(2.15)), 0.05, np.c_[0 * r, r, 0 * r + 2.5])[1]
            level = 10 * np.log10(np.abs(H[:, 2]) ** 2)
            web[f"{f:g}"][name] = (level - level[:4].max()).round(1).tolist()
    return dict(models=out, _web=web)


def denmark(data, ht=10.4, hr=2.4, fc=970e6):
    """Path loss along 10 km of road over bare ground, against the measured one."""
    data = json.loads(Path(data).read_text())
    p, m = np.array(data["hjorringvej"]), np.array(data["measured"])
    x, z = np.r_[0, p[:, 0]], np.r_[p[0, 1], p[:, 1]]
    keep = np.r_[True, np.diff(x) > 5]
    x, z = np.r_[-200, x[keep]], np.r_[z[0], z[keep]]
    soil, r = fw.LayeredGround([(4.5 * (1 - 0.07j), None)]), np.arange(100, 10000, 50.0)
    want, free = np.interp(r, m[:, 0], m[:, 1]), 20 * np.log10(4 * np.pi * r * fc / C)
    q = np.maximum(r[:, None] + 40 * ((np.arange(16) + 0.5) / 16 - 0.5), 20)
    out = {}
    for name, a, b in (("wave", ht, hr), ("wave, transmitter 1 m lower", ht - 1, hr), ("wave, receiver 0.5 m lower", ht, hr - 0.5)):
        t = time.time()
        w = fw.TerrainWave(x, z, fc, a, ground=soil, radius=8.5e6)
        F = np.stack(w._radiate(q.ravel(), (b + w.surface(q)).ravel()))[0].reshape(q.shape)
        e = free - 10 * np.log10(np.mean(np.abs(F) ** 2, 1)) - want
        out[name] = dict(mean_db=round(float(e.mean()), 1), spread_db=round(float(e.std()), 1), correlation=round(float(np.corrcoef(e + want - free, want - free)[0, 1]), 2),
                         seconds=round(time.time() - t, 1))
    xx = np.arange(0, x[-1], 25.0)
    e = free + _formula(xx, np.interp(xx, x, z), r, ht, hr, fc, 8.5e6) - want
    out["formula of ITU-R P.526"] = dict(mean_db=round(float(e.mean()), 1), spread_db=round(float(e.std()), 1), correlation=round(float(np.corrcoef(e + want - free, want - free)[0, 1]), 2))
    for k_, v in out.items():
        print(f"{k_:30s}", v)
    return dict(places=len(r), tx_m=ht, rx_m=hr, cases=out)


# --------------------------------------------------------------------------- #
def main():
    parts = {f.__name__: f for f in (exact, hills, shadows, joined, sites, resolution, coverage, echoes, p2170, maps, warmth, air, relays, atlas, apollo, denmark)}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--data", type=Path, help="the file with the data of atlas, apollo or denmark")
    p.add_argument("--json", type=Path)
    p.add_argument("--web", type=Path)
    a = p.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    for name in a.part or [k for k in parts if k not in ("atlas", "apollo", "denmark")]:
        got = parts[name](a.data) if name in ("atlas", "apollo", "denmark") else parts[name]()
        web = got.pop("_web", None)
        for path, x in ((a.json, got), (a.web, web)):
            if path and x:
                old = json.loads(path.read_text()) if path.exists() else {}
                old[name] = x
                path.write_text(json.dumps(old, indent=1 if path == a.json else None) + "\n")


if __name__ == "__main__":
    main()
