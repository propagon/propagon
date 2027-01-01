"""Check the files of the Moon and Mars library against other calculations.

    python tools/check_worlds.py DIR [--only names] [-j 4] [--coarse] [--out docs/worlds-benchmark.json]

For each place: the file reads back whole; steps and lonely points of the ground; line of sight of the satellites as in the skyline; the wave over the ground against
Recommendation ITU-R P.2170-0 (heights="terrain", see propagon.itu.p2170); the echoes against propagon.surface.echoes, which sums the
pieces of ground in another way; satellites between the traced directions against a new trace; and some links traced once more. ``--coarse``: the places with a fine height map also over the coarse map of the
whole world, which tells how far the other places can be trusted. Needs the height maps (network or cache).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

C = 299792458.0


def _share(flat, tx, rx, fc, pick):
    """Power of the picked paths over that in free space, (transmitters, receivers)."""
    n = np.diff(flat["offsets"])
    link = np.repeat(np.arange(len(n)), n)
    d = np.linalg.norm(tx[:, None] - rx[None], axis=-1).ravel()
    p = 0.5 * np.sum(np.abs(flat["a"]) ** 2, (1, 2)) * (4 * np.pi * d[link] * fc / C) ** 2
    return np.bincount(link, np.where(pick, p, 0.0), len(n)).reshape(len(tx), len(rx))


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def ground(t, fine=2200.0) -> dict:
    """The steepest step between two points of the ground in degrees, in the fine middle and around it, and points that stand alone: more than 10 m above or below
    the median of their eight neighbours. Kilometres of false ground next to the pole were found this way."""
    X, Y = np.meshgrid(t.x, t.y)
    far = np.maximum(np.abs(X), np.abs(Y)) > fine + 1
    gx, gy = np.abs(np.diff(t.z, axis=1) / np.diff(t.x)), np.abs(np.diff(t.z, axis=0) / np.diff(t.y)[:, None])
    steep = [round(float(np.degrees(np.arctan(max(gx[far[:, 1:] == q].max(), gy[far[1:] == q].max())))), 1) for q in (False, True)]
    z = t.z
    around = np.stack([z[1 + a:len(z) - 1 + a, 1 + b:z.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    alone = np.abs(z[1:-1, 1:-1] - np.median(around, 0))[~far[1:-1, 1:-1]]
    return dict(steepest_deg=steep, alone=int((alone > 10).sum()), farthest_alone_m=round(float(alone.max()), 1))


def between(sc, n_users=50):
    """Satellites in 15 random directions: `Sky.fly`, which moves the paths of the next traced direction, against a new trace with the loss of the far hills.
    Per carrier, view and range of elevations: links, median difference, median and 90th percentile of its size, in dB; links weaker than 70 dB below free space are left out."""
    from propagon import atlas
    from propagon.atlas import worlds
    from propagon.atlas.sky import sky_satellites
    from propagon.raytrace import KIND_SCATTERING
    sky = atlas.Sky(sc)
    t = sc.scene().terrain
    t.info = dict(sc.meta["map"])
    rng = np.random.default_rng(11)
    el = np.r_[rng.uniform(2, 6, 6), rng.uniform(6, 20, 6), rng.uniform(20, 80, 3)]
    az = rng.uniform(0, 360, len(el))
    sats = sky_satellites(az, el).positions
    who = np.arange(0, len(sky.street), max(len(sky.street) // n_users, 1))
    users = sky.street.positions[who]
    line, edge = worlds.site_skyline(sc.meta["world"], t, users, towards=(az, el))
    hidden = el[None] <= line[:, np.round(az).astype(int) % 360]
    rt, out = sc.make_tracer(), {}
    for fc in sky.carriers:
        v = np.maximum(edge / np.sqrt(C / fc), -0.78) - 0.1
        loss = np.where(hidden, np.maximum(6.9 + 20 * np.log10(np.hypot(v, 1) + v), 0), 0)             # ITU-R P.526, a single sharp edge
        new = []
        for i, x in enumerate(sats):
            p = rt.trace(x, users, fc)
            d = np.linalg.norm(x - users, axis=1)
            a = np.where(p.valid[..., None, None], p.a * np.exp(-2j * np.pi * fc * (p.delay - d[:, None] / C))[..., None, None], 0)
            echo = (p.kind == KIND_SCATTERING)[..., None, None]
            power = np.sum(np.abs(np.where(echo, 0, a).sum(1)) ** 2, (1, 2)) * 10 ** (-loss[:, i] / 10) + np.sum(np.abs(np.where(echo, a, 0)) ** 2, (1, 2, 3))
            new.append(_db(0.5 * power * (4 * np.pi * d * fc / C) ** 2))
        new = np.maximum(np.array(new).T, -80)
        f = sky.fly(dict(position=sats), fc, min_elevation_deg=0)
        old = np.maximum(f.gain_db[who] + 20 * np.log10(4 * np.pi * f.delay_s[who] * fc), -80)
        r = out[f"{fc / 1e9:g}GHz"] = {}
        for view, q in (("seen", f.los[who]), ("hidden", ~f.los[who])):
            for lo, hi in ((2, 6), (6, 20), (20, 80)):
                gap = (old - new)[q & (el >= lo) & (el < hi) & (np.maximum(old, new) > -70)]
                if len(gap) >= 20:
                    r[f"{view} {lo}-{hi}"] = [len(gap), round(float(np.median(gap)), 1), round(float(np.median(np.abs(gap))), 1), round(float(np.percentile(np.abs(gap), 90)), 1)]
    return out


def check(path, coarse=False, seed=1) -> dict:
    from propagon import atlas, surface
    from propagon.atlas import worlds
    from propagon.itu import p2170
    from propagon.raytrace import KIND_LOS, KIND_SCATTERING
    rng = np.random.default_rng(seed)
    sc = atlas.load(path)
    out = dict(whole=bool(sc.verify()), paths=int(sum(q["n_paths"] for q in sc.links)), mbytes=round(os.path.getsize(path) / 1e6, 2), seconds=sc.meta["trace_seconds"],
               fine=sc.meta["fine"], map_spacing_m=sc.meta["map_spacing_m"])
    ter = sc.scene().terrain
    out["ground"] = ground(ter)
    base, grid = sc.tx_sets["base"].positions, sc.rx_sets["grid"].positions
    d = np.linalg.norm(base[:, None] - grid[None], axis=-1)
    away = d > 150
    for fc in worlds.GROUND_CARRIERS:
        f = sc.link_arrays("base", "grid", fc)
        wave, echo = (_share(f, base, grid, fc, (f["kind"] == KIND_SCATTERING) == k) for k in (False, True))
        los = np.bincount(np.repeat(np.arange(d.size), np.diff(f["offsets"])), f["kind"] == KIND_LOS, d.size).reshape(d.shape) > 0
        e = _db(wave + echo)
        out[f"{fc / 1e9:g}GHz"] = dict(
            finite=bool(np.isfinite(f["a"]).all() and np.isfinite(f["delay"]).all()), early=int((f["delay"] < 0).sum()), los=round(float(los[away].mean()), 3),
            gain_seen=np.percentile(e[los & away], [1, 50, 99]).round(1).tolist() if (los & away).any() else None,
            gain_hidden=np.percentile(e[~los & away], [1, 10, 50, 90, 99]).round(1).tolist() if (~los & away).any() else None,
            echoes_win=round(float((echo > wave)[~los & away].mean()), 3) if (~los & away).any() else None)
        if fc > 3e9:
            continue
        pick, diff = rng.choice(np.flatnonzero(away), 120, replace=False), {True: [], False: []}
        for q in pick:
            i, j = np.unravel_index(q, d.shape)
            s = np.linspace(0, 1, max(int(d[i, j] / 5), 20))
            line = base[i, :2] + s[:, None] * (grid[j, :2] - base[i, :2])
            flat = np.hypot(*(line - line[0]).T)
            z = ter.height(line[:, 0], line[:, 1]) + (line ** 2).sum(1) / (2 * ter.curve)              # over the round world
            model = p2170(flat, z, fc, 10.0, 1.5, permittivity=3.0 - 0.02j, heights="terrain").attenuation
            if model < 60 and wave[i, j] > 1e-7:                                     # deeper losses are uncertain in both
                diff[bool(los[i, j])].append(-_db(wave[i, j]) - model)
        out[f"{fc / 1e9:g}GHz"]["loss_over_p2170"] = {k: dict(links=len(v), median=round(float(np.median(v)), 1), rms=round(float(np.sqrt(np.mean(np.square(v)))), 1))
                                                       for k, v in (("seen", diff[True]), ("hidden", diff[False])) if v}
    # the echoes once more, summed by surface.echoes on an even map
    fc, gap = 2.6e9, []
    f = sc.link_arrays("base", "grid", fc)
    echo = _share(f, base, grid, fc, f["kind"] == KIND_SCATTERING)
    x = np.arange(-9900.0, 9901.0, 40.0)
    X, Y = np.meshgrid(x, x)
    even = type(ter)(x, x, ter.height(X, Y), origin=ter.origin, material=ter.material, curve=ter.curve)
    strong = np.flatnonzero((echo > 1e-6) & (d > 300))
    for q in rng.choice(strong, min(12, len(strong)), replace=False):
        i, j = np.unravel_index(q, d.shape)
        e = surface.echoes(even, (*base[i, :2], 10.0), (*grid[j, :2], 1.5), fc, direct=False)
        if e.power.sum() > 1e-8:                                                     # single pieces in sight are a matter of luck
            gap.append(float(_db(echo[i, j]) - _db(e.power.sum())))
    out["echoes_against_surface_db"] = dict(links=len(gap), median=round(float(np.median(gap)), 2), largest=round(float(np.max(np.abs(gap))), 2)) if gap else None
    sky = atlas.Sky(sc)
    out["sky_mismatch"] = round(float((sky.los(sky.azimuth, sky.elevation).T != sky._others(sky.carriers[0])[3]).mean()), 4)
    out["sky"] = {f"{q / 1e9:g}GHz": sky.statistics(q) for q in sky.carriers}
    out["sky_no_path"] = {f"{q / 1e9:g}GHz": round(float(np.mean(np.diff(sc.link_arrays("sky", "street", q)["offsets"]) == 0)), 4) for q in sky.carriers}
    out["between_directions_db"] = between(sc)
    # some links traced once more: the same code from the stored ground
    f = sc.link_arrays("base", "grid", 5.8e9)
    old = _share(f, base, grid, 5.8e9, np.ones(len(f["kind"]), bool))
    j = np.sort(rng.choice(len(grid), 25, replace=False))
    p = sc.make_tracer().trace(base[1], grid[j], 5.8e9)
    new = np.where(p.valid, 0.5 * np.sum(np.abs(p.a) ** 2, (2, 3)), 0).sum(1) * (4 * np.pi * d[1, j] * 5.8e9 / C) ** 2
    gap, strong = np.abs(_db(new) - _db(old[1, j])), _db(old[1, j]) > -60              # far behind hills the last digits of the heights count
    out["traced_again_db"] = round(float(gap[strong].max(initial=0)), 3)
    out["traced_again_weak_db"] = round(float(gap[~strong].max(initial=0)), 3)
    la, lo = sc.meta["origin"][:2]
    if coarse and sc.meta["fine"] and la > -86.6:                                   # nearer to the pole the coarse ground is the polar map of 5 m, too
        t, _ = worlds.site_terrain(sc.meta["world"], la, lo)
        from propagon.raytrace import RayTracer
        from propagon.scene import Scene
        s = Scene(origin=(la, lo))
        t.add_to(s, mesh=False)
        rt = RayTracer(s, terrain_waves=dict(split=True, echoes=worlds.ECHOES), scattering_xpd=0.0)
        j = np.sort(rng.choice(np.flatnonzero(away[0]), 300, replace=False))
        out["coarse_map"] = {}
        for fc in (0.44e9, 2.6e9):
            f = sc.link_arrays("base", "grid", fc)
            fine = _db(_share(f, base, grid, fc, np.ones(len(f["kind"]), bool))[0, j])
            los = _share(f, base, grid, fc, f["kind"] == KIND_LOS)[0, j] > 0
            g = np.c_[grid[j, :2], t.height(grid[j, 0], grid[j, 1]) + 1.5]
            tx = np.array([*base[0, :2], float(t.height(*base[0, :2])) + 10.0])
            p = rt.trace(tx, g, fc)
            e = _db(np.where(p.valid, 0.5 * np.sum(np.abs(p.a) ** 2, (2, 3)), 0).sum(1) * (4 * np.pi * np.linalg.norm(g - tx, axis=1) * fc / C) ** 2)
            out["coarse_map"][f"{fc / 1e9:g}GHz"] = dict(los_fine=round(float(los.mean()), 3), los_coarse=round(float(p.los().mean()), 3), same_view=round(float((los == p.los()).mean()), 3),
                                                         gain_change_median=round(float(np.median(e - fine)), 1), gain_change_rms=round(float(np.sqrt(np.mean((e - fine) ** 2))), 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--only")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.one:
        t = time.time()
        r = check(os.path.join(a.dir, a.one + ".pgs"), a.coarse)
        print(json.dumps(dict(r, check_seconds=round(time.time() - t))))
        return 0
    from concurrent.futures import ThreadPoolExecutor
    names = a.only.split(",") if a.only else sorted(f[:-4] for f in os.listdir(a.dir) if f.endswith(".pgs") and not f.endswith(".part.pgs"))
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def one(n):
        q = subprocess.run([sys.executable, os.path.abspath(__file__), a.dir, "--one", n] + ["--coarse"] * a.coarse, env=env, capture_output=True, text=True)
        if q.returncode:
            print(n, "FAILED", q.stderr[-600:], flush=True)
            return n, None
        return n, json.loads(q.stdout.splitlines()[-1])
    with ThreadPoolExecutor(a.jobs) as ex:
        got = dict(ex.map(one, names))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(got, f, indent=1)
            f.write("\n")
    for n, r in got.items():
        if r:
            print(n, {k: v for k, v in r.items() if k != "sky"})
    return int(any(r is None for r in got.values()))


if __name__ == "__main__":
    sys.exit(main())
