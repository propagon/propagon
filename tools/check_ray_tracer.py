"""Checks of the ray tracer on random scenes, without a reference from outside.

    python tools/check_ray_tracer.py same      # links lose the same backwards, and in a scene that is turned, moved or mirrored
    python tools/check_ray_tracer.py search    # the paths found in small towns against every pair of faces, one after the other

Each takes about a minute, prints a table and, with ``--json FILE``, updates its entry in the file.
``--share 3`` tries three times as many scenes.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import propagon as pg

MATERIALS = ["concrete", "brick", "itu-glass", "itu-metal", "wood"]


def power(paths):
    return np.sum(np.abs(paths.a) ** 2, axis=(1, 2, 3))


def differences(a, b):
    """dB between two sets of links; a link that only one of them has counts as 200 dB."""
    some = (a > 0) | (b > 0)
    a, b = a[some], b[some]
    with np.errstate(divide="ignore"):
        return np.clip(np.abs(10 * np.log10(b / a)), 0, 200)


def turned(t):
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def houses(rng, n, half, gap=1.5):
    """Up to ``n`` houses that do not touch: corners, height and material."""
    out, middle, radius = [], np.zeros((0, 2)), np.zeros(0)
    for _ in range(40 * n):
        c, size = rng.uniform(-half, half, 2), rng.uniform(6, 22, 2)
        r = np.hypot(*size) / 2
        if len(out) < n and (np.linalg.norm(middle - c, axis=1) > radius + r + gap).all():
            box = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * size / 2 @ turned(rng.uniform(0, np.pi))
            out.append((c + box, rng.uniform(4, 25), MATERIALS[rng.integers(5)]))
            middle, radius = np.r_[middle, c[None]], np.r_[radius, r]
    return out, middle, radius


def outdoors(rng, n, half, middle, radius, gap=1.0):
    p = rng.uniform(-half, half, (50 * n, 2))
    return p[(np.linalg.norm(p[:, None] - middle, axis=2) > radius + gap).all(1)][:n]


def same(share):
    """Houses, masts, a person and a tree; one transmitter and six receivers in each scene."""
    out = {}
    for name, options in (("walls that block", {}), ("walls that waves pass", dict(refraction=True, wall_model="slab"))):
        rng = np.random.default_rng(1)
        worst = {"backwards": [], "turned and moved": [], "mirrored": []}
        for _ in range(max(1, round(140 * share))):
            box, middle, radius = houses(rng, int(rng.integers(1, 7)), 40)
            masts, people, trees = (outdoors(rng, int(rng.integers(0, k)), 50, middle, radius, gap) for k, gap in ((3, 1), (2, 1), (2, 5)))
            facing, fc = rng.uniform(0, 360), float(rng.choice([0.9e9, 2.4e9, 5.9e9, 28e9]))
            ends = np.c_[outdoors(rng, 7, 50, middle, radius), rng.uniform(1.2, 20, 7)]
            if options:
                ends[1, :2] = middle[0]
            rt = dict(max_depth=2, mixed=True, volume_rays=0, **options)

            def trace(A=np.eye(2), move=np.zeros(2)):
                sign, angle = int(np.sign(np.linalg.det(A))), np.degrees(np.arctan2(A[0, 1], A[0, 0]))
                sc = pg.Scene()
                for corners, height, material in box:
                    sc.add_building((corners @ A + move)[::sign], height, material=material)
                for i, p in enumerate(masts @ A + move):
                    sc.add_pillar(f"mast {i}", p, 0.3, 9.0, material="itu-metal")
                for i, p in enumerate(people @ A + move):
                    sc.add_person(f"person {i}", (*p, 0.0), heading=angle + sign * facing, roughness_m=0.003)
                for i, p in enumerate(trees @ A + move):
                    sc.add_tree((*p, 0.0), height=9.0, width=4.0, name=f"tree {i}")
                return pg.RayTracer(sc, **rt), np.c_[ends[:, :2] @ A + move, ends[:, 2]]

            tracer, p = trace()
            there = power(tracer.trace(p[0], p[1:], fc))
            worst["backwards"].append(differences(there, np.array([power(tracer.trace(q, p[:1], fc))[0] for q in p[1:]])))
            for key, move in (("turned and moved", (turned(rng.uniform(0, 6.28)), rng.uniform(-100, 100, 2))), ("mirrored", (np.diag([-1.0, 1.0]),))):
                tracer, q = trace(*move)
                worst[key].append(differences(there, power(tracer.trace(q[0], q[1:], fc))))
        out[name] = {}
        for key, d in worst.items():
            d = np.concatenate(d)
            out[name][key] = dict(links=len(d), over_003_db=int((d > 0.03).sum()), worst_db=round(float(d.max()), 3))
            print(f"{name:22s} {key:17s} {len(d):5d} links, {(d > 0.03).sum()} differ by more than 0.03 dB, the worst by {d.max():.3f} dB")
    return out


def search(share):
    """A mast in the middle of a town, waves pass walls, up to two reflections: the power of the paths against all pairs."""
    out = {}
    towns = ((10, 45, 120), (60, 150, 40), (250, 300, 10))                 # houses, half the side in m, towns
    cases = {"before 8.0": 20000, "20,000 rays": 20000, "200,000 rays": 200000}
    for n, half, count in towns:
        rng = np.random.default_rng(n)
        missing = {key: ([], []) for key in cases}
        for _ in range(max(1, round(count * share))):
            box, middle, radius = houses(rng, n, half, 3.0)
            sc = pg.Scene()
            for corners, height, material in box:
                sc.add_building(corners, min(height, 15.0), material=material if material != "itu-metal" else "concrete")
            near = np.flatnonzero(np.abs(middle).max(1) < 100)
            rooms = middle[rng.choice(near, 100)] + rng.uniform(-2, 2, (100, 2))
            rx = np.c_[np.r_[rooms, outdoors(rng, 100, min(half, 100), middle, radius)], np.full(200, 1.5)]
            tx = np.r_[outdoors(rng, 1, 20 if n < 60 else 40, middle, radius)[0], 22.0]
            rt = pg.RayTracer(sc, max_depth=2, refraction=True, wall_model="slab")
            faces = np.r_[pg.raytrace.GROUND, np.arange(len(rt.faces.normal))]
            a, b = (x.ravel() for x in np.meshgrid(faces, faces, indexing="ij"))
            every = rt._trace_sequences(tx, rx, np.c_[a, b][a != b], 3.5e9)
            every = np.bincount(every["rx"], np.sum(np.abs(every["a"]) ** 2, axis=(1, 2)), len(rx))
            for key, rt.n_rays in cases.items():
                if key == "before 8.0":                               # the rays of the search stop at the first wall
                    keep, limit = rt._bounce, pg.raytrace.ALL_PAIRS
                    rt._bounce, pg.raytrace.ALL_PAIRS = lambda txs, walls: keep(txs, 0), 0
                p = rt.trace(tx, rx, 3.5e9)
                if key == "before 8.0":
                    rt._bounce, pg.raytrace.ALL_PAIRS = keep, limit
                twice = np.sum(np.abs(p.a) ** 2 * (p.valid & (p.kind == 1) & (p.order == 2))[..., None, None], axis=(1, 2, 3))
                total = power(p)
                d = differences(total, total - twice + every)
                missing[key][0].append(d[:100]), missing[key][1].append(d[100:])
        out[f"{n} houses"] = {}
        for key, (inside, street) in missing.items():
            for place, d in (("inside houses", np.concatenate(inside)), ("in the street", np.concatenate(street))):
                part = [round(100 * float((d > x).mean()), 2) for x in (0.1, 1.0)]
                out[f"{n} houses"][f"{place}, {key}"] = dict(links=len(d), percent_over_01_db=part[0], percent_over_1_db=part[1])
                print(f"{n:4d} houses, {place:13s} {key:12s} {len(d):5d} links: {part[0]:5.2f} % lack more than 0.1 dB, {part[1]:5.2f} % more than 1 dB")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["same", "search"])
    parser.add_argument("--share", type=float, default=1.0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    result = dict(same=same, search=search)[args.part](args.share)
    if args.json:
        data = json.loads(args.json.read_text()) if args.json.exists() else {}
        data[args.part] = result
        args.json.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
