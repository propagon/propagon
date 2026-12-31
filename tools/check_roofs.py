"""Checks the waves over the roofs (``RayTracer(roof_waves=True)``) against full solutions of Maxwell's equations.

    python tools/check_roofs.py --json docs/roof-waves.json      # some 40 minutes on one core, up to 2 GB
    python tools/check_roofs.py --mhz 450 --rows 4               # a quick look

A cut through a street in two dimensions: a line source, one to four rows of concrete houses at random (9 to 16 m wide, 11 to 18 m high,
streets of 12 to 24 m) and the ground, which is a mirror. The houses are opaque, with the surface impedance of concrete (ITU-R P.2040). The
field is the solution of a boundary integral equation (Nystroem method, Gauss points in panels that get finer towards every corner). How
good it is shows inside the houses, where it has to vanish.

Compared is the mean power 4 to 16 m behind the last house, 1 to 3 m above the ground, for six heights of the source within 2 m.
``error``: ray tracer minus full solution, positive when it is predicted too strong. The ray tracer gets what a map tells of a house: a box.
"flat": the house is that box. "parapet": the roof has a wall of 0.4 to 1.4 m around it, and the box ends at its top. "gable": the roof
is pitched and 2 to 5 m high, and the box ends half way up, as the median height of a laser survey does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel2

import propagon as pg
from propagon.geometry import SPEED_OF_LIGHT

Q = 10                                                                         # Gauss points per panel
NODE, WEIGHT = np.polynomial.legendre.leggauss(Q)
BARY = np.array([1 / np.prod([a - b for b in NODE if b != a]) for a in NODE])


def concrete(fc):
    return 5.24 - 1j * 0.0462 * (fc / 1e9) ** 0.7822 * 17.98 / (fc / 1e9)


def at_nodes(t):
    """Lagrange polynomials of the Gauss points, at ``t``."""
    d = t[:, None] - NODE
    hit = np.abs(d) < 1e-14
    m = BARY / np.where(hit, 1, d)
    m /= m.sum(1, keepdims=True)
    m[hit.any(1)] = hit[hit.any(1)]
    return m


def panels(outline, size):
    """The ends of the panels along an open outline: ``size`` metres long, and halved six times towards each corner."""
    ends = []
    for a, b in zip(outline[:-1], outline[1:]):
        t = np.linspace(0, 1, max(int(np.ceil(np.hypot(*(b - a)) / size)), 2) + 1)
        fine = t[1] * 0.5 ** np.arange(6, 0, -1)
        t = np.unique(np.r_[t, fine, 1 - fine].round(14))
        ends.append((a + (b - a) * t[:-1, None], a + (b - a) * t[1:, None]))
    return [np.concatenate(e) for e in zip(*ends)]


def green(d, n, k):
    """The field of a line source at the distance ``d (..., 2)`` and its derivative along the normal ``n`` at the source."""
    r = np.hypot(d[..., 0], d[..., 1])
    return -0.25j * hankel2(0, k * r), 0.25j * k * hankel2(1, k * r) * -(d * n).sum(-1) / r


def solve(houses, x0, heights, at, fc, horizontal, size=2.0):
    """Field at the points ``at`` (rows) of line sources at ``x0`` with the ``heights`` (columns), and the largest one left inside the
    houses (over that of the source there)."""
    k, sign = 2 * np.pi * fc / SPEED_OF_LIGHT, -1.0 if horizontal else 1.0     # of the mirror image
    z = 1 / np.sqrt(concrete(fc))
    y = 1j * k / z if horizontal else 1j * k * z
    a, b = (np.concatenate(e) for e in zip(*[panels(np.array(h, float), size * SPEED_OF_LIGHT / fc) for h in houses]))
    mid, half = (a + b) / 2, (b - a) / 2
    length = np.hypot(*half.T)
    along = half / length[:, None]
    normal = np.c_[-along[:, 1], along[:, 0]]
    x = (mid[:, None] + half[:, None] * NODE[:, None]).reshape(-1, 2)

    def matrix(p):
        """What the unknown field at the Gauss points gives at the points ``p``."""
        out = np.zeros((len(p), len(x)), complex)
        w = (length[:, None] * WEIGHT).ravel()
        for up, s in ((1.0, 1.0), (-1.0, sign)):                               # the houses and their mirror images
            flip = np.array([1.0, up])
            xi, ni = x * flip, np.repeat(normal * flip, Q, 0)
            for c in range(0, len(p), 400):
                d = p[c:c + 400, None] - xi
                same = (d == 0).all(-1)
                g, dg = green(np.where(same[..., None], 1.0, d), ni, k)
                out[c:c + 400] += s * np.where(same, 0, dg - y * g) * w
            mi, ti, no = mid * flip, along * flip, normal * flip
            for c in range(0, len(p), 2000):                                   # panels close by: finer towards the point
                d = p[c:c + 2000, None] - mi
                on, off = (d * ti).sum(-1), np.abs((d * no).sum(-1))
                near = np.hypot(np.maximum(np.abs(on) - length, 0), off) / length
                for i, j in np.argwhere(near < 2):
                    t0, cuts = np.clip(on[i, j] / length[j], -1, 1), []
                    for side in (-1, 1):
                        rest, gap = 1 - side * t0, max(near[i, j], 1e-9)
                        if rest > 1e-12:
                            cuts.append(t0 + side * rest * 0.5 ** np.arange(int(np.ceil(np.log2(max(rest / gap, 1)))) + 1))
                    cuts = np.unique(np.r_[t0, np.concatenate(cuts)])
                    m, h = (cuts[:-1] + cuts[1:]) / 2, np.diff(cuts) / 2
                    t, w1 = (m[:, None] + h[:, None] * NODE).ravel(), (h[:, None] * WEIGHT).ravel() * length[j]
                    e = p[c + i] - mi[j] - ti[j] * (t * length[j])[:, None]
                    ok = np.hypot(*e.T) > 0
                    g, dg = green(e[ok], no[j], k)
                    dg = dg * (near[i, j] > 1e-9)                              # none from the panel on which the point lies
                    out[c + i, j * Q:(j + 1) * Q] += s * (((dg - y * g) * w1[ok]) @ at_nodes(t[ok]))
                    e = p[c + i] - xi[j * Q:(j + 1) * Q]                       # in the place of the plain sum
                    same = (e == 0).all(-1)
                    g, dg = green(np.where(same[:, None], 1.0, e), no[j], k)
                    out[c + i, j * Q:(j + 1) * Q] -= s * np.where(same, 0, dg - y * g) * WEIGHT * length[j]
        return out

    def sent(p):
        return np.stack([sum(s * green(p - np.array([x0, up * z0]), np.zeros(2), k)[0] for up, s in ((1, 1.0), (-1, sign))) for z0 in heights], 1)
    m = -matrix(x)
    m[np.arange(len(x)), np.arange(len(x))] += 0.5
    u = lu_solve(lu_factor(m, overwrite_a=True, check_finite=False), sent(x), check_finite=False)
    r = np.random.default_rng(0)
    inside = np.concatenate([np.c_[r.uniform(h[0][0] + 0.5, h[-1][0] - 0.5, 8), r.uniform(1, 8, 8)] for h in houses])
    return sent(at) + matrix(at) @ u, float((np.abs(sent(inside) + matrix(inside) @ u) / np.abs(sent(inside)).max(0)).max())


def house(kind, x, width, height, rng):
    """The outline of a house, and the height of its box in a map."""
    if kind == "parapet":
        up, t = rng.uniform(0.4, 1.4), 0.4
        low = height - up
        return [(x, 0), (x, height), (x + t, height), (x + t, low), (x + width - t, low), (x + width - t, height), (x + width, height), (x + width, 0)], height
    if kind == "gable":
        up = rng.uniform(2, 5)
        return [(x, 0), (x, height - up), (x + width / 2, height), (x + width, height - up), (x + width, 0)], height - up / 2
    return [(x, 0), (x, height), (x + width, height), (x + width, 0)], height


def street(kind, fc, rng):
    """One random cut: errors in dB for both polarizations without and with ``roof_waves``, and what is left inside the houses."""
    x, mast, scene, houses, left = rng.uniform(80, 300), rng.uniform(8, 28), pg.Scene(), [], 0.0
    for _ in range(rng.integers(1, 5)):
        w, h = rng.uniform(9, 16), rng.uniform(11, 18)
        outline, box = house(kind, x, w, h, rng)
        houses.append(outline)
        scene.add_building([(x, -300), (x + w, -300), (x + w, 300), (x, 300)], height=box, material="itu-concrete")
        end, x = x + w, x + w + rng.uniform(12, 24)
    at = np.array([(end + a, b) for a in np.linspace(4, 16, 13) for b in (1.0, 1.5, 2.0, 2.5, 3.0)])
    k, rx, full, got = 2 * np.pi * fc / SPEED_OF_LIGHT, np.c_[at[:, 0], np.zeros(len(at)), at[:, 1]], np.zeros(2), np.zeros((2, 2))
    masts = mast + np.array([-0.9, -0.5, -0.1, 0.2, 0.6, 1.0])
    for j in range(2):
        u, inside = solve(houses, 0.0, masts, at, fc, j == 0)
        full[j] = np.sum(np.abs(u) ** 2) / len(at)
        left = max(left, inside)
    for z in masts:
        for i, more in enumerate((False, True)):
            p = pg.RayTracer(scene, reflection=False, los=False, wall_model="half-space", roof_waves=more).trace([0, 0, z], rx, fc)
            length = np.maximum(p.delay * SPEED_OF_LIGHT, 1.0)
            line = (2 * k * length) ** 2 / (8 * np.pi * k * length)            # from a point source to a line source
            for j, pol in enumerate("HV"):                                     # the ground doubles the mean power in the street
                got[i, j] += 2 * np.where(p.valid, np.nan_to_num(p.path_gain(pol)) * line, 0).sum(1).mean()
    with np.errstate(divide="ignore"):
        return 10 * np.log10(got / full), left


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--mhz", type=float, nargs="+", default=[450.0, 900.0, 1800.0]), a.add_argument("--rows", type=int, default=12, help="streets of each kind")
    a.add_argument("--kinds", nargs="+", default=["flat", "parapet", "gable"]), a.add_argument("--json")
    a, out = a.parse_args(), {}
    for kind in a.kinds:
        for mhz in a.mhz:
            rng = np.random.default_rng(1)
            e, left = (np.array(v) for v in zip(*[street(kind, mhz * 1e6, rng) for _ in range(a.rows)]))
            had = np.isfinite(e[:, 0, 1])
            r = {"streets": a.rows, "with_a_path_over_one_edge": int(had.sum()), "largest_field_left_inside": float(f"{left.max():.1e}")}
            for j, pol in enumerate(("horizontal", "vertical")):
                r[pol] = {"roof_waves": {"mean_db": round(float(e[:, 1, j].mean()), 1), "spread_db": round(float(e[:, 1, j].std()), 1)},
                          "one_edge_where_it_has_a_path": {"mean_db": round(float(e[had, 0, j].mean()), 1), "spread_db": round(float(e[had, 0, j].std()), 1)},
                          "roof_waves_there": {"mean_db": round(float(e[had, 1, j].mean()), 1), "spread_db": round(float(e[had, 1, j].std()), 1)}}
            out[f"{kind}, {mhz:g} MHz"] = r
            print(kind, f"{mhz:g} MHz", json.dumps(r), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
