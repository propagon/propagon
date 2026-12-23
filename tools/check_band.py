"""Checks of propagon.wideband (ray tracing over a whole band).

    python tools/check_band.py scenes             # a band against one trace per frequency
    python tools/check_band.py edges              # exact: pulses around a metal corner (Biot and Tolstoy)
    python tools/check_band.py corners            # corners of concrete, brick, ...: an integral equation solved for the whole block
    python tools/check_band.py beside             # the same with both ends on one side of the corner (two minutes)
    python tools/check_band.py copies             # channels made of several copies per path
    python tools/check_band.py antenna            # a wire antenna solved at a few frequencies, and at the ones between
    python tools/check_band.py board --data ZIP   # measured: a gypsum board from 8 to 12 GHz

Each prints a table and, with ``--json FILE``, updates its entry in the file; ``--web FILE`` does
the same with the curves for the website. The measurements (doi:10.5281/zenodo.15610052, Bernardi,
Vitucci and Degli-Esposti, CC BY 4.0) are not part of the package: download ``data.zip`` from there.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import fullwave as fw

C = pg.SPEED_OF_LIGHT


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-30))


def street(materials=("concrete", "brick", "itu-glass", "concrete")):
    sc = pg.Scene()
    for (x, y), m in zip(((-30, 0), (30, 0), (0, 40), (0, -40)), materials):
        sc.add_building([(x - 12, y - 11), (x + 12, y - 11), (x + 12, y + 11), (x - 12, y + 11)], 15 + 0.1 * x, material=m)
    return sc


def sheet(material, wide=60.0, y=0.0):
    sc = pg.Scene()
    sc.ground_plane = False
    sc.add_mesh(np.array([[-wide, y, -wide], [wide, y, -wide], [wide, y, wide], [-wide, y, wide]]), np.array([[0, 1, 2], [0, 2, 3]]), material=material)
    return sc


# --------------------------------------------------------------------------- #
def scenes():
    """Largest error of the field at a receiver, at frequencies between the traced ones."""
    rng = np.random.default_rng(7)
    rx = np.array([[5.0, -14.0, 1.5], [-3.0, 17.0, 1.5], [2.0, 26.0, 1.5], [47.0, 3.0, 1.5]])
    trees = street()
    trees.add_tree((4, -8), height=8, width=4, medium="conifer")
    mast = street()
    mast.add_pillar("mast", (3.0, -5.0), 0.3, 12.0)
    brick = fw.Cell((0.12, None), 0.1, 4.0 - 0.1j).box((0.015, 0.105), None, (0.015, 0.085), 1.0)
    cases = {
        "street, solid walls": (street(), dict(), (3.1e9, 10.6e9)),
        "street, walls with a back": (street(), dict(wall_model="slab", refraction=True), (57e9, 66e9)),
        "street, rough walls, mixed paths": (street(), dict(scattering=True, mixed=True, max_tiles=100), (24.25e9, 29.5e9)),
        "street with a mast": (mast, dict(), (3.1e9, 10.6e9)),
        "street with a tree": (trees, dict(volume_rays=0), (24.25e9, 29.5e9)),
        "hollow bricks": (sheet(fw.wall_material("bricks", brick, base="itu-brick", register=False, detail=0.6), 9.0, 5.0),
                          dict(wall_model="slab", refraction=True, max_depth=1, diffraction=False), (3.4e9, 3.6e9)),
    }
    out = {}
    for name, (sc, kw, band) in cases.items():
        rt = pg.RayTracer(sc, n_rays=5000, **kw)
        tx, r = ([1.0, 0, 1.5], np.array([[-3, 0, 1.5], [2, 9, 1.5]])) if name == "hollow bricks" else ([0.0, 5.0, 8.0], rx)
        rt.trace(tx, r, band[0])
        t0 = time.perf_counter()
        p = rt.trace_band(tx, r, band)
        t1 = time.perf_counter()
        f = np.sort(rng.uniform(*band, 5))
        H, worst = p.response(f)[..., 0, 0], 0.0
        t2 = time.perf_counter()
        for i, x in enumerate(f):
            q = rt.trace(tx, r, x)
            h = q.a[..., 0, 0] * q.valid * np.exp(-2j * np.pi * np.mod(x * q.delay, 1.0))
            worst = max(worst, float(np.max(np.abs(h.sum(1) - H[:, i]) / np.maximum(np.sqrt((np.abs(h) ** 2).sum(1)), 1e-15))))
        one = (time.perf_counter() - t2) / len(f)
        out[name] = dict(band_ghz=[b / 1e9 for b in band], paths=int(p.valid.sum()), frequencies=len(p.nodes), worst_error_percent=round(100 * worst, 4),
                         seconds=round(t1 - t0, 2), seconds_for_one_frequency=round(one, 3))
        print(f"{name:34s} {out[name]}")
    return out


# --------------------------------------------------------------------------- #
def biot_tolstoy(f, rs, a_s, rr, a_r, soft, wedge=1.5 * np.pi):
    """Field of a point source behind a perfectly conducting edge, exact (Biot and Tolstoy, J. Acoust. Soc. Am. 29,
    1957), for a free field ``exp(-j k R) / R``: an integral over the delay, here with straight pieces between its points."""
    nu, s = np.pi / wedge, -1 if soft else 1
    turns = [(1, np.pi + a_s - a_r), (1, np.pi - a_s + a_r), (s, np.pi + a_s + a_r), (s, np.pi - a_s - a_r)]
    eta = np.linspace(0, 12, 40001)
    tau = np.sqrt(rs ** 2 + rr ** 2 + 2 * rs * rr * np.cosh(eta)) / C
    g = sum(w * np.sin(nu * p) / (np.cosh(nu * eta) - np.cos(nu * p)) for w, p in turns) / tau
    out = []
    for x in f:
        d = 2 * np.pi * x * np.diff(tau)
        small = np.abs(d) < 1e-5
        q = np.where(small, 1.0, d)
        i0 = np.where(small, 1 - 0.5j * d, (1 - np.exp(-1j * q)) / (1j * q))
        i1 = np.where(small, 0.5 - 1j * d / 3, (np.exp(-1j * q) * (1 + 1j * q) - 1) / q ** 2)
        out.append(np.sum(np.diff(eta) * np.exp(-2j * np.pi * x * tau[:-1]) * (g[:-1] * i0 + np.diff(g) * i1)))
    return -nu / (2 * np.pi * C) * np.array(out)


def corner(material):
    sc = pg.Scene()
    sc.ground_plane = False
    sc.add_building([(0, 0), (20, 0), (20, 20), (0, 20)], 60, material=material)
    return pg.RayTracer(sc, max_depth=1, reflection=False)


def around(r, a):
    """A point at the distance ``r`` from the corner, ``a`` degrees from its first wall."""
    return np.array([r * np.cos(np.radians(a)), -r * np.sin(np.radians(a)), 30.0])


def edges():
    rt, out = corner("metal"), {}
    f = np.linspace(3.1e9, 10.6e9, 76)
    worst, curves = [], {}
    for a_s, a_r, rs, rr in ((40, 250, 3.0, 2.0), (60, 262, 5.0, 1.0), (20, 215, 3.0, 2.0), (230, 25, 2.0, 2.0), (30, 240, 1.0, 0.5)):
        p = rt.trace_band(around(rs, a_s), around(rr, a_r)[None], (f[0], f[-1]))
        j = np.nonzero(p.valid[0] & np.isclose(p.delay[0] * C, rs + rr))[0]
        a = p.a_at(f)[:, 0, j].sum(1) * (4 * np.pi * f / C * np.exp(-2j * np.pi * f * (rs + rr) / C))[:, None, None]
        for pol, soft, got in (("V", True, a[:, 0, 0]), ("H", False, -a[:, 1, 1])):
            e = biot_tolstoy(f, rs, np.radians(a_s), rr, np.radians(a_r), soft)
            worst.append(100 * np.sqrt(np.sum(np.abs(got - e) ** 2) / np.sum(np.abs(e) ** 2)))
            print(f"source {rs} m at {a_s}, receiver {rr} m at {a_r} degrees, {pol}: pulse {db(np.mean(np.abs(e)) * (rs + rr)):6.1f} dB below free space, "
                  f"error {worst[-1]:.2f} %")
            if (a_s, a_r) == (40, 250):
                curves[pol] = [db(e * (rs + rr)).round(2).tolist(), db(got * (rs + rr)).round(2).tolist()]
    out = dict(band_ghz=[3.1, 10.6], pulses=len(worst), median_error_percent=round(float(np.median(worst)), 2), worst_error_percent=round(max(worst), 2))
    print(out)
    out["_web"] = dict(f_ghz=(f / 1e9).round(2).tolist(), curves=curves)
    return out


# --------------------------------------------------------------------------- #
def block(eps, hard, side, src, obs, per=10):
    """Field of line sources beside a block of a lossy material, in two dimensions and without approximation:
    Mueller's integral equation of the second kind, constant values on segments that shrink towards the corners.

    The block is ``[0, side] x [-side, 0]``; lengths in wavelengths, ``src (S, 2)``, ``obs (O, 2)``; ``hard``: the magnetic field
    lies along the edges. Returns the total and the free field ``(O, S)``."""
    from scipy.linalg import solve
    from scipy.special import hankel2
    k = 2 * np.pi
    k1 = -1j * k * np.sqrt(-complex(eps))                                     # with a negative imaginary part: waves die out inside
    a = complex(eps) if hard else 1.0
    h = 1 / (per * max(1, abs(np.sqrt(complex(eps)))))
    cuts, d = [0.0], 0.2 * h
    while d < h:
        cuts.append(cuts[-1] + d)
        d *= 1.35
    left = np.array(cuts)
    t = np.r_[left[:-1], np.linspace(left[-1], side - left[-1], int(np.ceil((side - 2 * left[-1]) / h)) + 1), side - left[::-1][1:]]
    P = np.array([(0, 0), (0, -side), (side, -side), (side, 0)], float)
    x, n, L = [], [], []
    for i in range(4):
        u = (P[(i + 1) % 4] - P[i]) / side
        q = P[i] + t[:, None] * u
        x.append(0.5 * (q[1:] + q[:-1]))
        L.append(np.diff(t))
        n.append(np.repeat([[u[1], -u[0]]], len(t) - 1, 0))
    x, n, L = np.concatenate(x), np.concatenate(n), np.concatenate(L)
    N = len(x)
    T = np.stack([-n[:, 1], n[:, 0]], 1)

    def kernels(d, ni, nj, q):
        """Green's function, its normal derivatives at the source and at the target, and both."""
        r = np.sqrt((d ** 2).sum(-1))
        G, G1 = -0.25j * hankel2(0, q * r), 0.25j * q * hankel2(1, q * r)
        c, s = np.einsum("...i,...i->...", d, nj) / r, np.einsum("...i,...i->...", d, ni) / r
        both = np.einsum("...i,...i->...", ni, nj)
        return G, -G1 * c, G1 * s, (G1 / r + q * q * G) * s * c - G1 / r * (both - s * c)

    def change(d, ni, nj):
        g0, g1 = kernels(d, ni, nj, k), kernels(d, ni, nj, k1)
        return g0[0] - a * g1[0], g0[1] - a * g1[1], g0[2] - g1[2], g0[3] - g1[3]
    d = x[:, None] - x[None]
    near = np.sqrt((d ** 2).sum(-1)) < 3 * L
    out = [np.zeros((N, N), complex) for _ in range(4)]
    i, j = np.nonzero(~near)
    for o, v in zip(out, change(d[i, j], n[i], n[j])):
        o[i, j] = v * L[j]
    g, w = np.polynomial.legendre.leggauss(8)
    ends = np.r_[0, 0.5 ** np.arange(12, -1, -1)]
    half = np.concatenate([u + (v - u) * 0.5 * (g + 1) for u, v in zip(ends[:-1], ends[1:])])      # finer towards the middle of the own segment
    whalf = np.concatenate([0.5 * w * (v - u) for u, v in zip(ends[:-1], ends[1:])])
    rules = {True: (np.r_[-half, half] * 0.5, np.r_[whalf, whalf] * 0.5),
             False: (np.concatenate([-0.5 + (u + 0.5 * (g + 1)) / 4 for u in range(4)]), np.tile(0.5 * w / 4, 4))}
    i, j = np.nonzero(near)
    for own, (tt, ww) in rules.items():
        I, J = i[(i == j) == own], j[(i == j) == own]
        dd = x[I][:, None] - x[J][:, None] - tt[None, :, None] * L[J][:, None, None] * T[J][:, None]
        for o, v in zip(out, change(dd, np.broadcast_to(n[I][:, None], dd.shape), np.broadcast_to(n[J][:, None], dd.shape))):
            o[I, J] = v @ ww * L[J]
    S, D, K, M = out
    A = np.block([[D + 0.5 * (1 + a) * np.eye(N), S], [M, K - np.eye(N)]])

    def free(p):
        d = p[:, None] - src[None]
        r = np.sqrt((d ** 2).sum(-1))
        return -0.25j * hankel2(0, k * r), 0.25j * k * (hankel2(1, k * r) / r)[..., None] * d
    u, du = free(x)
    X = solve(A, np.concatenate([-u, -np.einsum("nsi,ni->ns", du, n)]))
    dd = obs[:, None] - x[None]
    G, D, _, _ = kernels(dd, np.broadcast_to(n, dd.shape), np.broadcast_to(n, dd.shape), k)
    u = free(obs)[0]
    return u + (D * L) @ X[:N] + (G * L) @ X[N:], u


def corners():
    """Receivers in the shadow of a corner, 8 wavelengths from the source to the corner and 6 behind it.

    The sources stand 10 to 65 degrees from the wall, and in a second set 4 and 7 degrees, where the wave runs along it."""
    from propagon.raytrace import fresnel_coefficients, utd_coefficients
    fc = 5e9
    lam = C / fc
    a_s, a_r = np.array([10.0, 20, 35, 50, 65, 4, 7]), np.arange(194.0, 264.0, 5.0)
    P = lambda r, a: r * np.stack([np.cos(np.radians(a)), np.sin(np.radians(a))], -1)     # noqa: E731
    out, curves = {}, {}
    k = 2 * np.pi / lam
    for name, eps in (("concrete", 5.31 - 0.43j), ("brick", 3.91 - 0.5j), ("glass", 6.3 - 0.8j), ("wood", 2.0 - 0.4j), ("wet ground", 25 - 6j)):
        m = pg.Material(name, eps.real, 0.0, -eps.imag * 5 * 0.05563, 0.0, (0.1, 100.0))
        assert abs(m.permittivity(fc) - eps) < 0.01 * abs(eps)
        rt = corner(m)
        e = [block(eps, hard, 7.0, P(8.0, a_s), P(6.0, a_r), per=10 if eps.real < 20 else 5)[0] for hard in (False, True)]
        now, old, exact = [], [], []
        for j, b in enumerate(a_s):
            on = np.nonzero(a_r - b > 184)[0]
            p = rt.trace(around(8 * lam, b), np.array([around(6 * lam, a) for a in a_r[on]]), fc)
            i, q = np.nonzero(p.valid & np.isclose(p.delay * C, 14 * lam))
            free = lam / (4 * np.pi * 14 * lam)
            a = np.zeros((len(on), 2, 2), complex)
            np.add.at(a, i, p.a[i, q])
            now.append(db(a[:, [0, 1], [0, 1]] / free))
            exact.append(np.stack([db(x[on, j] / (-0.25j * np.sqrt(2j / (np.pi * 2 * np.pi * 14)))) for x in e], 1))
            # as it was up to version 7.0 when the scene listed the wall next to the source second
            phi, php = 1.5 * np.pi - np.radians(a_r[on]), np.full(len(on), 1.5 * np.pi - np.radians(b))
            r0, rn = fresnel_coefficients(np.array(eps), np.sin(php)), fresnel_coefficients(np.array(eps), np.sin(np.clip(1.5 * np.pi - phi, 0, np.pi)))
            u = utd_coefficients(phi, php, 1.5, k, np.full(len(on), 48 / 14 * lam), np.ones(len(on)), r0=r0, rn=rn)
            old.append(np.stack([db(x * np.sqrt(14 / 48 / lam)) for x in u], 1))
        along = np.concatenate([a - e for a, e in zip(now[5:], exact[5:])])
        now, old, exact = (np.concatenate(x[:5]) for x in (now, old, exact))
        rms = lambda x: np.sqrt(np.mean(x ** 2, 0)).round(2).tolist()     # noqa: E731
        out[name] = dict(permittivity=[eps.real, eps.imag], points=len(exact), median_db=np.median(np.abs(now - exact), 0).round(2).tolist(), rms_db=rms(now - exact),
                         worst_db=np.abs(now - exact).max(0).round(2).tolist(), rms_before_db=rms(old - exact),
                         along_wall=dict(points=len(along), mean_db=along.mean(0).round(2).tolist(), rms_db=rms(along)))
        print(name, out[name])
        if name == "concrete":
            j = 1
            on = np.nonzero(a_r - a_s[j] > 184)[0]
            at = sum(int((a_r - b > 184).sum()) for b in a_s[:j])
            sel = slice(at, at + len(on))
            curves = dict(source_deg=a_s[j], angle_deg=a_r[on].tolist(), exact=exact[sel].round(2).tolist(), now=now[sel].round(2).tolist(), before=old[sel].round(2).tolist())
    out["_web"] = curves
    return out


def beside():
    """Both ends on the same side of a corner: the exact field of the whole block without its direct and reflected waves.

    The other corners of the block answer as well. Six sizes of the block, 1/8 wavelength apart, average them away."""
    from scipy.special import hankel2
    from propagon.raytrace import fresnel_coefficients, utd_coefficients
    fc, rs, rr, k = 5e9, 4.0, 3.0, 2 * np.pi
    lam = C / fc
    a_s, a_r = np.arange(6.0, 135.0, 8.0), np.arange(6.4, 135.0, 8.0)
    P = lambda r, a: r * np.stack([np.cos(np.radians(a)), np.sin(np.radians(a))], -1)     # noqa: E731
    H = lambda r: -0.25j * hankel2(0, k * r)                                               # noqa: E731
    src, obs = P(rs, a_s), P(rr, a_r)
    php, phi = np.radians(np.meshgrid(a_s, a_r))
    image = np.linalg.norm(obs[:, None] - src[None] * [1, -1], axis=-1)
    grazing = np.abs(obs[:, None, 1] + src[None, :, 1]) / image
    out = {}
    for name, eps in (("concrete", 5.31 - 0.43j), ("brick", 3.91 - 0.5j), ("glass", 6.3 - 0.8j), ("wood", 2.0 - 0.4j)):
        m = pg.Material(name, eps.real, 0.0, -eps.imag * 5 * 0.05563, 0.0, (0.1, 100.0))
        rt = corner(m)
        now = np.zeros((2, len(a_r), len(a_s)), complex)
        for j, b in enumerate(a_s):
            p = rt.trace(around(rs * lam, b), np.array([around(rr * lam, a) for a in a_r]), fc)
            i, q = np.nonzero(p.valid & np.isclose(p.delay * C, (rs + rr) * lam))
            for pol in (0, 1):
                np.add.at(now[pol][:, j], i, p.a[i, q][:, pol, pol])
        now = np.abs(now) * 4 * np.pi * (rs + rr)                                   # against free space
        # as it was up to version 7.0: the angles of the arriving ray for the wall that it is closer to, of the leaving ray for the other
        r0, rn = (fresnel_coefficients(np.full(phi.shape, eps), np.sin(x)) for x in (php, 1.5 * np.pi - phi))
        old = np.abs(utd_coefficients(phi, php, 1.5, k, np.full(phi.shape, rs * rr / (rs + rr)), np.ones(phi.shape), r0=r0, rn=rn)) * np.sqrt((rs + rr) / (rs * rr))
        exact = []
        for hard in (False, True):
            field = np.mean([np.subtract(*block(eps, hard, 11 + s / 8, src, obs, per=8)) for s in range(6)], 0)      # without the direct wave
            mirror = fresnel_coefficients(np.full(phi.shape, eps), grazing)[1 if hard else 0] * H(image)
            exact.append(np.abs((field - np.where(phi + php < np.pi, mirror, 0)) / H(rs + rr)))
        off = lambda x: [round(100 * float(np.sqrt(np.mean((a - e) ** 2) / np.mean(e ** 2))), 1) for a, e in zip(x, exact)]      # noqa: E731
        out[name] = dict(links=phi.size, error_percent=off(now), error_before_percent=off(old))
        print(name, out[name])
    return out


# --------------------------------------------------------------------------- #
def copies():
    """Error of the frequency response of a channel, for a phone behind the walls of a street and for a large array."""
    out = {}
    rt = pg.RayTracer(street(), n_rays=5000, wall_model="slab")
    rx = [[5.0, -14.0, 1.5], [-3.0, 17.0, 1.5], [2.0, 26.0, 1.5]]
    array = pg.AntennaArray(rows=1, cols=32, polarization="V", fc=61.5e9)
    for name, tx_array in (("one antenna, 57 to 66 GHz", None), ("32 antennas, 57 to 66 GHz", array)):
        p = rt.trace_band([0, 5, 8.0], rx, (57e9, 66e9))
        f = np.linspace(57e9, 66e9, 801)
        H = p.response(f, tx_array)
        row = {}
        for taps in (1, 3, 5, 9, 17, None):
            ch = p.to_channel(tx_array, taps=taps)
            G = np.stack([c.frequency_response(1.0, carriers=f - p.fc, excess_delay=False)[0] for c in ch])
            e = np.sqrt(np.mean(np.abs(G - H) ** 2, (1, 2, 3)) / np.mean(np.abs(H) ** 2, (1, 2, 3)))
            row[str(taps or "as many as needed")] = dict(error_percent=(100 * e).round(1).tolist(), copies=[c.path_info["taps"] for c in ch])
        out[name] = row
        print(name, json.dumps(row))
    return out


def antenna():
    """Wires of 40 mm fed in the middle, over 2 to 11 GHz, against solutions at frequencies in between."""
    out = {}
    for radius in (0.2e-3, 2e-3):
        wire = fw.Model(*fw.dipole(0.04, radius=radius, segments=24))
        solve = lambda f: wire.solve(f).pattern_array(res_deg=6.0)     # noqa: B023, E731
        t0 = time.perf_counter()
        band = pg.BandAntenna.over((2e9, 11e9), solve)
        t1 = time.perf_counter()
        f = np.random.default_rng(5).uniform(2e9, 11e9, 20)
        exact = [solve(x) for x in f]
        top = max(np.max(np.abs(x.e_theta)) for x in band.arrays)
        err = [float(np.max(np.abs(band.with_fc(x).e_theta - e.e_theta)) / top) for x, e in zip(f, exact)]
        out[f"{1e3 * radius:g} mm"] = dict(solutions=len(band.freqs), seconds=round(t1 - t0, 1), median_error_percent=round(100 * float(np.median(err)), 2),
                                         worst_error_percent=round(100 * max(err), 2))
        print(radius, out[f"{1e3 * radius:g} mm"])
    return out


# --------------------------------------------------------------------------- #
def board(data):
    """A gypsum board, measured with two horns: transmitter 45 degrees from the normal, receiver at 30 to 60 degrees."""
    rows = {}
    with zipfile.ZipFile(data) as z:
        for i in z.infolist():
            if "Gypsum Board Only" in i.filename and i.filename.endswith(".s2p"):
                text = z.read(i).decode("latin1").splitlines()
                rows[i.filename.split("/")[-1]] = np.array([[float(x) for x in line.split()] for line in text if line and line[0] not in "!#"])

    def gated(r, way, before=0.4, after=0.5):
        """S21 without what arrives earlier or later."""
        f = r[:, 0]
        s = 10 ** (r[:, 3] / 20) * np.exp(1j * np.radians(r[:, 4]))
        m = 16 * len(f)
        d = np.arange(m) / (m * (f[1] - f[0])) * C
        g = np.clip((d - way + before) / 0.15 + 1, 0, 1) * np.clip((way + after - d) / 0.15 + 1, 0, 1)
        return f, np.fft.fft(np.fft.ifft(s, m) * (0.5 - 0.5 * np.cos(np.pi * g)))[:len(f)]
    # ways found in the data: 3.56 m between the horns face to face, 4.67 m over the board with 1.60 + 2.45 m given: the
    # waves start 0.31 m behind the front of each horn
    face, over = 3.558, 4.67
    f, ref = gated(next(v for k, v in rows.items() if "FreeSpace" in k), face)
    back = 0.5 * (over - 1.60 - 2.45)
    on = (f > 8.2e9) & (f < 11.8e9)
    place = lambda r, a: np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), 0.0])     # noqa: E731
    tx, meas, rxs = place(1.60 + back, 135), {}, {}
    for a in (30, 40, 50, 60):
        rxs[a] = place(2.45 + back, a)
        way = np.linalg.norm(rxs[a] - tx * [1, -1, 1])
        meas[a] = np.abs(gated(rows[f"GypsumBoardOnly_RX{a}_TX135.s2p"], over)[1] / ref) * way / face

    def model(thickness, angles):
        m = pg.materials.get_material("itu-plasterboard")
        import dataclasses
        rt = pg.RayTracer(sheet(dataclasses.replace(m, name="board", thickness=thickness)), wall_model="slab", max_depth=1, los=False, diffraction=False)
        p = rt.trace_band(tx, np.array([rxs[a] for a in angles]), (f[0], f[-1]))
        H = p.response(f)[..., 0, 0]
        way = np.array([np.linalg.norm(rxs[a] - tx * [1, -1, 1]) for a in angles])
        return np.abs(H) * (4 * np.pi * f / C * way[:, None]), len(p.nodes)
    low = lambda x: f[on][np.argmin(x[on])] / 1e9     # noqa: E731
    # only the thickness is not in the data: found from one of the four receivers
    best = min((abs(low(model(t, [50])[0][0]) - low(meas[50])), t) for t in np.arange(9e-3, 16e-3, 1e-4))[1]
    sim, nodes = model(best, list(meas))
    out = dict(thickness_mm=round(1e3 * best, 1), frequencies=nodes, receivers={})
    for (a, m), s in zip(meas.items(), sim):
        d = np.maximum(db(s[on]), -25) - np.maximum(db(m[on]), -25)
        out["receivers"][str(a)] = dict(dip_measured_ghz=round(low(m), 2), dip_simulated_ghz=round(low(s), 2), mean_db=round(float(d.mean()), 1), spread_db=round(float(d.std()), 1))
        print(a, out["receivers"][str(a)])
    out["_web"] = dict(f_ghz=(f[::20] / 1e9).round(3).tolist(), measured={str(a): db(m[::20]).round(1).tolist() for a, m in meas.items()},
                       simulated={str(a): db(s[::20]).round(1).tolist() for a, s in zip(meas, sim)})
    return out


def main():
    parts = {"scenes": scenes, "edges": edges, "corners": corners, "beside": beside, "copies": copies, "antenna": antenna, "board": board}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--data", type=Path, help="the file with the measured walls")
    p.add_argument("--json", type=Path)
    p.add_argument("--web", type=Path)
    a = p.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    for name in a.part or [k for k in parts if k != "board" or a.data]:
        got = parts[name](a.data) if name == "board" else parts[name]()
        web = got.pop("_web", None)
        for path, x in ((a.json, got), (a.web, web)):
            if path and x:
                old = json.loads(path.read_text()) if path.exists() else {}
                old[name] = x
                path.write_text(json.dumps(old, indent=1) + "\n")


if __name__ == "__main__":
    main()
