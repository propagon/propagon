"""Echoes of hills as paths of the ray tracer.

``RayTracer(scene, terrain_waves=dict(echoes=12))`` adds to the wave over the ground
(:mod:`~propagon.fullwave.landscape`) what every slope in sight of both ends throws back. The strength is that of
:func:`propagon.surface.echoes`: the radar equation for each piece of ground with its own tilt, size and
distances, and the roughness of :func:`propagon.surface.ground_echo`.

A link gets ``echoes`` paths that stand for all pieces. The pieces are put in the order of their delay, their power is cut into
as many equal shares, and one piece is drawn from each share, the more often the stronger it is. Every path carries
an equal part of the whole power: the sum is exact, and the profile over the delay is that of all pieces, read at as many
points. The draw depends only on the places of the two ends and the seed of the ray tracer, so a link has the same echoes
at every carrier and in every run. The phases are random, as the ground is rough against the wavelength.
"""
from __future__ import annotations

import math
import zlib
from collections import OrderedDict
from threading import Lock

import numpy as np

from ..kernels import HAVE_NUMBA
from .overland import _fast, side_by_side

__all__ = ["HillEchoes"]

_TURNS = 1024                                                              # directions of the horizon around an end


def _radii(first: float, reach: float) -> np.ndarray:
    """Distances at which the horizon is read: every ``first`` m near by, every 1.5 % of the distance further out."""
    r = [first]
    while r[-1] < reach:
        r.append(r[-1] + max(first, 0.015 * r[-1]))
    return np.array(r)


@_fast
def _find(g, table, step, q):
    """Cell of the axis ``g`` that holds ``q``, and the place in it from 0 to 1."""
    n = len(g)
    if q <= g[0]:
        return 0, 0.0
    if q >= g[n - 1]:
        return n - 2, 1.0
    i = table[int((q - g[0]) / step)]
    while i < n - 2 and g[i + 1] <= q:
        i += 1
    return i, (q - g[i]) / (g[i + 1] - g[i])


@_fast
def _ground(gx, gy, z, tx, ty, step, x, y):
    j, u = _find(gx, tx, step, x)
    i, v = _find(gy, ty, step, y)
    return (1 - v) * ((1 - u) * z[i, j] + u * z[i, j + 1]) + v * ((1 - u) * z[i + 1, j] + u * z[i + 1, j + 1])


@_fast
def _horizon(gx, gy, z, tx, ty, step, ex, ey, ez, radii, turns):
    """Steepest view upwards to the ground within each distance, for each direction around an eye."""
    top = np.empty((turns, len(radii)), np.float32)
    for a in range(turns):
        c, s = np.cos(2 * np.pi * a / turns), np.sin(2 * np.pi * a / turns)
        best = -1e9
        for k in range(len(radii)):
            r = radii[k]
            x, y = ex + r * c, ey + r * s
            if gx[0] <= x <= gx[-1] and gy[0] <= y <= gy[-1]:
                best = max(best, (_ground(gx, gy, z, tx, ty, step, x, y) - ez) / r)
            top[a, k] = best
    return top


@_fast
def _open_sky(gx, gy, z, tx, ty, step, x, y, h, ux, uy, rise, start, ceiling):
    """Whether nothing stands between the ground at ``x, y`` and a satellite in the direction ``ux, uy``, ``rise``."""
    r = start
    while True:
        px, py, up = x + r * ux, y + r * uy, h + r * rise
        if up > ceiling or px < gx[0] or px > gx[-1] or py < gy[0] or py > gy[-1]:
            return True
        if _ground(gx, gy, z, tx, ty, step, px, py) > up:
            return False
        r += max(step, 0.02 * r)


@_fast
def _tilt(gx, gy, z, tx, ty, step, x, y, a, b):
    """Height of a piece of ground ``a`` by ``b`` wide, and its slopes towards east and north."""
    hx, hy = max(a / 2, step / 2), max(b / 2, step / 2)
    return (_ground(gx, gy, z, tx, ty, step, x, y), (_ground(gx, gy, z, tx, ty, step, x + hx, y) - _ground(gx, gy, z, tx, ty, step, x - hx, y)) / (2 * hx),
            (_ground(gx, gy, z, tx, ty, step, x, y + hy) - _ground(gx, gy, z, tx, ty, step, x, y - hy)) / (2 * hy))


@_fast
def _tilts(gx, gy, z, tx, ty, step, px, py, pa, pb):
    out = np.empty((len(py), len(px), 3))
    for i in range(len(py)):
        for j in range(len(px)):
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = _tilt(gx, gy, z, tx, ty, step, px[j], py[i], pa[j], pb[i])
    return out


@_fast
def _sum_pieces(gx, gy, z, tx, ty, step, px, py, pa, pb, tilts, e1, e2, top1, top2, radii, far, sky, ceiling, power, out):
    """Every piece that both ends see: its share of the free-space power, the length of its way less the direct one, and its place."""
    turns, d = top2.shape[0], np.sqrt(((e1 - e2) ** 2).sum())
    n = 0
    X, Y, A, B = np.empty(64), np.empty(64), np.empty(64), np.empty(64)
    flat = np.hypot(e1[0] - e2[0], e1[1] - e2[1])
    ux, uy, rise = (e1[0] - e2[0]) / max(flat, 1e-9), (e1[1] - e2[1]) / max(flat, 1e-9), (e1[2] - e2[2]) / max(flat, 1e-9)
    for i in range(len(py)):
        for j in range(len(px)):
            m, first = 1, True
            X[0], Y[0], A[0], B[0] = px[j], py[i], pa[j], pb[i]
            while m:
                m -= 1
                x, y, a, b = X[m], Y[m], A[m], B[m]
                if first:
                    h, sx, sy = tilts[i, j, 0], tilts[i, j, 1], tilts[i, j, 2]
                else:
                    h, sx, sy = _tilt(gx, gy, z, tx, ty, step, x, y, a, b)
                whole, first = first, False
                r1 = np.sqrt((e1[0] - x) ** 2 + (e1[1] - y) ** 2 + (e1[2] - h) ** 2)
                r2 = np.sqrt((e2[0] - x) ** 2 + (e2[1] - y) ** 2 + (e2[2] - h) ** 2)
                if max(a, b) > 0.4 * max(min(r1, r2), 1.0):                      # close to an end: cut in four
                    for q in range(4):
                        X[m], Y[m], A[m], B[m] = x + (0.25 if q & 1 else -0.25) * a, y + (0.25 if q & 2 else -0.25) * b, a / 2, b / 2
                        m += 1
                    continue
                area = np.sqrt(1 + sx * sx + sy * sy)
                c1 = (e1[2] - h - sx * (e1[0] - x) - sy * (e1[1] - y)) / (area * r1)
                c2 = (e2[2] - h - sx * (e2[0] - x) - sy * (e2[1] - y)) / (area * r2)
                if c1 <= 0 or c2 <= 0:
                    continue
                size, hidden = max(a, b, step), False
                for q in range(2):
                    if q == 1 and far:
                        continue
                    e, top = (e2, top2) if q == 0 else (e1, top1)
                    r = np.hypot(x - e[0], y - e[1])
                    k = np.searchsorted(radii, r - 1.5 * size, side="right") - 1    # the ground up to 1.5 pieces before this one
                    if k >= 0:
                        t = int(np.rint(np.arctan2(y - e[1], x - e[0]) / (2 * np.pi) * turns)) % turns
                        if (h - e[2]) / r <= top[t, k] - 1e-9:
                            hidden = True
                            break
                if hidden:
                    continue
                if far:
                    seen = sky[i, j] if whole else -1
                    if seen < 0:
                        seen = 1 if _open_sky(gx, gy, z, tx, ty, step, x, y, h, ux, uy, rise, 1.5 * size, ceiling) else 0
                        if whole:
                            sky[i, j] = seen
                    if not seen:
                        continue
                if n < out.shape[0]:
                    out[n, 0] = (c1 * c2) ** (power / 2) * area * a * b * (d / (r1 * r2)) ** 2 / (4 * np.pi)
                    out[n, 1], out[n, 2], out[n, 3], out[n, 4] = r1 + r2 - d, x, y, h
                    n += 1
    return n


class HillEchoes:
    """The slopes of a terrain, ready for any two ends. ``grid``: width in m of the pieces of ground near the middle; where the points of the
    map lie further apart, the pieces are as wide as these."""

    def __init__(self, terrain, grid: float = 20.0, most: int = 60_000):
        if not HAVE_NUMBA:
            raise ImportError("the echoes of the hills need Numba: pip install numba")
        if terrain.radius is not None:
            raise ValueError("echoes need a terrain in plain coordinates: fetch_heights(..., flat=True)")
        gx, gy, z = (np.ascontiguousarray(v, float) for v in (terrain.x, terrain.y, terrain.z))
        self.step = min(float(np.diff(gx).min()), float(np.diff(gy).min()))
        tables = [np.searchsorted(g, g[0] + np.arange(int((g[-1] - g[0]) / self.step) + 2) * self.step, side="right") - 1 for g in (gx, gy)]
        tables = [np.clip(t, 0, len(g) - 2) for t, g in zip(tables, (gx, gy))]
        self.map = (gx, gy, z, *tables, self.step)
        self.pieces = []
        for g in (gx, gy):
            cuts = [g[0]]
            for q in g[1:]:
                if q - cuts[-1] >= grid * (1 - 1e-9):
                    cuts.append(q)
            cuts = np.array(cuts)
            self.pieces += [(cuts[:-1] + cuts[1:]) / 2, np.diff(cuts)]
        px, pa, py, pb = self.pieces
        self.tilts = _tilts(*self.map, px, py, pa, pb)
        self.radii = _radii(self.step, math.hypot(max(-gx[0], gx[-1]), max(-gy[0], gy[-1])) * 2)
        self.ceiling, self.most = float(z.max()), most
        self.drawn, self.views, self.skies, self.lock = OrderedDict(), OrderedDict(), OrderedDict(), Lock()

    def _kept(self, store, key, make, most):
        with self.lock:
            v = store.pop(key, None)
        v = make() if v is None else v
        with self.lock:
            store[key] = v
            while len(store) > most:
                store.popitem(last=False)
        return v

    def horizon(self, eye) -> np.ndarray:
        """Slope of the highest ground within each of :attr:`radii`, for directions counter-clockwise from east."""
        return self._kept(self.views, tuple(np.round(eye, 3)), lambda: _horizon(*self.map, *(float(v) for v in eye), self.radii, _TURNS), 256)

    def all(self, tx, rx, power: float, far: bool):
        """``(n, 5)``: power, extra length and place of each piece, for a strength of 1."""
        px, pa, py, pb = self.pieces
        tx, rx = np.asarray(tx, float), np.asarray(rx, float)
        sky = self._kept(self.skies, tuple(np.round(tx, 3)), lambda: np.full((len(py), len(px)), -1, np.int8), 8) if far else np.zeros((1, 1), np.int8)
        top2 = self.horizon(rx)
        top1 = top2 if far else self.horizon(tx)
        out = np.empty((len(px) * len(py) + 4000, 5))
        n = _sum_pieces(*self.map, px, py, pa, pb, self.tilts, tx, rx, top1, top2, self.radii, far, sky, self.ceiling, power, out)
        return out[:n].copy()

    def draw(self, tx, rx, n: int, power: float, far: bool, seed: int = 0):
        """The power of all pieces together, and ``n`` of them: extra length ``(n,)`` and place ``(n, 3)``."""
        def make():
            q = self.all(tx, rx, power, far)
            total = float(q[:, 0].sum())
            if not total > 0:
                return 0.0, np.zeros(0), np.zeros((0, 3))
            q = q[np.argsort(q[:, 1], kind="stable")]
            rng = np.random.default_rng([seed & 0xFFFFFFFF, zlib.crc32(np.round(np.r_[tx, rx], 3).tobytes())])
            k = np.searchsorted(np.cumsum(q[:, 0]) / total, (np.arange(n) + rng.random(n)) / n)
            k = np.minimum(k, len(q) - 1)
            return total, q[k, 1], q[k, 2:]
        return self._kept(self.drawn, (tuple(np.round(tx, 3)), tuple(np.round(rx, 3)), n, power, seed), make, self.most)

    def paths(self, tx, rx, use, n: int, strength: float, power: float, far: bool, seed: int = 0):
        """Draws for the receivers ``use`` at once: index of the receiver, share of the free-space power, extra length and place of every path."""
        got = {}

        def one(i):
            got[int(i)] = self.draw(tx, rx[i], n, power, far, seed)
        side_by_side(one, use)
        rows = [(i, *got[int(i)]) for i in use if got[int(i)][0] > 0]
        if not rows:
            return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros((0, 3))
        return (np.concatenate([np.full(len(e), i) for i, _, e, _ in rows]), np.concatenate([np.full(len(e), strength * t / len(e)) for _, t, e, _ in rows]),
                np.concatenate([e for *_, e, _ in rows]), np.concatenate([p for *_, p in rows]))
