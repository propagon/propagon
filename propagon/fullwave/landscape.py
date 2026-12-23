"""Real ground in the ray tracer: hills, craters and dunes (8.0).

::

    site = pp.fetch_heights("moon", -89.45, -137.3, 8000, spacing=5)      # or propagon.fetch_dem(...) on Earth
    scene = pg.Scene()
    site.add_to(scene, mesh=False)
    scene.add_building(...)                                               # a habitat, a lander, a mast ...
    paths = pg.RayTracer(scene, terrain_waves=True).trace(tx, rx, 2.4e9)

Rays see a height map as thousands of flat triangles: each one reflects, each
crest has several edges, and the sum depends on where the corners happen to
lie. With ``terrain_waves`` the ray tracer solves the wave equation on the slice
of ground below each path instead (:class:`~propagon.fullwave.TerrainWave`), and
keeps rays for buildings, vehicles, trees and people. Every receiver then gets

* the straight path if it sees the antenna. As long as the wave off the ground
  takes less than one wavelength longer, both are one path (kind ``"LOS"``) with
  their common field, since nothing can tell them apart;
* otherwise a second path (kind ``"terrain"``) with everything that the ground
  adds. It points to the place where the shortest way touches the ground;
* behind a hill only the path of kind ``"terrain"``. Its delay and directions are
  those of a string stretched over the crests.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .overland import TerrainWave, _fast

__all__ = ["over_terrain", "terrain_slice", "Hills"]

KIND_TERRAIN = 11


class Hills:
    """What a ray tracer keeps between traces: the things that are not ground, and the slices solved last."""

    def __init__(self, triangles, most: int = 400_000):
        from ..rtcore import BVH
        self.others = BVH(triangles) if len(triangles) else None
        self.waves, self.most = OrderedDict(), most

    def blocked(self, a, b):
        """Whether buildings and objects stand between ``a`` and ``b``."""
        if self.others is None or not len(a):
            return np.zeros(len(a), bool)
        return self.others.any_hit(a, b, 1e-3)

    def wave(self, key, reach, solve):
        """The slice ``key``, solved up to ``reach`` m or further."""
        w = self.waves.pop(key, None)
        if w is None or w.end < reach:
            w = solve()
        self.waves[key] = w
        while len(self.waves) > 1 and sum(q.panels for q in self.waves.values()) > self.most:
            self.waves.popitem(last=False)
        return w


def terrain_slice(terrain, start, azimuth: float, length: float, before: float = 0.0, step: float | None = None):
    """Distances and heights of the ground along a line of a :class:`~propagon.terrain.Terrain`,
    from ``before`` m behind ``start (x, y)`` to ``length`` m ahead. ``azimuth``: angle in
    radians from the x axis (east) towards the y axis."""
    step = step or min(terrain.resolution)
    s = np.arange(-int(np.ceil(before / step)), int(np.ceil(length / step)) + 2) * step
    return s, terrain.height(start[0] + s * np.cos(azimuth), start[1] + s * np.sin(azimuth), smooth=True)


@_fast
def _strings(X, Z, xs, zs, xr, zr):
    """A string stretched from the antenna over the ground ``X, Z`` to each place (sorted by
    distance): first and last point of the ground that it touches (-1: none) and its length."""
    M = len(xr)
    first, last, length = np.full(M, -1), np.full(M, -1), np.empty(M)
    hull, run, top, i = np.full(len(X) + 1, -1), np.zeros(len(X) + 1), 0, 0           # hull[0] is the antenna
    for m in range(M + 1):
        while i < len(X) and (m == M or X[i] < xr[m]):
            if m == M:
                break
            while top > 0:
                b = hull[top]
                xa, za = (xs, zs) if top == 1 else (X[hull[top - 1]], Z[hull[top - 1]])
                if (Z[b] - za) * (X[i] - xa) > (Z[i] - za) * (X[b] - xa):
                    break
                top -= 1
            xa, za = (xs, zs) if top == 0 else (X[hull[top]], Z[hull[top]])
            top += 1
            hull[top], run[top] = i, run[top - 1] + np.hypot(X[i] - xa, Z[i] - za)
            i += 1
        if m == M:
            break
        t = top
        while t > 0:
            b = hull[t]
            xa, za = (xs, zs) if t == 1 else (X[hull[t - 1]], Z[hull[t - 1]])
            if (Z[b] - za) * (xr[m] - xa) > (zr[m] - za) * (X[b] - xa):
                break
            t -= 1
        xa, za = (xs, zs) if t == 0 else (X[hull[t]], Z[hull[t]])
        length[m] = run[t] + np.hypot(xr[m] - xa, zr[m] - za)
        if t > 0:
            first[m], last[m] = hull[1], hull[t]
    return first, last, length


def _shortest(X, Z, xs, zs, xr, zr):
    """Place on the ground (its fraction along ``X``) that makes the way antenna - ground - receiver shortest."""
    down, at = np.hypot(X - xs, Z - zs), np.empty(len(xr))
    for m in range(len(xr)):
        n = max(int(np.searchsorted(X, xr[m])), 2)
        way = down[:n] + np.hypot(X[:n] - xr[m], Z[:n] - zr[m])
        i = int(np.argmin(way))
        at[m] = i
        if 0 < i < n - 1:                                                      # the lowest point of a parabola through three
            (a, b, c), h, g = way[i - 1:i + 2], X[i] - X[i - 1], X[i + 1] - X[i]
            u, v = (b - a) / h, (c - b) / g
            if v > u:
                t = -(u * g + v * h) / (2 * (v - u))
                at[m] = i + (t / g if t > 0 else t / h)
    return at


def _groups(distance, azimuth, side):
    """Share slices: receivers at most ``side`` m beside a common line."""
    order = np.argsort(azimuth, kind="stable")
    out, i = [], 0
    while i < len(order):
        j, far = i + 1, distance[order[i]]
        while j < len(order):
            far_ = max(far, distance[order[j]])
            if (azimuth[order[j]] - azimuth[order[i]]) * far_ > 2 * side + 1e-9:
                break
            j, far = j + 1, far_
        out.append((0.5 * (azimuth[order[i]] + azimuth[order[j - 1]]), order[i:j]))
        i = j
    return out


def _ground_of(scene, terrain):
    """The material of the terrain as :class:`TerrainWave` takes it."""
    m = next((q for q in scene.materials if q.name == terrain.material), None)
    if m is None:
        from ..materials import get_material
        m = get_material(terrain.material)
    return m.surface.ground if getattr(getattr(m, "surface", None), "always", False) else m


def over_terrain(rt, tx, rx, fc, recs, side: float | None = None, detail: float = 0.2, average: float = 0.0):
    """The path records of a :class:`~propagon.raytrace.RayTracer` with the waves over its terrain.

    The options are those of ``RayTracer(terrain_waves={...})``. ``side``: receivers
    at most this far (m) beside a common line share one slice of ground (default: a
    tenth of the spacing of the height map; maps use half a cell). ``detail``: as in
    :class:`TerrainWave`. ``average``: length in m along the way over which the power
    at a receiver is averaged, for maps without the small ripples."""
    from ..raytrace import INTER_DIFFRACTION, INTER_REFLECTION, KIND_LOS, KIND_PENETRATION, _select
    ter, hills = rt.scene.terrain, rt._hills
    k, band = 2 * np.pi * fc / SPEED_OF_LIGHT, getattr(rt, "_band", None)
    whole = 2 * SPEED_OF_LIGHT / (band[0] + band[1]) if band is not None else SPEED_OF_LIGHT / fc
    side = side if side is not None else max(rt._side or 0.0, 0.1 * min(ter.resolution))
    # rays that only meet ground give way
    kept = []
    for r in recs:
        if r is None or not len(r["rx"]):
            continue
        f, order = np.asarray(r["faces"], int), np.asarray(r["order"])[:, None]
        inter = r.get("inter", np.full(f.shape, INTER_REFLECTION if r["kind"][0] == 1 else INTER_DIFFRACTION))
        soil = (inter == INTER_REFLECTION) & (f >= 0) & rt._ground_face[np.maximum(f, 0)] if len(rt._ground_face) else np.zeros(f.shape, bool)
        only = (soil | (np.arange(f.shape[1]) >= order)).all(1)
        r = _select(r, ~(only & (r["order"] > 0)) & (r["kind"] != KIND_LOS))
        if r is not None:
            kept.append(r)
    level = ter.height(rx[:, 0], rx[:, 1])
    up, mast = rx[:, 2] - level, tx[2] - float(ter.height(tx[0], tx[1]))
    if mast <= 0:
        raise ValueError("the transmitter is below the ground")
    d = rx[:, :2] - tx[:2]
    far, az = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    use = np.nonzero(up > 0)[0]
    ground = _ground_of(rt.scene, ter)
    rough = rt.roughness.get(ter.material, 0.0) if isinstance(rt.roughness, dict) else rt.roughness
    lam, step = SPEED_OF_LIGHT / fc, min(ter.resolution)
    before, beyond = max(4 * lam + mast, 2 * step), 8 * lam + 2 * step + average
    out = {name: np.zeros((len(rx),) + shape, kind) for name, shape, kind in
           (("field", (2,), complex), ("seen", (), bool), ("way", (), float), ("direct", (), float), ("out", (3,), float), ("back", (3,), float),
            ("out0", (3,), float), ("back0", (3,), float), ("points", (2, 3), float))}
    for angle, who in _groups(far[use], az[use], side):
        who = use[who]
        x = np.maximum(far[who], 0.5 * lam)
        reach = float(x.max())

        def solve(angle=angle, reach=reach):
            s, z = terrain_slice(ter, tx, angle, reach + beyond, before)
            return TerrainWave(s, z, fc, mast, ground=ground, radius=ter.radius, detail=detail, length=reach + beyond, roughness=rough)
        w = hills.wave((round(fc), *np.round(tx, 6), round(angle, 9), detail), reach, solve)
        _measure(w, x, up[who], step, average, who, out, az[who], tx, rx)
    # what stands between
    seen, u = out["seen"], np.zeros(len(rx), bool)
    u[use] = True
    lift = np.array([0, 0, 0.05])
    free0 = ~hills.blocked(np.repeat(tx[None], len(rx), 0), rx)
    one = seen & (out["way"] - out["direct"] < whole) & rt.use_los
    P, Q = out["points"][:, 0] + lift, out["points"][:, 1] + lift
    free1 = ~(hills.blocked(np.repeat(tx[None], len(rx), 0), P) | hills.blocked(Q, rx))
    amp = lam / (4 * np.pi * np.maximum(out["direct"], 1e-3))
    turn = np.exp(1j * k * (out["way"] - out["direct"]))                       # the record's delay is that of the way over the ground

    def record(sel, field, delay, dod, doa, kind, points):
        a = np.zeros((len(sel), 2, 2), complex)
        a[:, 0, 0], a[:, 1, 1] = field[:, 0], -field[:, 1]
        return dict(rx=sel, a=a * amp[sel, None, None], delay=delay[sel] / SPEED_OF_LIGHT, dod=dod[sel], doa=doa[sel], kind=np.full(len(sel), kind),
                    order=np.full(len(sel), points.shape[1]), points=points, faces=np.full(points.shape[:2], -1),
                    inter=np.full(points.shape[:2], INTER_DIFFRACTION if points.shape[1] == 2 else INTER_REFLECTION))
    none = np.zeros((len(rx), 0, 3))
    i = np.nonzero(u & seen & free0 & rt.use_los)[0]
    if len(i):
        kept.append(record(i, np.where(one[i, None], out["field"][i], 1.0), out["direct"], out["out0"], out["back0"], KIND_LOS, none[i]))
    i = np.nonzero(u & seen & ~one & free1)[0]
    if len(i):
        kept.append(record(i, (out["field"][i] - 1) * turn[i, None], out["way"], out["out"], out["back"], KIND_TERRAIN, out["points"][i, :1]))
    i = np.nonzero(u & ~seen & free1)[0]
    if len(i):
        kept.append(record(i, out["field"][i] * turn[i, None], out["way"], out["out"], out["back"], KIND_TERRAIN, out["points"][i]))
    kept = [_select(r, seen[r["rx"]] | (r["kind"] != KIND_PENETRATION)) for r in kept]        # nothing passes through a hill
    return [r for r in kept if r is not None]


def _measure(w, x, h, step, average, who, out, az, tx, rx):
    """Field, ways and directions at the receivers ``who`` of one slice."""
    field = np.stack(w._radiate(x, h + w.surface(x)))
    if average > 0:                                                            # the power around the place, with the phase at the place
        t = (np.arange(8) + 0.5) / 8 - 0.5
        xx = np.maximum(x[:, None] + average * t, 0.5 * w.wavelength)
        power = np.mean(np.abs(np.stack(w._radiate(xx.ravel(), (h[:, None] + w.surface(xx)).ravel())).reshape(2, len(x), -1)) ** 2, -1)
        field = np.sqrt(power) * np.exp(1j * np.angle(field))
    q = np.r_[np.arange(1, int(np.ceil(x.max() / step)) * 2 + 1) * step / 2, w.height * np.geomspace(0.05, 20, 60)]
    q = np.unique(q[q <= max(x.max(), step / 2)])
    X, Z = w._plane(q, w.surface(q))
    xs, zs = w.source
    xr, zr = w._plane(x, h + w.surface(x))
    order = np.argsort(xr, kind="stable")
    first, last, way = (np.empty(len(x), t) for t in (int, int, float))
    first[order], last[order], way[order] = _strings(X, Z, xs, zs, xr[order], zr[order])
    seen = first < 0
    at = np.stack([first, last], 1).astype(float)
    if seen.any():
        at[seen] = _shortest(X, Z, xs, zs, xr[seen], zr[seen])[:, None]
    n = np.arange(len(X))
    px, pz, along = (np.interp(at, n, v) for v in (X, Z, q))
    direct = np.hypot(xr - xs, zr - zs)
    way = np.where(seen, np.hypot(px[:, 0] - xs, pz[:, 0] - zs) + np.hypot(xr - px[:, 0], zr - pz[:, 0]), way)
    tilt = x / w.radius if w.radius else np.zeros(len(x))                      # level at the receiver against level at the antenna
    flat = np.stack([np.cos(az), np.sin(az)], 1)

    def to(dx, dz, tilt=0.0):
        """Unit vector for a step in the slice, in the frame of the place."""
        ahead, up = dx * np.cos(tilt) - dz * np.sin(tilt), dx * np.sin(tilt) + dz * np.cos(tilt)
        r = np.maximum(np.hypot(ahead, up), 1e-12)
        return np.c_[flat * (ahead / r)[:, None], up / r]
    out["field"][who], out["seen"][who], out["way"][who], out["direct"][who] = field.T, seen, way, direct
    out["out0"][who], out["back0"][who] = to(xr - xs, zr - zs), to(xs - xr, zs - zr, tilt)
    out["out"][who], out["back"][who] = to(px[:, 0] - xs, pz[:, 0] - zs), to(px[:, 1] - xr, pz[:, 1] - zr, tilt)
    base = tx[2] - w.height - float(w.surface(0.0))                            # slice heights to those of the scene
    for j in range(2):
        out["points"][who, j] = np.c_[tx[:2] + flat * along[:, j:j + 1], base + np.interp(at[:, j], n, w.surface(q))]
