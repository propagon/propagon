"""Antennas that people wear and hold, and the waves that creep over the body between them (7.7).

>>> anna = scene.add_person("anna", position=(4, 1.5), heading=90, speed=1.4)
>>> watch, belt = anna.wear("left wrist"), anna.wear("belly")
>>> rt.trace(watch, belt, 2.45e9)                                             # from the wrist around the body to the belt
>>> rt.trace_series(watch, belt, 2.45e9, times)                                # while she walks

Two antennas on opposite sides of a body talk over the skin. The wave follows
the shortest ways around, like a rubber band that is pulled tight between both antennas: to the
left, to the right, over a shoulder. :func:`ways_around` finds them.

Method
------
* **Ways.** In every plane through both antennas the tight band around the sections of the parts follows from their
  support functions. Where its length over the angle of the plane is shortest or longest there is a ray.
* **Strength.** Fock's field for the heights of both ends (:func:`~propagon.fullwave.creeping.fock_field`), with the curvature
  along the way: ``xi = int (k / 2)^(1/3) rho^(-2/3) ds``. Rays spread sideways like geodesics, with the Gaussian curvature
  ``K`` of the surface: ``J'' = -K J``. Where many ways meet, as behind a sphere, the infinite value of a single ray gives way to
  its share of the whole ring of rays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodies import Rays, _no_rays, _Stack, felt_radius, turned
from .fullwave.creeping import fock_field
from .movers import _dot

__all__ = ["Ways", "find_ways", "ways_around"]

PLANES, TURNS = 24, 49                                                       # half planes around the straight line, directions of the band in each
REACH = (1.9, 2.6)                                                           # height of the lower antenna (m l / rho) between which this method fades out


def _roundness(power):
    """Half axes of the ellipsoid with about the same shadow as a box with round sides, relative to those of the box."""
    p, q = (1 + 0.5 * (2 ** (0.5 - 1 / np.asarray(e, float)) - 1) for e in power)
    return np.stack([p, p, q], -1)


class _Sections:
    """The sections of all parts with planes through ``S``, as if they were ellipsoids: ellipses with the centres ``g`` and matrices
    ``G`` in the coordinates along ``u (M, 3)`` and ``e (M, J, 3)``."""

    def __init__(self, parts, S, u, e):
        B = np.array([R * (s.semi * _roundness(s.power)) for s, R, _ in parts])
        c = np.array([c for *_, c in parts]) - S
        uu = np.broadcast_to(u[:, None], e.shape)
        N = np.cross(uu, e)
        Bu, Be, BN = (np.einsum("pki,mjk->mjpi", B, v) for v in (uu, e, N))
        cu, ce, cN = (np.einsum("pk,mjk->mjp", c, v) for v in (uu, e, N))
        n2, uN, eN = np.sum(BN * BN, -1), np.sum(Bu * BN, -1), np.sum(Be * BN, -1)
        self.hit = cN * cN < 0.999 * n2
        self.g = np.stack([cu - cN * uN / n2, ce - cN * eN / n2], -1)
        self.G = np.maximum(1 - cN * cN / n2, 0)[..., None] * np.stack(
            [np.sum(Bu * Bu, -1) - uN * uN / n2, np.sum(Bu * Be, -1) - uN * eN / n2, np.sum(Be * Be, -1) - eN * eN / n2], -1)

    def support(self, nu):
        """How far every section ``(M, J, P)`` reaches along the directions ``nu (K, 2)``."""
        h = self.g @ nu.T + np.sqrt(np.maximum(self.G @ np.stack([nu[:, 0] ** 2, 2 * nu[:, 0] * nu[:, 1], nu[:, 1] ** 2]), 0))
        return np.where(self.hit[..., None], h, -np.inf)


def _band(h, D, om):
    """The tight band around a body with the support function ``h (..., K)`` over the directions ``om`` of the band (falling, evenly spaced), from
    the origin to the point at the distance ``D`` along the first axis: ``(ok, direction where it meets the body, direction
    where it leaves it, length, which directions touch the body)``."""
    K, w = len(om), om[0] - om[1]
    far = D[..., None] * np.sin(om)
    idx, at = np.arange(K), lambda f, q: np.take_along_axis(f, q[..., None], -1)[..., 0]
    hp = h + far
    ks, kp = np.argmin(np.where(om > -0.5, h, np.inf), -1), np.argmin(np.where(om < 0.5, hp, np.inf), -1)
    ok = np.isfinite(h[..., 0]) & (at(h, ks) < 0) & (at(hp, kp) < 0)
    i = np.argmax((idx > ks[..., None]) & (h >= 0), -1)                      # first direction on the body, and the last
    j = K - 1 - np.argmax(((idx < kp[..., None]) & (hp >= 0))[..., ::-1], -1)
    ok &= (i > 0) & (j < K - 1) & (i <= j)
    i, j = np.where(ok, i, 1), np.where(ok, j, K - 2)
    h = np.where(np.isfinite(h), h, 0)
    hp = h + far
    a, b = np.maximum(at(h, i), 0), np.maximum(at(hp, j), 0)
    ti, tj = a / np.maximum(a - at(h, i - 1), 1e-15), b / np.maximum(b - at(hp, j + 1), 1e-15)
    ti, tj = np.clip(ti, 0, 1), np.clip(tj, 0, 1)
    first, last = om[i] + ti * w, om[j] - tj * w
    on = (idx >= i[..., None]) & (idx <= j[..., None])
    share = on * 1.0 - 0.5 * (idx == i[..., None]) * (1 - ti[..., None]) - 0.5 * (idx == j[..., None]) * (1 - tj[..., None])
    length = np.sum(h * share, -1) * w - 0.5 * tj * w * D * np.sin(last) + D * np.cos(last)
    return ok, first, last, length, on


def _touch(shapes, nu, N, off, steps: int = 9):
    """Points of the sections of ``shapes`` with the planes ``N . x = off`` that lie farthest along ``nu (n, 3)``; one shape per row, in its own frame.
    Rows without a section give points at minus infinity."""
    A = shapes.semi * _roundness(shapes.power)
    a, b = nu * A, N * A
    n2, ab = _dot(b, b), _dot(a, b)
    hit = np.abs(off) < 0.999 * _dot(N, shapes.support(N))
    f = np.sqrt(np.maximum(1 - off * off / n2, 1e-3))
    mu = (off * np.sqrt(np.maximum(_dot(a, a) - ab * ab / n2, 1e-18)) / f - ab) / n2       # exact for an ellipsoid
    lo, hi, old = np.full(len(mu), -np.inf), np.full(len(mu), np.inf), None
    for _ in range(steps):
        F = _dot(N, shapes.support(nu + mu[:, None] * N)) - off              # grows with mu
        if np.abs(F[hit]).max(initial=0) < 1e-7:
            break
        lo, hi = np.where(F < 0, mu, lo), np.where(F >= 0, mu, hi)
        m = a + mu[:, None] * b
        s = np.linalg.norm(m, axis=1)
        slope = np.maximum(n2 * s * s - _dot(m, b) ** 2, 1e-18) / s ** 3
        if old is not None:
            step = np.where(np.abs(mu - old[0]) > 1e-13, mu - old[0], 1)
            secant = (F - old[1]) / step
            slope = np.where(secant > 0.03 * slope, secant, slope)
        old, new = (mu, F), mu - F / slope
        both = np.isfinite(lo) & np.isfinite(hi)
        mu = np.where(both & ~((new > lo) & (new < hi)), 0.5 * (np.where(both, lo, 0) + np.where(both, hi, 0)), new)
    return np.where(hit[:, None], shapes.support(nu + mu[:, None] * N), -np.inf)


class _Bands:
    """Tight bands around the true shapes: one row per plane, with the parts ``use (R, P)`` that they touch."""

    def __init__(self, parts, S, u, e, D, use):
        self.S, self.u, self.e, self.D, self.N = S, u, e, D, np.cross(u, e)
        self.shapes = [s for s, _, _ in parts]
        self.R, self.c = np.array([R for _, R, _ in parts]), np.array([c for *_, c in parts]) - S
        self.row, self.part = np.nonzero(use)
        self.slot = np.concatenate([np.arange(n) for n in np.bincount(self.row, minlength=len(u))]).astype(int)

    def along(self, om):
        """Direction of the band and its outward normal for the angles ``om (R, Q)``."""
        c, s = np.cos(om)[..., None], np.sin(om)[..., None]
        return c * self.u[:, None] + s * self.e[:, None], c * self.e[:, None] - s * self.u[:, None]

    def support(self, om):
        """``(h (R, Q), points (R, Q, 3) relative to S, part (R, Q))`` for the angles ``om (R, Q)`` of the band."""
        Q, T = om.shape[1], len(self.row)
        nu = self.along(om)[1][self.row]                                     # (T, Q, 3)
        R, c, N = self.R[self.part], self.c[self.part], self.N[self.row]
        x = _touch(_Stack(self.shapes, np.repeat(self.part, Q)), np.einsum("tji,tqj->tqi", R, nu).reshape(-1, 3),
                   np.repeat(np.einsum("tji,tj->ti", R, N), Q, 0), np.repeat(-_dot(N, c), Q)).reshape(T, Q, 3)
        miss = ~np.isfinite(x[..., 0])
        x = np.einsum("tij,tqj->tqi", R, np.where(miss[..., None], 0, x)) + c[:, None]
        n = self.slot.max() + 1
        h, X, who = np.full((len(om), n, Q), -np.inf), np.zeros((len(om), n, Q, 3)), np.zeros((len(om), n), int)
        h[self.row, self.slot] = np.where(miss, -np.inf, np.sum(x * nu, -1))
        X[self.row, self.slot], who[self.row, self.slot] = x, self.part
        top = np.argmax(h, 1)                                                # (R, Q)
        r, q = np.arange(len(om))[:, None], np.arange(Q)
        return h[r, top, q], X[r, top, q], who[r, top]

    def pull(self, first, last, steps: int = 5):
        """Exact directions in which the band leaves ``S`` and arrives, from first guesses."""
        for _ in range(steps):
            h, x, _ = self.support(np.stack([first, last], 1))
            l1 = np.linalg.norm(x[:, 0], axis=1)
            l2 = np.linalg.norm(x[:, 1] - self.D[:, None] * self.u, axis=1)
            d1, d2 = h[:, 0] / np.maximum(l1, 1e-6), -(h[:, 1] + self.D * np.sin(last)) / np.maximum(l2, 1e-6)
            first, last = first + np.clip(d1, -0.25, 0.25), last + np.clip(d2, -0.25, 0.25)
            if max(np.abs(d1).max(), np.abs(d2).max()) < 1e-7:
                break
        return first, last

    def length(self, first, last, nodes: int = 14):
        t, w = np.polynomial.legendre.leggauss(nodes)
        half = 0.5 * (first - last)[:, None]
        h = self.support(0.5 * (first + last)[:, None] + half * t)[0]
        return np.sum(h * half * w, 1) + self.D * np.cos(last)


@dataclass
class Ways:
    """Tight bands from ``S`` around a body to points ``P (M, 3)``, one row per way: ``observer``; ``length``; directions ``out`` and ``into`` at the
    ends, the normals ``n1, n2`` and the direction ``b`` across the band; lengths ``l1, l2`` of the straight ends and curvature radii
    ``r1, r2`` there; ``spread``: how far neighbouring rays have come apart per angle, negative behind a focus; ``turn (R, Q)``, ``rho`` and
    ``part``: the pieces of the arc; ``ring``: number of ways in all directions; ``point`` in the middle of the arc."""

    observer: np.ndarray
    length: np.ndarray
    out: np.ndarray
    into: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    b: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    r1: np.ndarray
    r2: np.ndarray
    spread: np.ndarray
    turn: np.ndarray
    rho: np.ndarray
    part: np.ndarray
    ring: np.ndarray
    point: np.ndarray


def _height(shape, R, c, p):
    """Distance of the point ``p`` from the surface of a part."""
    y = (p - c) @ R
    n = y / np.linalg.norm(y)
    for _ in range(12):                                                      # the normal of the nearest point: x + h n = y
        x = shape.support(n[None])[0]
        new = y - x
        new = new / max(np.linalg.norm(new), 1e-12)
        if np.linalg.norm(new - n) < 1e-6:
            break
        n = n + 0.5 * (new - n)
        n = n / np.linalg.norm(n)
    return max(float(n @ (y - x)), 0.0)


def find_ways(parts, S, P, k: float, most: int = 6) -> Ways | None:
    """The ways around a body, ``parts = [(shape, R (3, 3), centre (3,)), ...]``, from ``S`` to the points ``P (M, 3)`` that it hides."""
    S, P = np.asarray(S, float), np.atleast_2d(np.asarray(P, float))
    D = np.linalg.norm(P - S, axis=1)
    u = (P - S) / D[:, None]
    e1 = np.cross(u, np.where(np.abs(u[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(u, e1)
    psi = 2 * np.pi * np.arange(PLANES) / PLANES
    e = np.cos(psi)[:, None] * e1[:, None] + np.sin(psi)[:, None] * e2[:, None]
    om = np.linspace(np.pi, -np.pi, TURNS)
    nu = np.stack([-np.sin(om), np.cos(om)], 1)
    sections = _Sections(parts, S, u, e)
    h = sections.support(nu)                                                 # (M, J, P, K)
    M, J, n, K = h.shape
    # parts in the straight way, then those that the band runs into
    a, d = np.einsum("pij,pi->pj", np.array([R for _, R, _ in parts]), S - np.array([c for *_, c in parts])), None
    semi = np.array([s.semi * _roundness(s.power) for s, _, _ in parts])
    d = np.einsum("pij,mi->mpj", np.array([R for _, R, _ in parts]), P - S) / semi
    a = a / semi
    t = np.clip(-np.sum(a * d, -1) / np.maximum(np.sum(d * d, -1), 1e-30), 0, 1)
    use = np.repeat((np.linalg.norm(a + t[..., None] * d, axis=-1) < 1)[:, None], J, 1) & sections.hit
    DD, ends = np.repeat(D[:, None], J, 1), np.maximum(0, -D[:, None, None] * np.sin(om))
    best = None
    for _ in range(4):
        H = np.where(use[..., None], h, -np.inf).max(2)
        now = _band(H, DD, om)
        if best is None:
            best, used = now, use.copy()
        else:                                                                # a part that swallows an end does not count
            best = tuple(np.where(now[0].reshape(M, J, *[1] * (np.ndim(q) - 2)), p, q) for p, q in zip(now, best))
            used = np.where(now[0][..., None], use, used)
        hull = np.where(now[4], H, ends)
        out = np.any(h > hull[:, :, None] + 1e-3, -1)                         # sticks out of the band
        apart = np.min(np.where(np.isfinite(h), h, 0) + np.roll(np.r_["-1", hull[..., :-1]], (K - 1) // 2, -1)[:, :, None][..., np.r_[0:K - 1, 0]], -1) < 0
        more = out & ~apart & sections.hit & ~use & now[0][..., None]
        if not more.any():
            break
        use = use | more
    ok, first, last, L, _ = best
    L = np.where(ok, L, np.inf)
    before, after = np.roll(L, 1, 1), np.roll(L, -1, 1)
    with np.errstate(invalid="ignore"):
        low, high = ok & (L < before) & (L <= after), ok & (L >= before) & (L > after) & np.isfinite(before) & np.isfinite(after)
    flat = ok.any(1) & ~low.any(1)
    low[flat, np.argmin(L[flat], 1)] = True
    ring = (low | high).sum(1)
    rank = np.where(low | high, L, np.inf)
    keep = (low | high) & (np.argsort(np.argsort(rank, 1), 1) < most)
    i, j = np.nonzero(keep)
    if not len(i):
        return None
    # the true shapes, and the plane where the length does not change
    at, du, use = psi[j], psi[1], used[i, j]
    ei = lambda q: np.cos(q)[:, None] * e1[i] + np.sin(q)[:, None] * e2[i]   # noqa: E731
    first, last = first[i, j], last[i, j]
    ways = []
    for q in (at - 0.5 * du, at, at + 0.5 * du):
        B = _Bands(parts, S, u[i], ei(q), D[i], use)
        f, s = B.pull(first, last, 3)
        ways.append(B.length(f, s))
    bend, slope = ways[0] + ways[2] - 2 * ways[1], 0.5 * (ways[2] - ways[0])
    good = np.where(low[i, j], bend > 1e-9, bend < -1e-9)
    at = at + 0.5 * du * np.clip(np.where(good, -slope / np.where(good, bend, 1), 0), -1, 1)
    B = _Bands(parts, S, u[i], ei(at), D[i], use)
    first, last = B.pull(first, last)
    t, w = np.polynomial.legendre.leggauss(20)
    half = 0.5 * (first - last)[:, None]
    om = np.c_[first, 0.5 * (first + last)[:, None] - half * t, last]         # falling: along the way
    H, x, part = B.support(om)
    tangent, normal = B.along(om)
    R, Q = om.shape
    stack = _Stack(B.shapes, part.ravel())
    turnback = B.R[part].reshape(-1, 3, 3)
    loc = lambda v: np.einsum("nji,nj->ni", turnback, v.reshape(-1, 3))      # noqa: E731
    y, tt, bb = loc(x - B.c[part]), loc(tangent), loc(np.repeat(B.N[:, None], Q, 1))
    _, dg, Hg = stack.gauge(y, True)
    size = np.linalg.norm(dg, axis=1)
    k1, k2, k12 = (np.einsum("ni,nij,nj->n", p, Hg, q).reshape(R, Q) / size.reshape(R, Q) for p, q in ((tt, tt), (bb, bb), (tt, bb)))
    rho = felt_radius(stack, y, tt, k).reshape(R, Q)
    l1, l2 = np.linalg.norm(x[:, 0], axis=1), np.linalg.norm(x[:, -1] - D[i][:, None] * u[i], axis=1)
    # neighbouring rays: straight at both ends, geodesics on the surface
    gauss, wide, open_ = k1 * k2 - k12 ** 2, l1.copy(), np.ones(R)
    for q in range(Q - 1):
        s = np.linalg.norm(x[:, q + 1] - x[:, q], axis=1)
        G = np.where(part[:, q] == part[:, q + 1], 0.5 * (gauss[:, q] + gauss[:, q + 1]), 0)
        r = np.sqrt(np.maximum(G, 1e-9))
        wide, open_ = wide * np.cos(r * s) + open_ * np.sin(r * s) / r, open_ * np.cos(r * s) - wide * r * np.sin(r * s)
    wide = wide + open_ * l2
    r1, r2 = rho[:, 0].copy(), rho[:, -1].copy()
    for r, l_, end, p in ((r1, l1, 0, np.repeat(S[None], R, 0)), (r2, l2, -1, P[i])):
        for z in range(R):                                                   # flat ground below an antenna: the circle through it and the tangent point
            g = min(_height(*parts[v], p[z]) for v in np.nonzero(use[z])[0])
            r[z] = np.clip((l_[z] ** 2 - g * g) / (2 * max(g, 1e-4)), r[z], 1e2)
    m = Q // 2
    return Ways(i, np.sum(H[:, 1:-1] * half * w, 1) + D[i] * np.cos(last), tangent[:, 0], tangent[:, -1], normal[:, 0], normal[:, -1], B.N,
                l1, l2, r1, r2, wide, half * w, rho[:, 1:-1], part[:, 1:-1], ring[i], x[:, m] + S)


def ways_around(ways: Ways | None, S, P, k: float, eps, weak: float = 1e-3):
    """The waves over the ways as :class:`~propagon.bodies.Rays`, and for every observer how far the method applies: ``(M,)``, 1 in the shadow
    of an antenna close to the surface, 0 for antennas that are both distant, and in view."""
    P = np.atleast_2d(np.asarray(P, float))
    M = len(P)
    if ways is None:
        return _no_rays(np.zeros(M)), np.zeros(M)
    w, i = ways, ways.observer
    c = np.cbrt(k / 2)
    piece = c * np.cbrt(w.rho) * w.turn                                      # Fock parameter of every piece
    xi = piece.sum(1)
    a, b = c * w.r1 ** (-2 / 3) * w.l1, c * w.r2 ** (-2 / 3) * w.l2
    m = c * np.cbrt(w.rho)
    mean = np.sum(m * piece, 1) / np.maximum(xi, 1e-12)
    # the material with the largest share of the way
    kinds = sorted(set(eps), key=str)
    kind = np.array([kinds.index(q) for q in eps])[w.part]
    share = np.array([np.sum(piece * (kind == q), 1) for q in range(len(kinds))])
    kind = np.argmax(share, 0)
    D = np.linalg.norm(P[i] - S, axis=1)
    near = 1 / (1 + a ** 4 / 4), 1 / (1 + b ** 4 / 4)
    V = np.zeros((2, len(i)), complex)
    for q, e in enumerate(kinds):
        on = kind == q
        if on.any():
            root = np.inf if e is None else np.sqrt(e - 1 + 0j)
            skin = [np.full(on.sum(), np.inf + 0j), np.zeros(on.sum(), complex)] if e is None else [-1j * mean[on] * root, -1j * mean[on] * root / e]
            for v, q_, order in ((0, skin[0], 0.5), (1, skin[1], 0.5 + near[0][on] + near[1][on])):
                V[v, on] = fock_field(xi[on], np.where(a > 40, np.inf, a)[on], np.where(b > 40, np.inf, b)[on], q_, order, mean[on])
    high = np.maximum(a, b)
    V = V * np.where(high > 40, np.sqrt((xi + a + b) / high), 1)
    x = 4 / w.ring ** 2 * k * np.abs(w.spread)
    s = 1 - np.exp(-2 * x)
    V = V * D * np.sqrt(c / np.cbrt(w.r1 * w.r2) / (xi + a + b)) * (w.spread ** 2 + (w.ring ** 2 / (2 * np.pi * k)) ** 2) ** -0.25
    V = V * np.exp(0.25j * np.pi * np.where(w.spread >= 0, 1 - s, 1 + s))
    u = (P[i] - S) / D[:, None]
    A = (V[0][:, None, None] * w.b[:, :, None] * turned(w.out, u, w.b)[:, None]
         + V[1][:, None, None] * w.n2[:, :, None] * turned(w.out, u, w.n1)[:, None])
    level = np.abs(V).max(0)
    top = np.zeros(M)
    np.maximum.at(top, i, level)
    lead = np.zeros(M, int)
    order = np.argsort(level)
    lead[i[order]] = order
    t = np.clip((REACH[1] - np.minimum(a, b)[lead]) / (REACH[1] - REACH[0]), 0, 1) * np.clip(xi[lead] / 0.4, 0, 1)
    keep = level > weak * top[i]
    return Rays(np.zeros(M), i[keep], A[keep], w.length[keep], w.out[keep], w.into[keep], w.point[keep]), np.where(top > 0, t * t * (3 - 2 * t), 0)
