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
* **Strength.** Fock's field for the heights of both ends (:func:`~propagon.fullwave.creeping.fock_field`), with the curvature ``kappa``
  along the way: ``xi = int (k / 2)^(1/3) kappa^(2/3) ds``. A wave does not notice how fast the curvature changes within
  ``(2 / (k kappa^2))^(1/3)``, 10 cm on a chest at 2.45 GHz, thus it is averaged over that length. Rays spread
  sideways like geodesics, with the Gaussian curvature ``K`` of the surface: ``J'' = -K J``. Where many ways meet, as behind a
  sphere, the infinite value of a single ray gives way to its share of the whole ring of rays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodies import Rays, _in_front, _no_rays, _Stack, turned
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
    """The sections of all parts with planes through ``S`` that contain the directions ``u (M, 3)`` and ``e (M, J, 3)``."""

    def __init__(self, parts, S, u, e):
        self.box = np.array([np.any(np.abs(np.array(s.power) - 2) > 1e-9) for s, _, _ in parts])
        p, q = np.array([s.power for s, _, _ in parts], float)[self.box].T
        self.dual = (p / (p - 1))[:, None], (q / (q - 1))[:, None]
        B = np.array([R * s.semi for s, R, _ in parts])
        c = np.array([c for *_, c in parts]) - S
        uu = np.broadcast_to(u[:, None], e.shape)
        N = np.cross(uu, e)
        self.u, self.e, self.N = (np.einsum("pki,mjk->mjpi", B, v) for v in (uu, e, N))
        self.c = np.stack([np.einsum("pk,mjk->mjp", c, v) for v in (uu, e)], -1)
        self.off = np.einsum("pk,mjk->mjp", c, N)
        self.nn = np.sum(self.N ** 2, -1)
        reach = np.sqrt(self.nn)
        if self.box.any():
            reach[..., self.box] = self._reach(self.N[:, :, self.box][..., None, :])[..., 0]
        self.hit = np.abs(self.off) < 0.995 * reach

    def _reach(self, m):
        """How far the boxes with round sides reach along ``m (..., P, K, 3)``, given in units of their half axes."""
        (p, q), m = self.dual, np.abs(m) + 1e-30
        return ((m[..., 0] ** p + m[..., 1] ** p) ** (q / p) + m[..., 2] ** q) ** (1 / q)

    def support(self, nu):
        """How far every section ``(M, J, P)`` reaches along the directions ``nu (K, 2)`` in the plane."""
        def ellipses(u, e, N, nn, off):
            un, en = np.sum(u * N, -1), np.sum(e * N, -1)
            f = np.maximum(1 - off * off / nn, 0)[..., None]
            G = np.stack([np.sum(u * u, -1) - un * un / nn, np.sum(u * e, -1) - un * en / nn, np.sum(e * e, -1) - en * en / nn], -1)
            wide = np.sqrt(np.maximum(G @ np.stack([nu[:, 0] ** 2, 2 * nu[:, 0] * nu[:, 1], nu[:, 1] ** 2]), 1e-18))
            along = np.stack([un, en], -1) @ nu.T
            return wide, along, f
        wide, along, f = ellipses(self.u, self.e, self.N, self.nn, self.off)
        h = self.c @ nu.T - (self.off / self.nn)[..., None] * along + np.sqrt(f) * wide
        b = self.box
        if b.any():
            # the lowest value of h(nu + mu N) + mu off over mu, from that of the ellipsoid
            nn, off = self.nn[..., b, None], self.off[..., b, None]
            mu = (-off * wide[..., b, :] / np.sqrt(np.maximum(f[..., b, :], 1e-2)) - along[..., b, :]) / nn
            m = nu[:, 0, None] * self.u[:, :, b][..., None, :] + nu[:, 1, None] * self.e[:, :, b][..., None, :]
            value = lambda z: self._reach(m + z[..., None] * self.N[:, :, b][..., None, :]) + z * off      # noqa: E731
            d = 0.2 * wide[..., b, :] / np.sqrt(nn)
            y0, y1, y2 = value(mu - d), value(mu), value(mu + d)
            bend = y0 + y2 - 2 * y1
            v = value(mu + 0.5 * d * np.clip(np.where(bend > 1e-15, (y0 - y2) / np.where(bend > 1e-15, bend, 1), 0), -4, 4))
            h[..., b, :] = self.c[..., b, :] @ nu.T + np.minimum(np.minimum(y0, y1), np.minimum(y2, v))
        return np.where(self.hit[..., None], h, -np.inf)


def _band(h, D, om):
    """The tight band around a body with the support function ``h (..., K)`` over the directions ``om`` of the band (falling, evenly spaced), from
    the origin to the point at the distance ``D`` along the first axis: ``(ok, direction where it meets the body, direction
    where it leaves it, length, which directions touch the body, directions of the surface below both ends)``."""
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
    return ok, first, last, length, on, om[ks], om[kp]


class _Bands:
    """Tight bands around the true shapes: one row per plane, with the parts ``use (R, P)`` that they touch.

    Every section is a closed line of ``points`` with the direction of its tangent; between them it is an arc."""

    def __init__(self, parts, S, u, e, D, use, points: int = 96):
        self.S, self.u, self.e, self.D, self.N = S, u, e, D, np.cross(u, e)
        self.shapes = [s for s, _, _ in parts]
        self.R, self.c = np.array([R for _, R, _ in parts]), np.array([c for *_, c in parts]) - S
        self.row, self.part = np.nonzero(use)
        self.slot = np.concatenate([np.arange(n) for n in np.bincount(self.row, minlength=len(u))]).astype(int)
        T, A = len(self.row), points
        # in units of the half axes, around the middle of the section of the ellipsoid
        semi = np.array([s.semi for s in self.shapes])[self.part]
        N, c = self.N[self.row], self.c[self.part]
        turn = self.R[self.part]
        n = np.einsum("tji,tj->ti", turn, N) * semi
        size = np.linalg.norm(n, axis=1)[:, None]
        n = n / size
        mid = -_dot(N, c)[:, None] / size * n
        e1 = np.cross(n, np.where(np.abs(n[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        a = 2 * np.pi * np.arange(A) / A
        d = np.cos(a)[:, None] * e1[:, None] + np.sin(a)[:, None] * np.cross(n, e1)[:, None]
        r = np.sqrt(np.maximum(1 - np.sum(mid ** 2, 1), 1e-6))[:, None] * np.ones(A)
        power = np.array([s.power for s in self.shapes], float)[self.part]
        unit = _Stack(self.shapes, np.repeat(self.part, A))
        unit.semi = np.ones((T * A, 3))
        box = np.any(np.abs(power - 2) > 1e-9, 1)
        for _ in range(12 if box.any() else 1):
            y = mid[:, None] + r[..., None] * d
            g, dg, _ = unit.gauge(y.reshape(-1, 3), True)
            g, dg = g.reshape(T, A), dg.reshape(T, A, 3)
            step = np.where(box[:, None], (g - 1) / np.maximum(np.sum(dg * d, -1), 1e-9), 0)
            if np.abs(step).max() < 1e-11:
                break
            r = r - step
        x = np.einsum("tij,taj->tai", turn, y * semi[:, None]) + c[:, None]
        g = np.einsum("tij,taj->tai", turn, dg / semi[:, None])
        uu, ee = u[self.row][:, None], e[self.row][:, None]
        gu, ge = np.sum(g * uu, -1), np.sum(g * ee, -1)
        self.x = np.stack([np.sum(x * uu, -1), np.sum(x * ee, -1)], -1)       # in the plane
        w = np.unwrap(np.arctan2(-gu, ge), axis=1)                            # direction of the band that touches there, growing
        down = w[:, -1] < w[:, 0]
        self.x[down], w[down] = self.x[down, ::-1], w[down, ::-1]
        w = np.maximum.accumulate(w, 1) + 1e-12 * np.arange(A)
        lift = 2 * np.pi * np.floor((w[:, :1] + np.pi) / (2 * np.pi))
        w = w - lift                                                         # the first one between -pi and pi
        self.w = np.concatenate([w, w[:, :1] + 2 * np.pi], 1)
        self.x = np.concatenate([self.x, self.x[:, :1]], 1)
        self.rows = np.arange(T)[:, None] * 100.0
        self.flat = (self.w + self.rows).ravel()

    def along(self, om):
        """Direction of the band and its outward normal for the angles ``om (R, Q)``."""
        c, s = np.cos(om)[..., None], np.sin(om)[..., None]
        return c * self.u[:, None] + s * self.e[:, None], c * self.e[:, None] - s * self.u[:, None]

    def support(self, om):
        """``(h (R, Q), points (R, Q, 3) relative to S, part (R, Q))`` for the angles ``om (R, Q)`` of the band."""
        T, A, Q = len(self.row), self.w.shape[1], om.shape[1]
        q = om[self.row]
        q = self.w[:, :1] + np.mod(q - self.w[:, :1], 2 * np.pi)
        i = np.clip(np.searchsorted(self.flat, (q + self.rows).ravel(), side="right").reshape(T, Q) - np.arange(T)[:, None] * A - 1, 0, A - 2)
        t = np.arange(T)[:, None]
        w0, w1, x0, x1 = self.w[t, i], self.w[t, i + 1], self.x[t, i], self.x[t, i + 1]
        # an arc from x0 to x1 whose tangent turns from w0 to w1; the way along the growing angle runs against the band
        f = lambda b: np.stack([np.sin(b) - np.sin(w0), np.cos(w0) - np.cos(b)], -1)      # noqa: E731
        whole = f(w1)
        rho = np.sum((x1 - x0) * whole, -1) / np.maximum(np.sum(whole * whole, -1), 1e-30)
        share = (q - w0) / np.maximum(w1 - w0, 1e-15)
        p = x0 + rho[..., None] * f(q) + share[..., None] * (x1 - x0 - rho[..., None] * whole)
        h = -np.sin(q) * p[..., 0] + np.cos(q) * p[..., 1]
        n = self.slot.max() + 1
        H, X, who = np.full((len(om), n, Q), -np.inf), np.zeros((len(om), n, Q, 2)), np.zeros((len(om), n), int)
        H[self.row, self.slot], X[self.row, self.slot], who[self.row, self.slot] = h, p, self.part
        top = np.argmax(H, 1)                                                # (R, Q)
        r, z = np.arange(len(om))[:, None], np.arange(Q)
        X = X[r, top, z]
        return H[r, top, z], X[..., :1] * self.u[:, None] + X[..., 1:] * self.e[:, None], who[r, top]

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

    def feet(self, up, down, step, rounds: int = 9):
        """Directions of the surface right below ``S`` and right below the other end, near the guesses ``up`` and ``down``, and the heights over it."""
        def way(om):                                                         # how far the point of the surface lies ahead of the end
            h, x, _ = self.support(om)
            x = x - np.stack([0 * self.u, self.D[:, None] * self.u], 1)
            return np.sum(x * self.along(om)[0], -1), np.stack([-h[:, 0], -h[:, 1] - self.D * np.sin(om[:, 1])], 1)
        mid = np.stack([up, down], 1)
        lo, hi = mid - step, mid + step                                      # the point moves ahead as the direction turns, from hi to lo
        f, g = way(lo)[0], way(hi)[0]
        for _ in range(rounds):
            t = np.where(f * g < 0, f / np.where(f != g, f - g, 1), np.where(np.abs(f) < np.abs(g), 0.0, 1.0))
            new = lo + t * (hi - lo)
            q, height = way(new)
            left = q * f > 0
            g = np.where(left, 0.5 * g, q)
            f = np.where(left, q, 0.5 * f)
            lo, hi = np.where(left, new, lo), np.where(left, hi, new)
            if np.abs(q).max() < 1e-4:
                break
        return new[:, 0], new[:, 1], np.maximum(height, 1e-5)

    def length(self, first, last, nodes: int = 14):
        t, w = np.polynomial.legendre.leggauss(nodes)
        half = 0.5 * (first - last)[:, None]
        h = self.support(0.5 * (first + last)[:, None] + half * t)[0]
        return np.sum(h * half * w, 1) + self.D * np.cos(last)


@dataclass
class Ways:
    """Tight bands from ``S`` around a body to points ``P (M, 3)``, one row per way: ``observer``; ``length``; directions ``out`` and ``into`` at the
    ends, the normals ``n1, n2`` there and the direction ``b`` across the band; ``free (R, 2)``: lengths of its straight ends, ``height (R, 2)`` of
    the ends over the surface; ``spread``: how far neighbouring rays have come apart per angle, negative behind a focus; the
    surface below the band from one foot to the other in pieces: ``step (R, Q)`` long, turning by ``turn``, on the
    ``part``, ``where``: 0 before the band touches, 1 below it, 2 after it has left; ``ring``: number of ways in all directions;
    ``point`` in the middle."""

    observer: np.ndarray
    length: np.ndarray
    out: np.ndarray
    into: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    b: np.ndarray
    free: np.ndarray
    height: np.ndarray
    spread: np.ndarray
    step: np.ndarray
    turn: np.ndarray
    part: np.ndarray
    where: np.ndarray
    ring: np.ndarray
    point: np.ndarray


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
    use = np.repeat(np.stack([~_in_front([p], S, P) for p in parts], 1)[:, None], J, 1) & sections.hit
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
    ok, first, last, L, _, up, down = best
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
    up, down, height = B.feet(up[i, j], down[i, j], om[0] - om[1])
    up, down = np.clip(up, first + 1e-4, first + 1.4), np.clip(down, last - 1.4, last - 1e-4)
    t, w = np.polynomial.legendre.leggauss(20)
    half, ramp = 0.5 * (first - last)[:, None], np.arange(8) / 8
    om = np.concatenate([up[:, None] + (first - up)[:, None] * ramp, first[:, None], 0.5 * (first + last)[:, None] - half * t, last[:, None],
                         last[:, None] + (down - last)[:, None] * (ramp + 1 / 8)], 1)                    # falling: along the way
    H, x, part = B.support(om)
    tangent, normal = B.along(om)
    R, Q, f, l_ = *om.shape, len(ramp), len(ramp) + len(t) + 1
    frame = B.R[part].reshape(-1, 3, 3)
    local = lambda v: np.einsum("nji,nj->ni", frame, v.reshape(-1, 3))       # noqa: E731
    _, dg, Hg = _Stack(B.shapes, part.ravel()).gauge(local(x - B.c[part]), True)
    bb = local(np.repeat(B.N[:, None], Q, 1))
    across = (np.einsum("ni,nij,nj->n", bb, Hg, bb) / np.linalg.norm(dg, axis=1)).reshape(R, Q)
    step, turn = np.linalg.norm(np.diff(x, axis=1), axis=2), -np.diff(om, axis=1)
    free = np.stack([np.linalg.norm(x[:, f], axis=1), np.linalg.norm(x[:, l_] - D[i][:, None] * u[i], axis=1)], 1)
    # neighbouring rays: straight at both ends, geodesics on the surface
    wide, open_ = free[:, 0].copy(), np.ones(R)
    for q in range(f, l_):
        s = np.maximum(step[:, q], 1e-9)
        G = np.where(part[:, q] == part[:, q + 1], 0.5 * (across[:, q] + across[:, q + 1]) * turn[:, q] / s, 0)
        r = np.sqrt(np.maximum(G, 1e-9))
        wide, open_ = wide * np.cos(r * s) + open_ * np.sin(r * s) / r, open_ * np.cos(r * s) - wide * r * np.sin(r * s)
    where = np.repeat([0, 1, 2], [f, l_ - f, Q - 1 - l_])
    return Ways(i, np.sum(H[:, f + 1:l_] * half * w, 1) + D[i] * np.cos(last), tangent[:, f], tangent[:, l_], normal[:, f], normal[:, l_], B.N,
                free, height, wide + open_ * free[:, 1], step, turn, part[:, :-1], np.repeat(where[None], R, 0), ring[i], x[:, (f + l_) // 2] + S)


def _felt(d, t, k, width: float = 0.9):
    """The curvature that a wave feels along pieces of the lengths ``d (R, Q)`` which turn by ``t``: averaged over the length in which waves
    adapt to a round surface."""
    s = np.cumsum(d, 1) - d / 2
    kappa = np.repeat((t.sum(1) / d.sum(1))[:, None], d.shape[1], 1)
    for _ in range(4):
        far = width * np.cbrt(2 / (k * np.maximum(kappa, 1e-3) ** 2))
        K = np.exp(-0.5 * ((s[:, :, None] - s[:, None]) / far[:, :, None]) ** 2)
        kappa = np.einsum("rij,rj->ri", K, t) / np.einsum("rij,rj->ri", K, d)
    return np.maximum(kappa, 1e-3)


def ways_around(ways: Ways | None, S, P, k: float, eps, weak: float = 1e-3):
    """The waves over the ways as :class:`~propagon.bodies.Rays`, and for every observer how far the method applies: ``(M,)``, 1 in the shadow
    of an antenna close to the surface, 0 for antennas that are both distant, and in view."""
    P = np.atleast_2d(np.asarray(P, float))
    M = len(P)
    if ways is None:
        return _no_rays(np.zeros(M)), np.zeros(M)
    w, i = ways, ways.observer
    c, rows = np.cbrt(k / 2), np.arange(len(ways.observer))
    kappa = _felt(np.maximum(w.step, 1e-9), w.turn, k)
    piece = c * kappa ** (2 / 3) * w.step                                    # Fock parameter of every piece
    xi, ends, bends = np.sum(piece * (w.where == 1), 1), [], []
    for z, foot, tip in ((0, 0, np.argmax(w.where[0] == 1)), (1, -1, len(w.where[0]) - 1 - np.argmax(w.where[0][::-1] == 1))):
        # close to the surface the height counts, far away the length of the straight end
        q, h = kappa[:, foot], w.height[:, z]
        l_ = np.sqrt(2 * h / q + h * h)
        low = 1 / (1 + (4 * h * q) ** 4)
        ends.append(low * c * q ** (2 / 3) * l_ + (1 - low) * c * kappa[rows, tip] ** (2 / 3) * w.free[:, z])
        xi = xi + low * (np.sum(piece * (w.where == 2 * z), 1) - c * q ** (-1 / 3) * np.arctan(l_ * q))
        bends.append(q ** low * kappa[rows, tip] ** (1 - low))
    (a, b), kk = ends, bends[0] * bends[1]
    xi = np.maximum(xi, 0.05 - a - b)
    m = c * kappa ** (-1 / 3)
    mean = np.sum(m * piece, 1) / piece.sum(1)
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
    V = V * D * np.sqrt(c * np.cbrt(kk) / (xi + a + b)) * (w.spread ** 2 + (w.ring ** 2 / (2 * np.pi * k)) ** 2) ** -0.25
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
