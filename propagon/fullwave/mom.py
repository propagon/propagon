"""Method of moments with triangles (RWG functions).

The unknowns are the electric current ``J`` on every surface and, on
dielectric bodies, the magnetic current ``M``. Each interior edge of the mesh
carries one Rao-Wilton-Glisson function (Rao, Wilton and Glisson,
"Electromagnetic scattering by surfaces of arbitrary shape", IEEE Trans.
Antennas Propag. 30(3), 1982), tested with the same functions (Galerkin):

* perfect conductors, open or closed, wires as narrow strips and junctions of
  several sheets: electric-field integral equation (EFIE);
* closed perfect conductors without ports: combined-field equation (CFIE),
  free of interior resonances;
* closed homogeneous dielectric bodies with loss, next to conductors: the
  PMCHWT equations (Poggio-Miller-Chang-Harrington-Wu-Tsai);
* an infinite conducting ground plane ``z = 0`` by image theory.

Ports are delta gaps: a voltage across one or more edges.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import SPEED_OF_LIGHT, phi_hat, theta_hat, unit_vector
from .integrals import inner_far, inner_near, triangle_points

__all__ = ["Body", "Port", "Model", "Solution", "ETA0"]

ETA0 = 4e-7 * np.pi * SPEED_OF_LIGHT
_MIRROR = np.array([1.0, 1.0, -1.0])


@dataclass
class Body:
    """A surface mesh: ``vertices (V, 3)`` in metres and ``faces (F, 3)``.

    ``material=None`` is a perfect conductor (open or closed). Otherwise the
    body is a closed, homogeneous dielectric: a complex relative permittivity
    (``eps' - j eps''``), a :class:`~propagon.materials.Material` or the name
    of one."""

    vertices: np.ndarray
    faces: np.ndarray
    material: object = None
    name: str = ""

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, int).reshape(-1, 3)

    def permittivity(self, fc: float) -> complex:
        if self.material is None:
            raise ValueError("a perfect conductor has no permittivity")
        if isinstance(self.material, (int, float, complex, np.number)):
            e = complex(self.material)
        else:
            from ..materials import get_material
            m = get_material(self.material) if isinstance(self.material, str) else self.material
            e = complex(m.permittivity(fc, warn=False))
        if e.imag > 0:
            raise ValueError("lossy permittivity is eps' - j eps'' (negative imaginary part)")
        return e

    def moved(self, offset=(0.0, 0.0, 0.0), rotation=None) -> "Body":
        """Copy turned by the matrix ``rotation (3, 3)`` and then shifted."""
        v = self.vertices if rotation is None else self.vertices @ np.asarray(rotation, float).T
        return Body(v + np.asarray(offset, float), self.faces.copy(), self.material, self.name)

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]


@dataclass
class Port:
    """A delta-gap feed across mesh edges.

    ``edges``: list of point pairs ``(a, b)`` in metres, each an edge of the
    mesh (or, with a ground plane, an edge that stands on it).
    ``direction``: the direction of positive current through the gap."""

    edges: list
    direction: tuple
    name: str = ""

    def moved(self, offset=(0.0, 0.0, 0.0), rotation=None) -> "Port":
        R = np.eye(3) if rotation is None else np.asarray(rotation, float)
        o = np.asarray(offset, float)
        return Port([(R @ np.asarray(a, float) + o, R @ np.asarray(b, float) + o) for a, b in self.edges],
                    tuple(R @ np.asarray(self.direction, float)), self.name)


def _weld(v, f, tol):
    key = np.round(v / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.reshape(-1)[f]


def _edges(f):
    """Unique edges ``(E, 2)`` and, per edge, the list of (triangle, local edge)."""
    e = np.concatenate([f[:, [1, 2]], f[:, [2, 0]], f[:, [0, 1]]])       # local edge i is opposite vertex i
    tri = np.tile(np.arange(len(f)), 3)
    loc = np.repeat(np.arange(3), len(f))
    s = np.sort(e, 1)
    uni, inv = np.unique(s, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    o = np.argsort(inv, kind="stable")
    cuts = np.cumsum(np.bincount(inv, minlength=len(uni)))[:-1]
    return uni, np.split(tri[o], cuts), np.split(loc[o], cuts)


def orient(v, f):
    """Faces of a closed mesh turned so that all normals point outwards, or
    ``None`` when the mesh is not closed."""
    f = f.copy()
    uni, tris, locs = _edges(f)
    if any(len(t) != 2 for t in tris):
        return None
    nb = [[] for _ in f]
    for (a, b), t in zip(uni, tris):
        nb[t[0]].append((t[1], a, b))
        nb[t[1]].append((t[0], a, b))

    def has(t, a, b):
        p = f[t]
        return any(p[i] == a and p[(i + 1) % 3] == b for i in range(3))
    seen = np.zeros(len(f), bool)
    for s in range(len(f)):
        if seen[s]:
            continue
        seen[s] = True
        part, stack = [s], [s]
        while stack:
            t = stack.pop()
            for q, a, b in nb[t]:
                if not seen[q]:
                    if has(t, a, b) == has(q, a, b):
                        f[q] = f[q][::-1]
                    seen[q] = True
                    part.append(q)
                    stack.append(q)
        p = v[f[part]]
        if np.einsum("ti,ti->", p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0:
            f[part] = f[part][:, ::-1]
    return f


class _Surface:
    """RWG functions on one mesh: ``tp``/``tm`` triangles and ``lp``/``lm`` local edges."""

    def __init__(self, v, f, ground, closed_required=False):
        self.closed = False
        g = orient(v, f)
        if g is not None:
            f, self.closed = g, True
        elif closed_required:
            raise ValueError("a dielectric body needs a closed mesh")
        self.v, self.f = v, f
        self.T = v[f]
        c = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        a2 = np.linalg.norm(c, axis=1)
        if np.any(a2 <= 0):
            raise ValueError("the mesh has a triangle without area")
        self.area, self.n = a2 / 2, c / a2[:, None]
        self.len = np.linalg.norm(self.T[:, [2, 0, 1]] - self.T[:, [1, 2, 0]], axis=2)       # (F, 3)
        size = float(np.ptp(v, axis=0).max())
        uni, tris, locs = _edges(f)
        rows = []
        for e, t, lo in zip(uni, tris, locs):
            for q in range(1, len(t)):                   # a junction of n sheets has n - 1 functions
                rows.append((t[0], lo[0], t[q], lo[q], e[0], e[1]))
            if len(t) == 1 and ground and np.all(np.abs(v[e, 2]) < 1e-9 * size):
                rows.append((t[0], lo[0], -1, 0, e[0], e[1]))         # current that flows into the ground plane
        if not rows:
            raise ValueError("the mesh has no interior edge to carry a current")
        r = np.array(rows, int)
        self.tp, self.lp, self.tm, self.lm = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
        self.edge = r[:, 4:]
        self.elen = np.linalg.norm(v[self.edge[:, 0]] - v[self.edge[:, 1]], axis=1)
        self.N = len(r)

    def gather(self, L):
        """Local matrix ``(..., 3F)`` of triangle functions -> RWG columns ``(..., N)``."""
        out = L[..., 3 * self.tp + self.lp].copy()
        ok = self.tm >= 0
        out[..., ok] -= L[..., 3 * self.tm[ok] + self.lm[ok]]
        return out

    def local(self, x):
        """RWG coefficients ``(N, K)`` -> triangle functions ``(F, 3, K)``."""
        c = np.zeros((len(self.f) * 3, x.shape[1]), complex)
        np.add.at(c, 3 * self.tp + self.lp, x)
        ok = self.tm >= 0
        np.add.at(c, 3 * self.tm[ok] + self.lm[ok], -x[ok])
        return c.reshape(-1, 3, x.shape[1])

    def moments(self, x):
        """Current as ``J(r) = c r - b`` on every triangle: ``c (F, K)``, ``b (F, 3, K)``;
        its divergence is ``2 c``."""
        s = self.local(x) * (self.len / (2 * self.area[:, None]))[..., None]
        return s.sum(1), np.einsum("fik,fic->fck", s, self.T)


def _near_pairs(A: _Surface, TB, factor):
    ca, cb = A.T.mean(1), TB.mean(1)
    ra = np.linalg.norm(A.T - ca[:, None], axis=2).max(1)
    rb = np.linalg.norm(TB - cb[:, None], axis=2).max(1)
    out = []
    for s in range(0, len(ca), 512):
        d = np.linalg.norm(ca[s:s + 512, None] - cb[None], axis=2)
        i, j = np.nonzero(d < factor * (ra[s:s + 512, None] + rb[None]))
        out.append(np.stack([i + s, j]))
    return np.concatenate(out, 1)


def _local_blocks(a, w, TA, nA, lenA, areaA, TB, lenB, areaB, g0, g1, gg, k, kind):
    """Triangle-pair blocks from the inner integrals.

    ``a (P, m, 3)`` test points; inner integrals ``(P, m, Q[, 3])`` (Q = 1 for
    paired near triangles). Returns ``(L, K)``, each ``(P, 3, Q, 3)`` or
    ``None``; ``kind`` holds "L", "K" and/or "nK" (tested with ``f x n``)."""
    pre_a = lenA / 2                                      # l / (2 A) times A of the outer integral
    sb = lenB / (2 * areaB[..., None])
    scale = pre_a[:, :, None, None] * (sb[None, None] if TB.ndim == 3 else sb[:, None])
    L = K = None
    vj = "qjc" if TB.ndim == 3 else "pqjc"
    if "L" in kind:
        s = np.einsum("m,pmq->pq", w, g0)
        X = np.einsum("m,pmqc->pqc", w, g1)
        Y = np.einsum("m,pmc,pmq->pqc", w, a, g0, optimize=True)
        t = np.einsum("m,pmc,pmqc->pq", w, a, g1, optimize=True)
        VX = np.einsum("pic,pqc->piq", TA, X)
        YV = np.einsum(f"pqc,{vj}->pqj", Y, TB)
        VV = np.einsum("pic,qjc->piqj" if TB.ndim == 3 else "pic,pqjc->piqj", TA, TB)
        A = t[:, None, :, None] - VX[..., None] - YV[:, None] + s[:, None, :, None] * VV
        L = scale * (1j * k * A + (4 / (1j * k)) * s[:, None, :, None])
    if "K" in kind or "nK" in kind:
        b = a[:, :, None] - TA[:, None]                   # (P, m, 3, 3)
        if "nK" in kind:
            b = np.cross(b, nA[:, None, None])
        ab = np.cross(a[:, :, None], b)
        s = np.einsum("m,pmic,pmqc->piq", w, ab, gg, optimize=True)
        eps = np.zeros((3, 3, 3))
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
        be = np.einsum("m,pmix,xyz->pmizy", w, b, eps)      # (b x I)_z = b_x I_y eps_xyz
        D = np.einsum("pmizy,pmqy->piqz", be, gg, optimize=True)
        K = scale * (s[..., None] - np.einsum(f"piqc,{vj}->piqj", D, TB))
    return L, K


def _operators(A: _Surface, B: _Surface, k, kind=("L",), mirror=False, near=1.5, block=3_000_000):
    """``L`` and ``K`` between the RWG functions of two surfaces:
    ``L f = j k int G f + (1 / j k) ...`` (so that ``E = -eta L J``) and
    ``K f = int grad G x f`` (principal value)."""
    TB = B.T * _MIRROR if mirror else B.T
    P, Q = len(A.T), len(TB)
    grad = "K" in kind or "nK" in kind
    npairs = _near_pairs(A, TB, near)
    a3, w3 = triangle_points(A.T, 3)
    out = [np.zeros((A.N, B.N), complex) if use else None for use in ("L" in kind, grad)]
    step = max(1, block // (3 * Q * (3 if grad else 1)))
    order = np.argsort(npairs[0], kind="stable")
    npairs = npairs[:, order]
    a7, w7 = triangle_points(A.T, 7)
    for s in range(0, P, step):
        sl = slice(s, min(P, s + step))
        p = sl.stop - s
        g0, g1, gg = inner_far(a3[sl].reshape(-1, 3), TB, B.area, k, 3, grad)
        blocks = list(_local_blocks(a3[sl], w3, A.T[sl], A.n[sl], A.len[sl], A.area[sl], TB, B.len, B.area,
                                    g0.reshape(p, 3, Q), g1.reshape(p, 3, Q, 3),
                                    gg.reshape(p, 3, Q, 3) if grad else None, k, kind))
        i0, i1 = np.searchsorted(npairs[0], [s, sl.stop])
        for c in range(i0, i1, 20000):
            i, j = npairs[:, c:min(c + 20000, i1)]
            h0, h1, hg = inner_near(a7[i], TB[j], B.area[j], k, 7, grad)
            nb = _local_blocks(a7[i], w7, A.T[i], A.n[i], A.len[i], A.area[i], TB[j][:, None], B.len[j][:, None],
                               B.area[j][:, None], h0[:, :, None], h1[:, :, None],
                               hg[:, :, None] if grad else None, k, kind)
            for full, part in zip(blocks, nb):
                if part is not None:
                    full[i - s, :, j] = part[:, :, 0]
        for Z, loc in zip(out, blocks):
            if loc is None:
                continue
            rows = B.gather(loc.reshape(3 * p, 3 * Q))
            m = np.nonzero((A.tp >= s) & (A.tp < sl.stop))[0]
            Z[m] += rows[3 * (A.tp[m] - s) + A.lp[m]]
            m = np.nonzero((A.tm >= s) & (A.tm < sl.stop))[0]
            Z[m] -= rows[3 * (A.tm[m] - s) + A.lm[m]]
    return out


def _gram(A: _Surface):
    """``int f_m . f_n`` on the same surface."""
    a, w = triangle_points(A.T, 3)
    b = (a[:, :, None] - A.T[:, None]) * (A.len / (2 * A.area[:, None]))[:, None, :, None]
    g = np.einsum("m,pmic,pmjc,p->pij", w, b, b, A.area, optimize=True)
    F = len(A.f)
    loc = np.zeros((3 * F, 3 * F))
    i = np.arange(3 * F).reshape(F, 3)
    loc[i[:, :, None], i[:, None, :]] = g
    c = A.gather(loc)
    return A.gather(c.T).T


class Model:
    """Bodies, ports and an optional ground plane, ready to solve.

    ``bodies``: one or more :class:`Body`. All perfect conductors are joined
    into one mesh (vertices closer than ``tol`` metres are merged, so parts
    that share edges are connected); every dielectric body is separate and
    must not touch the others. ``ports``: :class:`Port` list. ``ground=True``
    adds a perfectly conducting plane at ``z = 0``; everything is above it."""

    def __init__(self, bodies, ports=(), ground: bool = False, tol: float | None = None):
        self.bodies = [bodies] if isinstance(bodies, Body) else list(bodies)
        self.ports = [ports] if isinstance(ports, Port) else list(ports)
        self.ground = bool(ground)
        allv = np.concatenate([b.vertices for b in self.bodies])
        self.size = float(np.linalg.norm(np.ptp(allv, axis=0)))
        self.tol = 1e-7 * self.size if tol is None else float(tol)
        if ground and allv[:, 2].min() < -self.tol:
            raise ValueError("with a ground plane every body must be at z >= 0")
        metal = [b for b in self.bodies if b.material is None]
        self.metal = None
        if metal:
            off = np.cumsum([0] + [len(b.vertices) for b in metal])
            v, f = _weld(np.concatenate([b.vertices for b in metal]),
                         np.concatenate([b.faces + o for b, o in zip(metal, off)]), self.tol)
            self.metal = _Surface(v, f, self.ground)
        self.dielectrics = []
        for b in self.bodies:
            if b.material is not None:
                v, f = _weld(b.vertices, b.faces, self.tol)
                self.dielectrics.append((b, _Surface(v, f, False, closed_required=True)))
        self._gaps = [self._gap(p) for p in self.ports]

    @property
    def n_unknowns(self) -> int:
        return (self.metal.N if self.metal else 0) + 2 * sum(s.N for _, s in self.dielectrics)

    def max_edge(self) -> float:
        """Longest mesh edge in metres (keep it below a tenth of the wavelength)."""
        s = ([self.metal] if self.metal else []) + [x for _, x in self.dielectrics]
        return float(max(x.len.max() for x in s))

    def _gap(self, port):
        S = self.metal
        if S is None:
            raise ValueError("a port needs a conductor")
        d = np.asarray(port.direction, float)
        d = d / np.linalg.norm(d)
        g = np.zeros(S.N)
        for a, b in port.edges:
            ends = np.array([a, b], float)
            dist = np.linalg.norm(S.v[None] - ends[:, None], axis=2)
            ij = np.sort(dist.argmin(1))
            if dist.min(1).max() > max(self.tol * 10, 1e-6 * self.size):
                raise ValueError(f"port edge {np.round(ends, 6).tolist()} is not an edge of the mesh")
            m = np.nonzero((S.edge == ij).all(1))[0]
            if not len(m):
                raise ValueError(f"port edge {np.round(ends, 6).tolist()} is not an interior edge of the mesh")
            mid = ends.mean(0)
            for q in m:
                up = (S.T[S.tp[q]].mean(0) - mid) @ d > 1e-9 * self.size
                um = S.tm[q] >= 0 and (S.T[S.tm[q]].mean(0) - mid) @ d > 1e-9 * self.size
                if up != um:                             # the function crosses the gap
                    g[q] = S.elen[q] * (-1.0 if up else 1.0)
        if not np.any(g):
            raise ValueError("the port direction must cross its edges")
        return g

    def matrix(self, fc: float, formulation: str = "auto", alpha: float = 0.5) -> np.ndarray:
        """System matrix at ``fc`` (Hz); see :meth:`solve`."""
        k0 = 2 * np.pi * fc / SPEED_OF_LIGHT
        S, D = self.metal, self.dielectrics
        self._cfie = 0.0
        if formulation == "auto":
            formulation = "cfie" if S is not None and S.closed and not D and not self.ports and not self.ground \
                else "efie"
        if formulation == "cfie":
            if S is None or not S.closed or D or self.ports or self.ground:
                raise ValueError("the combined-field equation needs one closed conductor without ports or ground")
            L, K = _operators(S, S, k0, ("L", "nK"))
            self._cfie = 1 - alpha
            # f . (n x K J) = (f x n) . (K J)
            return ETA0 * (alpha * L + (1 - alpha) * (0.5 * _gram(S) - K))
        if formulation != "efie":
            raise ValueError("formulation is 'auto', 'efie' or 'cfie'")
        surf = ([S] if S is not None else []) + [s for _, s in D]
        nj = [s.N for s in surf]
        first_d = 0 if S is None else 1
        oj = np.cumsum([0] + nj)
        om = {i: oj[-1] + sum(nj[first_d:i]) for i in range(first_d, len(surf))}
        Z = np.zeros((self.n_unknowns, self.n_unknowns), complex)
        for a, A in enumerate(surf):
            ra = slice(oj[a], oj[a + 1])
            for b, B in enumerate(surf):
                rb = slice(oj[b], oj[b + 1])
                both = a in om or b in om
                for mirror in ((False, True) if self.ground else (False,)):
                    L, K = _operators(A, B, k0, ("L", "K") if both else ("L",), mirror)
                    sj, sm = (-1.0, 1.0) if mirror else (1.0, 1.0)      # images of J and M
                    Z[ra, rb] += sj * ETA0 * L
                    if b in om:
                        Z[ra, slice(om[b], om[b] + B.N)] += sm * ETA0 * K
                    if a in om:
                        rm = slice(om[a], om[a] + A.N)
                        Z[rm, rb] -= sj * ETA0 * K
                        if b in om:
                            Z[rm, slice(om[b], om[b] + B.N)] += sm * ETA0 * L
                if a == b and a in om:                      # inside of the body
                    nr = np.sqrt(D[a - first_d][0].permittivity(fc) + 0j)      # Im <= 0
                    L, K = _operators(A, A, k0 * nr, ("L", "K"))
                    rm = slice(om[a], om[a] + A.N)
                    Z[ra, ra] += ETA0 / nr * L
                    Z[ra, rm] += ETA0 * K
                    Z[rm, ra] -= ETA0 * K
                    Z[rm, rm] += ETA0 * nr * L
        return Z

    def solve(self, fc: float, incident=None, polarization=None, formulation: str = "auto", alpha: float = 0.5,
              max_unknowns: int = 12000) -> "Solution":
        """Solve the currents at ``fc`` (Hz).

        With ports, one solution per port for 1 V across it (the others
        shorted). With ``incident (K, 3)`` (propagation directions), two
        solutions per direction: 1 V/m plane waves polarised along theta and
        phi of the direction back to the source, the bases of
        :func:`propagon.radar.rcs`. ``polarization (K, 3)`` instead gives one
        solution per direction with that electric field.

        ``formulation``: ``"efie"``, ``"cfie"`` or ``"auto"`` (CFIE for a
        closed conductor without ports). ``alpha`` weighs the electric part
        of the CFIE."""
        if self.n_unknowns > max_unknowns:
            raise MemoryError(f"{self.n_unknowns} unknowns need {self.n_unknowns ** 2 * 16 / 1e9:.1f} GB; "
                              f"use a coarser mesh or raise max_unknowns")
        Z = self.matrix(fc, formulation, alpha)
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        n = self.n_unknowns
        cols, exc = [], []
        if incident is None:
            if not self.ports:
                raise ValueError("give a port or an incident direction")
            for g in self._gaps:
                v = np.zeros(n, complex)
                v[:len(g)] = g
                cols.append(v)
        else:
            ki = np.atleast_2d(np.asarray(incident, float))
            ki = ki / np.linalg.norm(ki, axis=1, keepdims=True)
            if polarization is None:
                from ..radar import _basis
                exc = [(d, e) for d, B in zip(ki, _basis(-ki)) for e in B]
            else:
                exc = list(zip(ki, np.broadcast_to(np.asarray(polarization, float), ki.shape)))
            cols = [self._plane_wave(k, d, e) for d, e in exc]
        x = np.linalg.solve(Z, np.array(cols).T)
        return Solution(self, float(fc), x, exc)

    def _plane_wave(self, k, d, e):
        S = self.metal
        parts, mparts = [], []
        surf = ([(S, False)] if S is not None else []) + [(s, True) for _, s in self.dielectrics]
        waves = [(d, e)] + ([(d * _MIRROR, -e * _MIRROR)] if self.ground else [])
        for A, diel in surf:
            a, w = triangle_points(A.T, 7)
            b = (a[:, :, None] - A.T[:, None]) * (A.len / 2)[:, None, :, None]
            E = sum(np.exp(-1j * k * (a @ dd))[..., None] * ee for dd, ee in waves)
            H = sum(np.exp(-1j * k * (a @ dd))[..., None] * np.cross(dd, ee) for dd, ee in waves)      # eta0 H
            t = np.einsum("m,pmic,pmc->pi", w, b, E, optimize=True)
            if self._cfie:
                c = self._cfie
                t = (1 - c) * t + c * np.einsum("m,pmic,pmc->pi", w, b, np.cross(A.n[:, None], H), optimize=True)
            parts.append(A.gather(t.reshape(1, -1))[0])
            if diel:
                mparts.append(A.gather(np.einsum("m,pmic,pmc->pi", w, b, H, optimize=True).reshape(1, -1))[0])
        return np.concatenate(parts + mparts)


@dataclass
class Solution:
    """Currents of a :class:`Model` at one frequency: ``x (unknowns, K)``, one
    column per port or incident wave."""

    model: Model
    fc: float
    x: np.ndarray
    excitations: list = field(default_factory=list)

    # ------------------------------------------------------------- ports
    @property
    def k(self) -> float:
        return 2 * np.pi * self.fc / SPEED_OF_LIGHT

    def _need_ports(self):
        if self.excitations or not self.model.ports:
            raise ValueError("this solution was not driven by ports")

    def y_matrix(self) -> np.ndarray:
        """Port admittance matrix (S)."""
        self._need_ports()
        G = np.array(self.model._gaps)
        return G @ self.x[:G.shape[1]]

    def z_matrix(self) -> np.ndarray:
        """Port impedance matrix (ohm)."""
        return np.linalg.inv(self.y_matrix())

    def impedance(self) -> complex:
        """Input impedance of a one-port antenna (ohm)."""
        z = self.z_matrix()
        if z.size != 1:
            raise ValueError("more than one port: use z_matrix()")
        return complex(z[0, 0])

    def s_matrix(self, z0: float = 50.0) -> np.ndarray:
        """Scattering matrix for the reference impedance ``z0``."""
        Y = self.y_matrix() * z0
        I = np.eye(len(Y))
        return np.linalg.solve(I + Y, I - Y)

    # ------------------------------------------------------------ fields
    def _sources(self, x):
        """Surfaces with their electric (A/m) and magnetic (V/m) moments."""
        m, o = self.model, 0
        surf = ([m.metal] if m.metal else []) + [s for _, s in m.dielectrics]
        J = []
        for s in surf:
            J.append(s.moments(x[o:o + s.N]))
            o += s.N
        out = []
        for i, s in enumerate(surf):
            M = None
            if i >= (1 if m.metal else 0):
                c, b = s.moments(x[o:o + s.N])
                M = (ETA0 * c, ETA0 * b)
                o += s.N
            out.append((s, J[i], M))
        return out

    def _far_cartesian(self, d, x):
        """Transverse far field ``F (D, 3, K)`` with ``E = F exp(-j k r) / r``."""
        k = self.k
        F = np.zeros((len(d), 3, x.shape[1]), complex)
        for s, J, M in self._sources(x):
            p, w = triangle_points(s.T, 3)
            W = w[None, :] * s.area[:, None]
            cur = [None if c is None else
                   (np.einsum("fk,fmc->fmck", c[0], p) - c[1][:, None]) * W[..., None, None] for c in (J, M)]
            for mirror in ((False, True) if self.model.ground else (False,)):
                q = (p * _MIRROR if mirror else p).reshape(-1, 3)
                for i in range(0, len(d), 256):
                    dd = d[i:i + 256]
                    ph = np.exp(1j * k * dd @ q.T)
                    for c, kind in zip(cur, "JM"):
                        if c is None:
                            continue
                        f = c.reshape(-1, 3, c.shape[-1])
                        if mirror:
                            f = f * _MIRROR[None, :, None] * (-1.0 if kind == "J" else 1.0)
                        N = np.einsum("dp,pck->dck", ph, f, optimize=True)
                        if kind == "J":
                            N = N - np.einsum("dc,dek,de->dck", dd, N, dd)
                            F[i:i + 256] += -1j * k * ETA0 / (4 * np.pi) * N
                        else:
                            F[i:i + 256] += 1j * k / (4 * np.pi) * np.cross(dd[:, :, None], N, axis=1)
        if self.model.ground:
            F[d[:, 2] < -1e-9] = 0
        return F

    def far_field(self, theta, phi, weights=None) -> np.ndarray:
        """Far field ``(..., 2, K)``: theta and phi components of ``r E exp(j k r)``
        (V) at zenith ``theta`` and azimuth ``phi`` (radians). ``weights``
        combines the columns (port voltages, ``(K,)`` or ``(K, C)``)."""
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        x = self._combined(weights)
        d = unit_vector(theta.ravel(), phi.ravel())
        F = self._far_cartesian(d, x)
        B = np.stack([theta_hat(theta.ravel(), phi.ravel()), phi_hat(phi.ravel())], 1)
        return np.einsum("dpc,dck->dpk", B, F).reshape(theta.shape + (2, -1))

    def _combined(self, weights):
        if weights is None:
            return self.x
        w = np.asarray(weights, complex)
        return self.x @ (w[:, None] if w.ndim == 1 else w)

    def fields(self, points, weights=None, total: bool = True):
        """Electric (V/m) and magnetic (A/m) field ``(N, 3, K)`` at ``points
        (N, 3)`` outside the bodies; ``total`` adds the incident plane wave."""
        r = np.atleast_2d(np.asarray(points, float))
        x = self._combined(weights)
        k = self.k
        E = np.zeros((len(r), 3, x.shape[1]), complex)
        H = np.zeros_like(E)

        def curl(gg, r, c, b):                            # int grad G x (c r' - b) = gg x (c r - b)
            X = np.einsum("nqc,qk->nck", gg, c, optimize=True)
            return np.cross(X, r[:, :, None], axis=1) - np.stack(
                [np.einsum("nq,qk->nk", gg[:, :, (i + 1) % 3], b[:, (i + 2) % 3], optimize=True)
                 - np.einsum("nq,qk->nk", gg[:, :, (i + 2) % 3], b[:, (i + 1) % 3], optimize=True)
                 for i in range(3)], 1)

        for s, J, M in self._sources(x):
            for mirror in ((False, True) if self.model.ground else (False,)):
                T = s.T * _MIRROR if mirror else s.T
                cen = T.mean(1)
                rad = np.linalg.norm(T - cen[:, None], axis=2).max(1)
                step = max(1, 1_000_000 // len(T))
                for i in range(0, len(r), step):
                    ri = r[i:i + step]
                    g0, g1, gg = inner_far(ri, T, s.area, k, 3, True)
                    a, b = np.nonzero(np.linalg.norm(ri[:, None] - cen[None], axis=2) < 4 * rad)
                    if len(a):
                        h = inner_near(ri[a][:, None], T[b], s.area[b], k, 7, True)
                        g0[a, b], g1[a, b], gg[a, b] = h[0][:, 0], h[1][:, 0], h[2][:, 0]
                    for cur, kind in ((J, "J"), (M, "M")):
                        if cur is None:
                            continue
                        c, bb = cur
                        if mirror:
                            sg = -1.0 if kind == "J" else 1.0
                            c, bb = sg * c, sg * bb * _MIRROR[None, :, None]
                        A = np.einsum("nqc,qk->nck", g1, c, optimize=True) - np.einsum("nq,qck->nck", g0, bb, optimize=True)
                        P = np.einsum("nqc,qk->nck", gg, 2 * c, optimize=True)
                        Lf = 1j * k * A - P / (1j * k)
                        Kf = curl(gg, ri, c, bb)
                        if kind == "J":
                            E[i:i + step] -= ETA0 * Lf
                            H[i:i + step] += Kf
                        else:
                            E[i:i + step] -= Kf
                            H[i:i + step] -= Lf / ETA0
        if total and self.excitations and weights is None:
            for c, (d, e) in enumerate(self.excitations):
                for dd, ee in [(d, e)] + ([(d * _MIRROR, -e * _MIRROR)] if self.model.ground else []):
                    ph = np.exp(-1j * k * (r @ dd))[:, None]
                    E[:, :, c] += ph * ee
                    H[:, :, c] += ph * np.cross(dd, ee) / ETA0
        return E, H

    # ------------------------------------------------------------- power
    def input_power(self, weights=None) -> np.ndarray:
        """Power into the ports (W) for the port voltages in ``weights``."""
        Y = self.y_matrix()
        V = np.eye(len(Y)) if weights is None else np.asarray(weights, complex).reshape(len(Y), -1)
        return 0.5 * np.real(np.einsum("ik,ik->k", V, np.conj(Y @ V)))

    def _sphere(self):
        m = self.model
        v = np.concatenate([b.vertices for b in m.bodies])
        n = int(np.ceil(self.k * np.linalg.norm(v, axis=1).max())) + 8
        u, w = np.polynomial.legendre.leggauss(n)
        if m.ground:                                      # upper half only
            u, w = (u + 1) / 2, w / 2
        ph = np.arange(2 * n) * np.pi / n
        th, p = np.meshgrid(np.arccos(u), ph, indexing="ij")
        return th, p, np.broadcast_to((w * np.pi / n)[:, None], th.shape)

    def radiated_power(self, weights=None) -> np.ndarray:
        """Radiated power (W): the far field integrated over the sphere."""
        th, ph, w = self._sphere()
        F = self.far_field(th, ph, weights)
        return np.einsum("ab,abpk->k", w, np.abs(F) ** 2) / (2 * ETA0)

    def efficiency(self, weights=None) -> np.ndarray:
        """Radiated over input power (loss in the dielectric bodies)."""
        return self.radiated_power(weights) / self.input_power(weights)

    # ---------------------------------------------------- joins to Propagon
    def port_drive(self, z0: float = 50.0) -> np.ndarray:
        """Port voltages when one port at a time is fed by a matched source of
        1 W available power and the others end in ``z0``; ``(ports, ports)``."""
        Y = self.y_matrix()
        return np.linalg.solve(np.eye(len(Y)) + z0 * Y, np.eye(len(Y))) * np.sqrt(8 * z0)

    def pattern_array(self, gain: str = "realized", z0: float = 50.0, res_deg: float = 2.0, origin=(0.0, 0.0, 0.0),
                      name: str = "full-wave"):
        """The antenna as a :class:`~propagon.arrayant.PatternArray`, one
        element per port, for every simulator and ray tracer of Propagon.

        ``gain="realized"``: ``|F|^2`` is the gain over the power available
        from a ``z0`` source, with mismatch and coupling between the ports
        (the others end in ``z0``). ``"gain"``: over the power that enters
        the port, the others open. ``origin``: point the phase refers to; the
        elements are all placed there, the phase differences between them are
        in their patterns."""
        from ..arrayant import PatternArray
        self._need_ports()
        if gain == "realized":
            V, P = self.port_drive(z0), 1.0
        elif gain == "gain":
            V = self.z_matrix()                           # 1 A into one port, the others open
            P = self.input_power(V)
        else:
            raise ValueError("gain is 'realized' or 'gain'")
        x = self._combined(V)
        o = np.asarray(origin, float)
        v = np.concatenate([b.vertices for b in self.model.bodies])
        rho = np.linalg.norm(v[:, :2], axis=1).max()
        n = 2 * (int(np.ceil(self.k * rho)) + 10)          # the pattern is band-limited in azimuth
        el = np.linspace(-90, 90, int(round(180 / res_deg)) + 1)
        az = np.linspace(-180, 180, int(round(360 / res_deg)) + 1)
        n = min(n + (n % 2), len(az) - 1)
        ph = np.arange(n) * 2 * np.pi / n - np.pi
        E, A = np.meshgrid(np.pi / 2 - np.deg2rad(el), ph, indexing="ij")
        F = self._far_cartesian(unit_vector(E.ravel(), A.ravel()), x).reshape(len(el), n, 3, -1)
        c = np.fft.fft(F, axis=1) / n
        order = np.fft.fftfreq(n, 1 / n)
        a = np.deg2rad(az)
        F = np.einsum("am,emck->eack", np.exp(1j * np.outer(a + np.pi, order)), c, optimize=True)
        th, a = np.meshgrid(np.pi / 2 - np.deg2rad(el), a, indexing="ij")
        B = np.stack([theta_hat(th, a), phi_hat(a)], 2)
        F = np.einsum("eapc,eack->eapk", B, F) * np.exp(-1j * self.k * (unit_vector(th, a) @ o))[..., None, None]
        F = np.moveaxis(F, -1, 0) * np.sqrt(4 * np.pi / (2 * ETA0) / np.broadcast_to(P, (x.shape[1],)))[:, None, None, None]
        # field patterns of Propagon have no j: a positive theta dipole field stays as it is
        return PatternArray(F[..., 0], F[..., 1], np.deg2rad(el), np.deg2rad(az),
                            positions=np.broadcast_to(o, (len(F), 3)), fc=self.fc, name=name)

    def scattering(self, scattered, reference=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Scattering matrices ``S (K, D, 2, 2)`` for the ``K`` incident and
        ``D`` scattered directions, ``|S|^2`` in m^2, phase referred to
        ``reference``: same bases as :func:`propagon.radar.rcs`."""
        if not self.excitations or len(self.excitations) % 2:
            raise ValueError("solve with incident directions and no polarization first")
        ks = np.atleast_2d(np.asarray(scattered, float))
        ks = ks / np.linalg.norm(ks, axis=1, keepdims=True)
        from ..radar import _basis
        F = np.einsum("dpc,dck->dpk", _basis(ks), self._far_cartesian(ks, self.x))
        ref = np.asarray(reference, float)
        ki = np.array([d for d, _ in self.excitations])
        F = F * np.exp(1j * self.k * (ki @ ref))[None, None] * np.exp(-1j * self.k * (ks @ ref))[:, None, None]
        S = np.sqrt(4 * np.pi) * F.reshape(len(ks), 2, -1, 2)
        return np.moveaxis(S, 2, 0)
