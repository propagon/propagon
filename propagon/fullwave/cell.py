"""Finite elements for periodic structures: walls with an inside, patterned
windows, and the elements of large antenna arrays.

A :class:`Cell` is one period of a structure that repeats along ``x`` and
``y`` and has a finite thickness along ``z``: a hollow brick, one stud of a
partition wall, one mesh of a reinforcement, one opening in the coating of a
window, one patch of an array panel. The field inside is expanded in edge
elements of order ``p`` on bricks (Nedelec, "Mixed finite elements in R3",
Numer. Math. 35, 1980), quasi-periodic from cell to cell. Above and below, the
field is a sum of plane waves (Floquet orders), which ends the mesh exactly at
the faces of the structure, without an absorbing layer.

The result is the exact reflection and transmission of the infinite wall, for
any direction and polarisation: the mirror direction, straight through, and
every other direction into which a periodic wall sends waves
(:class:`CellSolution`). :mod:`~propagon.fullwave.walls` puts it into the ray
tracer.

Axes: the wave comes from above (``z`` large) and travels along
``(sin theta cos phi, sin theta sin phi, -cos theta)``. Time convention
``exp(+j w t)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .mom import ETA0

__all__ = ["Cell", "CellSolution"]

EPS0 = 8.8541878128e-12
METAL = "metal"


def _lobatto(p):
    """The ``p + 1`` Gauss-Lobatto points on [0, 1]."""
    inner = np.polynomial.legendre.Legendre.basis(p).deriv().roots().real if p > 1 else []
    return 0.5 * (1 + np.r_[-1.0, np.sort(inner), 1.0])


def _lagrange(nodes, x):
    """Values and derivatives ``(len(x), len(nodes))`` of the Lagrange
    polynomials of ``nodes`` at ``x``."""
    n = len(nodes)
    L, dL = np.ones((len(x), n)), np.zeros((len(x), n))
    for i in range(n):
        for j in range(n):
            if j != i:
                dL[:, i] = dL[:, i] * (x - nodes[j]) / (nodes[i] - nodes[j]) + L[:, i] / (nodes[i] - nodes[j])
                L[:, i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
    return L, dL


class _Axis:
    """Elements along one axis: matrices of the continuous ("node") and of the
    discontinuous ("edge") functions, element by element."""

    def __init__(self, lines, p, kt=0.0, periodic=True):
        self.uniform = lines is None                      # nothing changes along this axis: one plane wave
        self.kt, self.periodic = kt, periodic
        if self.uniform:
            one = np.ones((1, 1, 1), complex)
            self.n, self.length = 1, 1.0
            self.Mn, self.Me, self.Kn, self.D = one, one, one * kt ** 2, one * (-1j * kt)
            self.node, self.edge = np.zeros((1, 1), int), np.zeros((1, 1), int)
            self.phase, self.n_node, self.n_edge = np.ones((1, 1), complex), 1, 1
            return
        self.lines = np.asarray(lines, float)
        h = np.diff(self.lines)
        self.n, self.length = len(h), self.lines[-1] - self.lines[0]
        gn = _lobatto(p)
        ge = 0.5 * (1 + np.polynomial.legendre.leggauss(p)[0])
        q, w = np.polynomial.legendre.leggauss(p + 2)
        q, w = 0.5 * (1 + q), 0.5 * w
        N, dN = _lagrange(gn, q)
        Ed, _ = _lagrange(ge, q)
        self.gn, self.ge = gn, ge
        W = w[:, None]
        hh = h[:, None, None]
        self.Mn, self.Kn = hh * (N.T @ (W * N)), (dN.T @ (W * dN)) / hh
        self.Me, self.D = hh * (Ed.T @ (W * Ed)), np.repeat((Ed.T @ (W * dN))[None], self.n, 0)
        i = np.arange(self.n)[:, None] * p + np.arange(p + 1)
        self.edge = np.arange(self.n)[:, None] * p + np.arange(p)
        self.n_edge = self.n * p
        self.phase = np.ones(i.shape, complex)
        if periodic:
            wrap = i == self.n * p
            self.phase[wrap] = np.exp(-1j * kt * self.length)
            i = np.where(wrap, 0, i)
            self.n_node = self.n * p
        else:
            self.n_node = self.n * p + 1
        self.node = i

    def fourier(self, k):
        """Projection of both kinds of functions on ``exp(-j k x) / sqrt(length)``: ``(K, n_node), (K, n_edge)``."""
        k = np.atleast_1d(k)
        if self.uniform:
            return np.ones((len(k), 1), complex), np.ones((len(k), 1), complex)
        h = np.diff(self.lines)
        nq = 6 + len(self.gn) + int(np.ceil(np.abs(k).max() * h.max() / 2))
        q, w = np.polynomial.legendre.leggauss(nq)
        q, w = 0.5 * (1 + q), 0.5 * w
        N, _ = _lagrange(self.gn, q)
        Ed, _ = _lagrange(self.ge, q)
        x = self.lines[:-1, None] + h[:, None] * q
        ex = np.exp(1j * k[:, None, None] * x) * (w * h[:, None]) / np.sqrt(self.length)
        Fn, Fe = np.zeros((len(k), self.n_node), complex), np.zeros((len(k), self.n_edge), complex)
        for e in range(self.n):
            np.add.at(Fn, (slice(None), self.node[e]), (ex[:, e] @ N) * self.phase[e])
            Fe[:, self.edge[e]] = ex[:, e] @ Ed
        return Fn, Fe


def _divide(points, index, k0, per_wave, metal_edges=(), grade=2, ratio=0.25):
    """Element borders through ``points``: ``index[i]`` is the largest refractive
    index between points ``i`` and ``i + 1``; intervals that touch an edge of a
    thin metal sheet are graded towards it."""
    out = [points[0]]
    for a, b, n in zip(points[:-1], points[1:], index):
        cuts = [a, b]
        L = b - a
        left, right = a in metal_edges, b in metal_edges
        if left or right:
            m = 0.5 * (a + b) if left and right else None
            s = [ratio ** g for g in range(1, grade + 1)]
            if left:
                cuts += [a + (0.5 if m else 1.0) * L * r for r in s]
            if right:
                cuts += [b - (0.5 if m else 1.0) * L * r for r in s]
            cuts += [m] if m else []
            cuts = sorted(cuts)
        for u, v in zip(cuts[:-1], cuts[1:]):
            c = max(1, int(np.ceil((v - u) * k0 * n / (2 * np.pi) * per_wave - 1e-9)))
            out += list(np.linspace(u, v, c + 1)[1:])
    return np.array(out)


@dataclass
class Cell:
    """One period of a wall, a window coating or an array panel.

    ``period``: ``(x, y)`` in metres; ``None`` for an axis along which nothing
    changes (hollow bricks, studs, slats). ``thickness``: along ``z`` (m).
    ``material``: what fills the cell before :meth:`box`, :meth:`sheet` and
    :meth:`bar` change it: a complex relative permittivity (``eps' - j eps''``),
    a material or its name; ``"metal"`` is a perfect conductor.
    ``backing="metal"`` closes the lower face with a perfect conductor.
    """

    period: tuple
    thickness: float
    material: object = 1.0
    backing: str = "air"
    name: str = "cell"
    boxes: list = field(default_factory=list)
    sheets: list = field(default_factory=list)
    ports: list = field(default_factory=list)

    def _span(self, s, axis):
        full = self.thickness if axis == 2 else self.period[axis]
        if s is None or full is None:
            return (0.0, 1.0 if full is None else full)
        a, b = float(s[0]), float(s[1])
        if a < -1e-12 or b > full + 1e-12 or b <= a:
            raise ValueError(f"({a:g}, {b:g}) m does not fit in the cell (0 to {full:g} m)")
        return (a, b)

    def box(self, x, y, z, material) -> "Cell":
        """Fill the box ``x, y, z`` (each ``(from, to)`` in metres or ``None``
        for the whole cell); later boxes win."""
        self.boxes.append((self._span(x, 0), self._span(y, 1), self._span(z, 2), material))
        return self

    def bar(self, center, radius, material=METAL, axis="y", steps=6) -> "Cell":
        """A round bar along ``axis`` (``"x"`` or ``"y"``) with its centre at
        ``center = (across, z)``, built from ``steps`` boxes with the area of
        the circle."""
        c, zc = center
        t = (np.arange(steps) + 0.5) / steps * np.pi / 2
        edge = np.sin(np.arange(steps + 1) / steps * np.pi / 2)
        half = np.cos(t)
        half *= np.sqrt(np.pi / 4 / np.sum(half * np.diff(edge)))
        for i in range(steps):
            w = radius * half[i]
            for s in (-1, 1):
                z = sorted((zc + s * radius * edge[i], zc + s * radius * edge[i + 1]))
                a = (c - w, c + w)
                self.box(a if axis == "y" else None, None if axis == "y" else a, z, material)
        return self

    def sheet(self, x, y, z: float, resistance: float = 0.0) -> "Cell":
        """A thin metal sheet ``x`` by ``y`` in the plane ``z``; ``x`` and
        ``y`` as in :meth:`box`. ``resistance`` in ohm per square: zero for a
        perfect conductor, a few ohm for the coating of an energy-saving window."""
        self.sheets.append((self._span(x, 0), self._span(y, 1), float(z), float(resistance)))
        return self

    def port(self, center, z, width: float) -> "Cell":
        """A feed: a vertical current over ``z = (from, to)`` spread over a
        square of ``width`` around ``center = (x, y)``, like the pin of a
        probe-fed patch."""
        x, y = center
        self.ports.append(((x - width / 2, x + width / 2), (y - width / 2, y + width / 2), self._span(z, 2)))
        return self

    @staticmethod
    def permittivity(material, fc):
        """Complex relative permittivity, or ``None`` for a perfect conductor."""
        if isinstance(material, str) and material == METAL:
            return None
        if isinstance(material, (int, float, complex)):
            e = complex(material)
        else:
            from ..materials import get_material
            e = complex(get_material(material).permittivity(fc, warn=False))
        return None if abs(e) > 2000 else e

    def _grid(self, fc, order, per_wave, grade):
        k0 = 2 * np.pi * fc / SPEED_OF_LIGHT
        solids = [((0.0, self.period[0] or 1.0), (0.0, self.period[1] or 1.0), (0.0, self.thickness), self.material)] + self.boxes
        eps = [self.permittivity(m, fc) for *_, m in solids]
        full_sheet = tuple((0.0, p or 1.0) for p in self.period)
        lines = []
        for d in range(3):
            if d < 2 and self.period[d] is None:
                lines.append(None)
                continue
            pts = [v for b in solids for v in b[d]] + [v for q in self.ports for v in q[d]]
            pts += [v for q in self.sheets for v in (q[d] if d < 2 else (q[2],))]
            pts = np.unique(np.round(pts, 12))
            pts = pts[np.r_[True, np.diff(pts) > 1e-9]]
            mid = 0.5 * (pts[1:] + pts[:-1])
            idx = [max([1.0] + [abs(np.sqrt(e)) for b, e in zip(solids, eps) if e is not None and b[d][0] < m < b[d][1]]) for m in mid]
            if d < 2:
                full = self.period[d]
                spans = [q[d] for q in self.sheets if q[3] == 0] + [b[d] for b, e in zip(solids, eps) if e is None]
                edges = {round(v, 12) for u in spans if u[1] - u[0] < full - 1e-9 for v in u}
                if edges & {0.0, round(full, 12)}:                            # the two ends of the cell are one place
                    edges |= {0.0, round(full, 12)}
            else:
                edges = {round(q[2], 12) for q in self.sheets if q[3] == 0 and (q[0], q[1]) != full_sheet}
            near = {v for v in pts if any(abs(v - e) < 1e-9 for e in edges)}
            lines.append(_divide(list(pts), idx, k0, per_wave, near, grade))
        return k0, lines, solids, eps

    def solve(self, fc: float, theta: float = 0.0, phi: float = 0.0, order: int = 3, per_wave: float | None = None,
              grade: int = 1) -> "CellSolution":
        """The field for waves from the direction ``theta`` (from the normal)
        and ``phi`` (degrees), both polarisations, and for the ports.

        ``order``: polynomial order of the elements; ``per_wave``: elements per
        wavelength in each material (default by order: 3 for order 3);
        ``grade``: levels of smaller elements at metal edges.
        """
        if per_wave is None:
            per_wave = {1: 20.0, 2: 6.0, 3: 3.0, 4: 2.0}.get(order, 1.4)
        k0, lines, solids, eps = self._grid(fc, order, per_wave, grade)
        th, ph = np.radians(max(float(theta), 1e-3)), np.radians(float(phi))
        kt = k0 * np.sin(th) * np.array([np.cos(ph), np.sin(ph)])
        ax = _Axis(lines[0], order, kt[0])
        ay = _Axis(lines[1], order, kt[1])
        az = _Axis(lines[2], order, 0.0, periodic=False)
        return _System(self, fc, k0, (th, ph), kt, (ax, ay, az), lines, solids, eps, order).solve()

    def element_pattern(self, fc: float, z0: float = 50.0, port: int = 0, res_deg: float = 5.0, order: int = 2,
                        name: str = "array element", **kw):
        """Pattern of one element inside a large panel, with every other
        element in place and ended in ``z0`` ohm: a
        :class:`~propagon.arrayant.PatternArray` whose ``|F|^2`` is the realised
        gain, mismatch included. The panel faces ``+x`` of the pattern; the
        ``x`` axis of the cell points to ``+y`` and its ``y`` axis up. The
        panel is infinite, so nothing is radiated behind it. ``res_deg``: step
        of the pattern (degrees), one solution per direction."""
        from ..arrayant import PatternArray
        el = np.deg2rad(np.linspace(-90, 90, int(round(180 / res_deg)) + 1))
        az = np.deg2rad(np.linspace(-180, 180, int(round(360 / res_deg)) + 1))
        (xa, xb), (ya, yb), _ = self.ports[port]
        c = np.array([0.5 * (xa + xb), 0.5 * (ya + yb)])
        F = np.zeros((2, len(el), len(az)), complex)
        for i, e in enumerate(el):
            for j, a in enumerate(az):
                r = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])      # cell axes: x, y, normal
                if r[2] < 0.02:
                    continue
                s = self.solve(fc, np.degrees(np.arccos(min(r[2], 1.0))), np.degrees(np.arctan2(r[1], r[0])), order=order, **kw)
                w = s.element_field(port, z0) * np.exp(-1j * s.k0 * (r[:2] @ c))
                F[0, i, j] = w @ np.array([np.sin(e) * np.sin(a), -np.cos(e), np.sin(e) * np.cos(a)])      # theta points down
                F[1, i, j] = w @ np.array([np.cos(a), 0.0, -np.sin(a)])
        return PatternArray(F[:1], F[1:], el, az, positions=np.zeros((1, 3)), fc=fc, name=name)


class _System:
    """Matrix of one cell at one frequency and one direction."""

    def __init__(self, cell, fc, k0, angles, kt, axes, lines, solids, eps, order):
        self.cell, self.fc, self.k0, self.angles, self.kt, self.axes, self.lines = cell, fc, k0, angles, kt, axes, lines
        self.solids, self.eps, self.order = solids, eps, order
        ax, ay, az = axes
        self.nxy = ax.n_edge * ay.n_node, ax.n_node * ay.n_edge, ax.n_node * ay.n_node
        self.plane = self.nxy[0] + self.nxy[1]                       # unknowns on one plane: E_x, then E_y
        p = az.D.shape[1]
        self.p = p
        self.inner = self.plane * (p - 1) + self.nxy[2] * p          # between two planes
        self.stride = self.plane + self.inner
        self.size = az.n * self.stride + self.plane

    def _material(self, d):
        """Midpoints of the elements along axis ``d`` (0.5 when uniform)."""
        ln = self.lines[d]
        return np.array([0.5]) if ln is None else 0.5 * (ln[1:] + ln[:-1])

    def _eps_map(self):
        """Permittivity ``(nx, ny, nz)`` and mask of perfect conductors."""
        mx, my, mz = (self._material(d) for d in range(3))
        e = np.ones((len(mx), len(my), len(mz)), complex)
        pec = np.zeros(e.shape, bool)
        for (bx, by, bz, _), ep in zip(self.solids, self.eps):
            s = np.ix_((mx > bx[0]) & (mx < bx[1]) if self.lines[0] is not None else [True],
                       (my > by[0]) & (my < by[1]) if self.lines[1] is not None else [True], (mz > bz[0]) & (mz < bz[1]))
            pec[s] = ep is None
            if ep is not None:
                e[s] = ep
        return e, pec

    def _index(self, ez):
        """Global numbers and phases of the local functions of all elements of
        layer ``ez``: E_x ``(nx, ny, e, n, n)``, E_y ``(nx, ny, n, e, n)``, E_z ``(nx, ny, n, n, e)``."""
        ax, ay, az = self.axes
        off = ez * self.stride
        a = az.D.shape[2]
        zn = np.array([0] + [self.plane + self.plane * (k - 1) for k in range(1, a - 1)] + [self.stride])
        ze = self.plane * (a - 1) + self.nxy[2] * np.arange(self.p)
        gx = ax.edge[:, None, :, None] * ay.n_node + ay.node[None, :, None, :]
        gy = self.nxy[0] + ax.node[:, None, :, None] * ay.n_edge + ay.edge[None, :, None, :]
        gz = ax.node[:, None, :, None] * ay.n_node + ay.node[None, :, None, :]
        px = np.broadcast_to(ay.phase[None, :, None, :], gx.shape)
        py = np.broadcast_to(ax.phase[:, None, :, None], gy.shape)
        pz = ax.phase[:, None, :, None] * ay.phase[None, :, None, :]
        ex = lambda q, m: np.repeat(q[..., None], m, -1)                     # noqa: E731
        return ((off + gx[..., None] + zn, ex(px, a)), (off + gy[..., None] + zn, ex(py, a)), (off + gz[..., None] + ze, ex(pz, self.p)))

    def layer(self, ez, eps):
        """Rows, columns and values of the element matrices of layer ``ez``."""
        ax, ay, az = self.axes
        k2 = self.k0 ** 2
        Mz, Ez, Kz, Dz = az.Mn[ez], az.Me[ez], az.Kn[ez], az.D[ez]
        e = eps[:, :, ez]
        nx, ny = e.shape
        S = lambda q, x, y, z: np.einsum(q + "->xyijklmn", x, y, z)          # noqa: E731
        one = "xil,yjm,kn"
        w = e[:, :, None, None, None, None, None, None] * k2
        A = {}
        A[0, 0] = S(one, ax.Me, ay.Kn, Mz) + S(one, ax.Me, ay.Mn, Kz) - w * S(one, ax.Me, ay.Mn, Mz)
        A[1, 1] = S(one, ax.Kn, ay.Me, Mz) + S(one, ax.Mn, ay.Me, Kz) - w * S(one, ax.Mn, ay.Me, Mz)
        A[2, 2] = S(one, ax.Kn, ay.Mn, Ez) + S(one, ax.Mn, ay.Kn, Ez) - w * S(one, ax.Mn, ay.Mn, Ez)
        A[0, 1] = -S("xil,ymj,kn", ax.D, ay.D.conj(), Mz)
        A[0, 2] = -S("xil,yjm,nk", ax.D, ay.Mn, Dz)
        A[1, 2] = -S("xil,yjm,nk", ax.Mn, ay.D, Dz)
        a = Mz.shape[0]
        for on, end in self._resistive(ez):                                   # current E / resistance in the sheet
            q = np.zeros((a, a))
            q[end, end] = 1.0
            g = on[:, :, None, None, None, None, None, None] * (1j * self.k0 * ETA0)
            A[0, 0] = A[0, 0] + g * S(one, ax.Me, ay.Mn, q)
            A[1, 1] = A[1, 1] + g * S(one, ax.Mn, ay.Me, q)
        g = self._index(ez)
        rows, cols, vals = [], [], []
        for (r, c), v in A.items():
            (ir, pr), (ic, pc) = g[r], g[c]
            v = v * pr.conj()[..., None, None, None] * pc[:, :, None, None, None]
            R = np.broadcast_to(ir[..., None, None, None], v.shape)
            C = np.broadcast_to(ic[:, :, None, None, None], v.shape)
            rows.append(R.ravel())
            cols.append(C.ravel())
            vals.append(v.ravel())
            if r != c:
                rows.append(C.ravel())
                cols.append(R.ravel())
                vals.append((v.conj()).ravel())                              # the curl term is Hermitian
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)

    def _plane_of(self, z):
        """Layer and side (first or last function) that hold the plane ``z``."""
        k = int(np.argmin(np.abs(self.lines[2] - z)))
        return (k, 0) if k < self.axes[2].n else (k - 1, -1)

    def _covered(self, sx, sy):
        """Elements ``(nx, ny)`` under a sheet."""
        mx, my = self._material(0), self._material(1)
        on = np.ones((len(mx), len(my)), bool)
        if self.lines[0] is not None:
            on &= ((mx > sx[0]) & (mx < sx[1]))[:, None]
        if self.lines[1] is not None:
            on &= ((my > sy[0]) & (my < sy[1]))[None]
        return on

    def _resistive(self, ez):
        """Resistive sheets that belong to layer ``ez``: conductance ``(nx, ny)`` and side."""
        for sx, sy, z, ohm in self.cell.sheets:
            if ohm > 0 and self._plane_of(z)[0] == ez:
                yield self._covered(sx, sy) / ohm, self._plane_of(z)[1]

    def metal(self, pec):
        """Unknowns that vanish on perfect conductors."""
        dead = np.zeros(self.size, bool)
        for ez in range(self.axes[2].n):
            m = pec[:, :, ez]
            if m.any():
                for idx, _ in self._index(ez):
                    dead[idx[m]] = True
        for sx, sy, z, ohm in self.cell.sheets:
            if ohm > 0:
                continue
            (ez, end), on = self._plane_of(z), self._covered(sx, sy)
            for idx, _ in self._index(ez)[:2]:
                dead[idx[..., end][on]] = True
        if self.cell.backing == METAL:
            dead[:self.plane] = True
        return dead

    def modes(self):
        """Floquet orders above and below: transverse wave numbers, admittance
        (times eta0) for TE and TM, and their projection on the plane unknowns."""
        ax, ay, _ = self.axes
        P = self.cell.period
        o = [np.arange(-m, m + 1) for m in (0 if a.uniform else max(2, (a.n_edge + 1) // 2) for a in (ax, ay))]
        kx = self.kt[0] + (2 * np.pi / P[0] * o[0] if P[0] else 0.0 * o[0])
        ky = self.kt[1] + (2 * np.pi / P[1] * o[1] if P[1] else 0.0 * o[1])
        Fxn, Fxe = ax.fourier(kx)
        Fyn, Fye = ay.fourier(ky)
        KX, KY = (q.ravel() for q in np.meshgrid(kx, ky, indexing="ij"))
        M, N = (q.ravel() for q in np.meshgrid(o[0], o[1], indexing="ij"))
        kr = np.hypot(KX, KY)
        c, s = KX / kr, KY / kr
        kz = np.sqrt(self.k0 ** 2 - kr.astype(complex) ** 2)
        kz = np.where(kz.imag > 0, -kz, kz)
        kz = np.where(np.abs(kz) < 1e-6 * self.k0, 1e-6 * self.k0, kz)
        nx, ny = len(kx), len(ky)
        bx = np.einsum("mi,nj->mnij", Fxe, Fyn).reshape(nx * ny, -1)          # projection of E_x and E_y
        by = np.einsum("mi,nj->mnij", Fxn, Fye).reshape(nx * ny, -1)
        te = np.concatenate([-s[:, None] * bx, c[:, None] * by], 1)           # TE along z x kt
        tm = np.concatenate([c[:, None] * bx, s[:, None] * by], 1)
        return dict(m=M, n=N, kx=KX, ky=KY, kz=kz, B=np.concatenate([te, tm]), Y=np.concatenate([kz / self.k0, self.k0 / kz]))

    def solve(self):
        eps, pec = self._eps_map()
        f = self.modes()
        n, B, Y = self.size, f["B"], f["Y"]
        half = len(f["m"])
        i0 = int(np.nonzero((f["m"] == 0) & (f["n"] == 0))[0][0])
        dtn = 1j * self.k0 * (B.conj().T * Y) @ B
        open_below = self.cell.backing != METAL
        rhs = np.zeros((n, (4 if open_below else 2) + len(self.cell.ports)), complex)
        for c, q in enumerate((i0, half + i0)):
            b = 2j * self.k0 * Y[q] * B[q].conj()
            rhs[-self.plane:, c] = b                                          # from above
            if open_below:
                rhs[:self.plane, 2 + c] = b                                   # from below
        J = self._port_vectors()
        rhs[:, rhs.shape[1] - J.shape[1]:] = -1j * self.k0 * ETA0 * J
        x = np.zeros_like(rhs)
        keep = ~self.metal(pec)
        x[keep] = _solve(self, eps, keep, dtn, open_below, rhs)
        top, bot = B @ x[-self.plane:], B @ x[:self.plane]
        top[[i0, half + i0], [0, 1]] -= 1                                     # outgoing part only
        if open_below:
            bot[[i0, half + i0], [2, 3]] -= 1
        Z = -(J.conj().T @ x)
        return CellSolution(self.cell, self.fc, self.k0, np.degrees(self.angles), f, top, bot, Z, J.shape[1], open_below, int(keep.sum()))

    def _port_vectors(self):
        """``int W* . J`` for 1 A through every port."""
        out = np.zeros((self.size, len(self.cell.ports)), complex)
        ax, ay, az = self.axes
        for q, (px, py, pz) in enumerate(self.cell.ports):
            mx, my, mz = (self._material(d) for d in range(3))
            area = (px[1] - px[0]) * (py[1] - py[0])
            for ez in np.nonzero((mz > pz[0]) & (mz < pz[1]))[0]:
                idx, phs = self._index(ez)[2]
                Iz = az.Me[ez].sum(1)                                         # integrals: the functions add up to one
                for i in np.nonzero((mx > px[0]) & (mx < px[1]))[0]:
                    for j in np.nonzero((my > py[0]) & (my < py[1]))[0]:
                        v = np.einsum("i,j,k->ijk", ax.Mn[i].sum(1), ay.Mn[j].sum(1), Iz) / area
                        np.add.at(out[:, q], idx[i, j].ravel(), (v * phs[i, j].conj()).ravel())
        return out


def _solve(sy, eps, keep, dtn, open_below, rhs):
    """Solve on the unknowns ``keep``: sparse LU with SciPy, else elimination
    layer by layer with dense blocks."""
    nz, pl, st, n = sy.axes[2].n, sy.plane, sy.stride, sy.size
    try:
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
    except ImportError:
        sp = None
    if sp is not None:
        parts = [sy.layer(ez, eps) for ez in range(nz)]
        r, c, v = (np.concatenate([p[i] for p in parts]) for i in range(3))
        A = sp.csc_matrix((v, (r, c)), shape=(n, n))
        i = np.arange(pl)
        R, C = (q.ravel() for q in np.meshgrid(i, i, indexing="ij"))
        for off in ([0, n - pl] if open_below else [n - pl]):
            A = A + sp.csc_matrix((dtn.ravel(), (R + off, C + off)), shape=(n, n))
        A = A[keep][:, keep]
        return splu(A.tocsc()).solve(rhs[keep])
    # block elimination: S is what the layers above have left on the current plane
    x = np.zeros_like(rhs)
    S = dtn.copy() if open_below else np.zeros((pl, pl), complex)
    b = rhs[:pl].copy()
    store = []
    for ez in range(nz):
        r, c, v = sy.layer(ez, eps)
        o, w = ez * st, st + pl
        L = np.bincount((r - o) * w + (c - o), v.real, w * w) + 1j * np.bincount((r - o) * w + (c - o), v.imag, w * w)
        L = L.reshape(w, w)
        L[:pl, :pl] += S
        g = np.concatenate([b, rhs[o + pl:o + st]])
        k1 = np.nonzero(keep[o:o + st])[0]
        X = np.linalg.solve(L[np.ix_(k1, k1)], np.concatenate([L[k1, st:], g[k1]], 1))
        store.append((o + k1, X))
        S = L[st:, st:] - L[st:][:, k1] @ X[:, :pl]
        b = rhs[o + st:o + st + pl] - L[st:][:, k1] @ X[:, pl:]
    S += dtn
    k = keep[-pl:]
    x[np.nonzero(k)[0] + n - pl] = np.linalg.solve(S[np.ix_(k, k)], b[k])
    for ez in range(nz - 1, -1, -1):
        rows, X = store[ez]
        up = (ez + 1) * st
        x[rows] = X[:, pl:] - X[:, :pl] @ x[up:up + pl]
    return x[keep]


@dataclass
class CellSolution:
    """Reflection and transmission of a :class:`Cell` for one direction.

    2 x 2 matrices ``[[TE<-TE, TE<-TM], [TM<-TE, TM<-TM]]`` with the signs of
    :func:`propagon.materials.slab_coefficients`; phases refer to the faces of
    the cell.
    """

    cell: Cell
    fc: float
    k0: float
    angles: tuple
    floquet: dict
    top: np.ndarray
    bottom: np.ndarray
    z: np.ndarray
    n_ports: int
    open_below: bool
    n_unknowns: int

    def _at(self, order):
        f = self.floquet
        return int(np.nonzero((f["m"] == order[0]) & (f["n"] == order[1]))[0][0])

    def tangential(self, order=(0, 0), side: str = "reflected", below: bool = False):
        """2 x 2 matrix from the incident ``(E_x, E_y)`` at the face to that of
        an ``order`` leaving on the ``side`` ``"reflected"`` or ``"transmitted"``."""
        f, half, i, i0 = self.floquet, len(self.floquet["m"]), self._at(order), self._at((0, 0))
        amp = self.top if (side == "reflected") != below else self.bottom
        a = amp[[i, half + i]][:, [2, 3] if below else [0, 1]]

        def basis(j):                                                        # rows: TE (z x kt) and TM (along kt)
            c, s = np.array([f["kx"][j], f["ky"][j]]) / np.hypot(f["kx"][j], f["ky"][j])
            return np.array([[-s, c], [c, s]])
        return basis(i).T @ a @ basis(i0)

    def _matrix(self, side, order, below):
        f, half, i, i0 = self.floquet, len(self.floquet["m"]), self._at(order), self._at((0, 0))
        ci, co = f["kz"][i0] / self.k0, f["kz"][i] / self.k0
        amp = self.top if (side == "reflected") != below else self.bottom
        a = amp[[i, half + i]][:, [2, 3] if below else [0, 1]]               # tangential E of TE and TM
        a = a * np.array([[1.0, ci], [1 / co, ci / co]])                      # fields of 1 V/m instead
        return a * np.array([[1.0, -1.0], [1.0, -1.0] if side == "reflected" else [-1.0, 1.0]])

    def reflection(self, order=(0, 0), below: bool = False):
        """Field of the reflected ``order`` for an incident field of one, from
        above (or from ``below``): TE along ``k x n``, TM along ``TE x k`` of each wave."""
        return self._matrix("reflected", order, below)

    def transmission(self, order=(0, 0), below: bool = False):
        """Field of the transmitted ``order`` for an incident field of one."""
        return self._matrix("transmitted", order, below)

    def orders(self):
        """Every direction into which the wall sends power, for waves from
        above: a list of dicts with ``order``, ``side`` (``"reflected"`` or
        ``"transmitted"``), ``direction`` (unit vector) and ``power (2,)``, the
        fractions of the incident TE and TM power."""
        f, out = self.floquet, []
        half = len(f["m"])
        ci = np.cos(np.radians(self.angles[0]))
        for i in np.nonzero(np.abs(f["kz"].imag) < 1e-9 * self.k0)[0]:
            co = f["kz"][i].real / self.k0
            for side, amp, s in (("reflected", self.top, 1), ("transmitted", self.bottom, -1)):
                if s < 0 and not self.open_below:
                    continue
                p = np.abs(amp[i, :2]) ** 2 * co + np.abs(amp[half + i, :2]) ** 2 / co
                out.append(dict(order=(int(f["m"][i]), int(f["n"][i])), side=side, power=p / np.array([ci, 1 / ci]),
                                direction=np.array([f["kx"][i], f["ky"][i], s * co * self.k0]) / self.k0))
        return out

    def absorbed(self):
        """Fraction of the incident TE and TM power lost in the materials."""
        return 1.0 - sum(o["power"] for o in self.orders())

    def impedance(self, port: int = 0):
        """Impedance (ohm) of a port when every element of the infinite array
        is fed with the phases of this direction (scan impedance)."""
        c = self.top.shape[1] - self.n_ports
        return self.z[port, c + port]

    def element_field(self, port: int = 0, z0: float = 50.0):
        """Far-field vector ``(3,)`` in cell axes of one fed element among
        others ended in ``z0``, normalised to the realised gain."""
        f = self.floquet
        half = len(f["m"])
        i0 = int(np.nonzero((f["m"] == 0) & (f["n"] == 0))[0][0])
        c = self.top.shape[1] - self.n_ports + port
        area = (self.cell.period[0] or 1.0) * (self.cell.period[1] or 1.0)
        th, ph = np.radians(self.angles)
        te, tm = self.top[i0, c], self.top[half + i0, c]
        tv = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
        pv = np.array([-np.sin(ph), np.cos(ph), 0.0])
        r_e = 1j * self.k0 / (2 * np.pi) * np.sqrt(area) * (tm * tv + te * np.cos(th) * pv)
        cur = 1.0 / (z0 + self.impedance(port))                               # for a source of 1 V behind z0
        return -1j * r_e * cur * np.sqrt(4 * np.pi / (2 * ETA0) / (1 / (8 * z0)))
