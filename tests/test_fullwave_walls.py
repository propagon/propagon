"""Finite elements for periodic walls, windows and array elements (7.2)."""
import sys

import numpy as np
import pytest

import propagon as pg
from propagon import fullwave as fw
from propagon.fullwave import cell as cell_mod
from propagon.fullwave.walls import WallSurface, _stationary

FC = 3.5e9


@pytest.mark.parametrize("period", [(None, None), (0.04, None), (0.03, 0.03)])
def test_plain_slab_is_exact(period):
    eps, t = 5.3 - 0.3j, 0.05
    s = fw.Cell(period, t, eps).solve(FC, 50, 20, per_wave=4)
    r = pg.materials.slab_coefficients([(eps, t)], FC, np.cos(np.radians(50)))
    R, T = s.reflection(), s.transmission()
    assert np.allclose([R[0, 0], R[1, 1], T[0, 0], T[1, 1]], r, atol=1e-3)
    assert np.allclose([R[0, 1], R[1, 0], T[0, 1], T[1, 0]], 0, atol=1e-6)


def _brick(eps):
    return fw.Cell((0.12, None), 0.1, eps).box((0.015, 0.105), None, (0.015, 0.085), 1.0)


def test_power_and_reciprocity():
    c = _brick(4.0)
    s = c.solve(FC, 35, 25)
    assert np.allclose(s.absorbed(), 0, atol=1e-6)                           # no loss: all power leaves in the orders
    assert len(s.orders()) > 2
    # the way back: the same transmission, with incoming and outgoing polarisation exchanged
    back = c.solve(FC, 35, 25 + 180)
    assert np.allclose(np.abs(s.transmission()), np.abs(back.transmission(below=True).T), atol=1e-6)
    assert np.all(_brick(4.0 - 0.2j).solve(FC, 35, 25).absorbed() > 0.05)


def test_elimination_without_scipy(monkeypatch):
    c = _brick(4.0 - 0.1j).sheet((0.0, 0.05), None, 0.05)
    a = c.solve(FC, 20, 40)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    b = c.solve(FC, 20, 40)
    assert np.allclose(a.top, b.top, atol=1e-9) and np.allclose(a.bottom, b.bottom, atol=1e-9)
    p = fw.Cell((0.04, 0.04), 0.004, 2.5, backing="metal").sheet((0.01, 0.03), (0.01, 0.03), 0.004).port((0.024, 0.02), (0, 0.004), 0.002)
    z = p.solve(FC, 10, 0, order=2, grade=0).impedance()
    monkeypatch.undo()
    assert abs(p.solve(FC, 10, 0, order=2, grade=0).impedance() / z - 1) < 1e-8


def test_babinet_and_resistive_sheet():
    P, t = 0.05, 0.01
    a = fw.Cell((P, None), t).sheet((0, 0.3 * P), None, t / 2).solve(3e9, grade=3).transmission()
    b = fw.Cell((P, None), t).sheet((0.3 * P, P), None, t / 2).solve(3e9, grade=3).transmission()
    air = np.exp(-2j * np.pi * 3e9 / pg.SPEED_OF_LIGHT * t)
    assert abs((a[0, 0] + b[1, 1]) / air - 1) < 3e-3                          # strips and slots complete each other
    T = fw.Cell((P, None), t).sheet(None, None, t / 2, 10.0).solve(3e9).transmission()
    assert abs(T[0, 0] / air - 1 / (1 + fw.ETA0 / 20)) < 1e-5


def test_surface_equals_slab_model_in_the_ray_tracer():
    eps = 5.3 - 0.3j
    plain = pg.Material("plain", eps.real, 0, -eps.imag * 2 * np.pi * FC * cell_mod.EPS0, 0, thickness=0.05)
    rx = np.array([[3, 1, 1.5], [-6, 2, 9], [2, 14, 1.0], [-9, 12, 6]])
    paths = []
    for axis in (None, "horizontal", "vertical"):
        mat = plain if axis is None else fw.wall_material("solved", fw.Cell((0.03, None), 0.05, eps), base=plain, axis=axis, register=False, per_wave=5)
        s = pg.Scene()
        s.ground_plane = False
        c, d = np.cos(0.3), np.sin(0.3)
        v = np.array([[-20, 5, -10], [20, 5, -10], [20, 5, 20], [-20, 5, 20.0]]) @ np.array([[c, d, 0], [-d, c, 0], [0, 0, 1]])
        s.add_mesh(v, np.array([[0, 1, 2], [0, 2, 3]]), material=mat)
        paths.append(pg.RayTracer(s, wall_model="slab", refraction=True, max_depth=1, diffraction=False).trace([1, -2, 3.0], rx, FC))
    assert {0, 1, 3} <= set(paths[0].kind[paths[0].valid])
    for p in paths[1:]:
        assert np.allclose(p.a, paths[0].a, atol=2e-4 * np.abs(paths[0].a).max())


def test_mirrored_directions_share_a_solution():
    w = WallSurface(_brick(4.0 - 0.1j))
    assert w._mirror == (True, True) and not fw.stud_wall().mirrored(0)
    u = np.array([-0.5, -0.3, -np.sqrt(1 - 0.34)])
    direct = w.cell.solve(FC, np.degrees(np.arccos(-u[2])), np.degrees(np.arctan2(u[1], u[0])), per_wave=2.2)
    for order in ((0, 0), (1, 0)):
        assert np.allclose(w._tensor(FC, u, order, "reflected"), direct.tangential(order, "reflected"), atol=1e-9)


def test_extra_directions():
    a, b, g = np.array([0.3, -1.0, 4.0]), np.array([[2.0, 1.0, 3.0], [-5.0, 0.5, -2.0]]), np.array([0.7, -0.2])
    r, ok = _stationary(a, b, g)
    assert ok.all()
    for q, e in zip(r, b):                                                    # Snell's law with the wave vector of the grating
        t1 = (q - a[:2]) / np.linalg.norm(np.r_[q - a[:2], a[2]])
        t2 = (e[:2] - q) / np.linalg.norm(np.r_[e[:2] - q, e[2]])
        assert np.allclose(t2, t1 + g, atol=1e-7)
    mat = fw.wall_material("bricks", _brick(4.0 - 0.1j), base="itu-brick", register=False, detail=0.6)
    s = pg.Scene()
    s.ground_plane = False
    s.add_mesh(np.array([[-9, 5, -5], [9, 5, -5], [9, 5, 9], [-9, 5, 9.0]]), np.array([[0, 1, 2], [0, 2, 3]]), material=mat)
    p = pg.RayTracer(s, wall_model="slab", refraction=True, max_depth=1, diffraction=False).trace([1, 0, 1.5], [[-3, 0, 1.5], [2, 9, 1.5]], FC)
    assert (p.kind[p.valid] == 8).sum() >= 4 and pg.raytrace.KIND_NAMES[8] == "grating"
    k = p.kind == 8
    hit = p.points[k][:, 0]
    assert np.allclose(hit[:, 1], 5.0)
    sin_out = -p.doa[k][:, 0] - p.dod[k][:, 0]                                 # change of the direction cosine: multiples of lambda / period
    n = sin_out / (pg.wavelength(FC) / 0.12)
    assert np.allclose(n, np.round(n), atol=1e-6)


def test_roofs_turn_with_the_house():
    mat = fw.wall_material("bricks", _brick(4.0 - 0.1j), base="itu-brick", register=False, detail=0.6)
    levels = []
    for turn in (0.0, 0.7, 2.5):
        A = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        s = pg.Scene()
        s.add_building(np.array([(-6, -4), (6, -4), (6, 4), (-6, 4)]) @ A, 5.0, material=mat)
        rt = pg.RayTracer(s, wall_model="slab", refraction=True, max_depth=1, diffraction=False)
        tx, rx = np.array([-5.0, -9.0, 25.0]), np.array([[1.0, 1.5, 1.2], [8.0, 12.0, 30.0]])      # in the house and over its roof
        p = rt.trace(np.r_[tx[:2] @ A, tx[2]], np.c_[rx[:, :2] @ A, rx[:, 2]], FC)
        assert (p.kind[p.valid] == 8).any()                           # extra directions of the roof
        levels.append(np.sum(np.abs(p.a) ** 2, axis=(1, 2, 3)))
    assert np.allclose(levels[1:], levels[0], rtol=1e-6, atol=0)


def test_array_element():
    lam = pg.wavelength(FC)
    a, h = 0.5 * lam, 0.03 * lam
    c = fw.Cell((a, a), h, 2.2, backing="metal").sheet((0.17 * a, 0.83 * a), (0.17 * a, 0.83 * a), h).port((0.67 * a, 0.5 * a), (0, h), 0.03 * a)
    s = c.solve(FC, 30, 0, order=2, grade=0)
    z = s.impedance()
    e = s.element_field(0, 50.0)
    gamma = (z - 50) / (z + 50)
    assert z.real > 0
    # realised gain of an element in a lossless infinite array: 4 pi A / lambda^2 cos(theta) (1 - |reflection|^2)
    assert np.isclose(np.sum(np.abs(e) ** 2), 4 * np.pi * a * a / lam ** 2 * np.cos(np.radians(30)) * (1 - abs(gamma) ** 2), rtol=1e-6)
    p = c.element_pattern(FC, res_deg=45.0, grade=0, order=1, per_wave=6)
    low, high = (c.solve(FC, 40, q, order=2, grade=0) for q in (-30, 30))      # below and above are mirror images
    at = lambda s, q: s.element_field() * np.exp(-1j * s.k0 * np.sin(np.radians(40)) * np.sin(np.radians(q)) * a / 2)      # noqa: E731
    assert np.allclose(at(low, -30), at(high, 30) * [1, -1, 1], atol=1e-6)
    g = np.abs(p.e_theta[0]) ** 2 + np.abs(p.e_phi[0]) ** 2
    front, behind = np.abs(np.degrees(p.azimuth)) < 80, np.abs(np.degrees(p.azimuth)) > 100
    assert g[:, front].max() > 0 and np.all(g[:, behind] == 0)
    assert abs(p.e_phi[0, 2, 4]) > 10 * abs(p.e_theta[0, 2, 4])                # fed along x: horizontal polarisation straight ahead


def test_field_inside_a_wall():
    """The loss density of the computed field adds up to the lost power, and the field has no step at the faces."""
    c = fw.hollow_blocks(length=0.2, thickness=0.1, web=0.02)
    s = c.solve(FC, 30, order=2)
    lines, (q, w) = s.system.lines, np.polynomial.legendre.leggauss(4)
    (x, wx), (z, wz) = (((a[:-1, None] + np.diff(a)[:, None] * 0.5 * (1 + q)).ravel(), (np.diff(a)[:, None] * 0.5 * w).ravel())
                        for a in (lines[0], lines[2]))
    X, Z = (v.ravel() for v in np.meshgrid(x, z, indexing="ij"))
    E = s.field(np.c_[X, np.full(X.size, 0.4), Z])
    eps = s.system._eps_map()[0][:, 0]
    loss = -eps[np.searchsorted(lines[0], X) - 1, np.searchsorted(lines[2], Z) - 1].imag
    lost = np.einsum("p,p,pcr->r", np.outer(wx, wz).ravel(), loss, np.abs(E) ** 2)          # times eps0 w / 2
    assert np.allclose(lost * s.k0 / (np.cos(np.radians(30)) * c.period[0]), s.absorbed(), rtol=1e-6)
    x = np.linspace(-0.3, 0.3, 25)                                            # several periods: the phase goes on
    for face, side in ((0.0, -1), (0.1, 1)):
        a, b = (s.field(np.c_[x, 0 * x, np.full(25, face + side * d)])[:, :2] for d in (1e-9, -1e-9))
        assert np.abs(a - b).max() < 0.05
    pw = fw.Cell((0.05, None), 0.02, 1.0).solve(FC, 40, order=3)              # nothing there: a plane wave
    r = np.random.default_rng(1).uniform(-0.05, 0.07, (30, 3))
    k = pw.k0 * np.array([np.sin(np.radians(40)), 0, -np.cos(np.radians(40))])
    e = pw.field(r)[:, :, 0]
    assert np.allclose(np.abs(e[:, 1]), 1, atol=2e-3) and np.allclose(e[:, 1] / e[0, 1], np.exp(-1j * (r - r[0]) @ k), atol=5e-3)
