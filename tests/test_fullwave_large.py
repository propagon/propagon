"""Large bodies (7.3): edge corrections, installed antennas, creeping waves."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
from propagon import fullwave as fw
from propagon.fullwave import edges

FC = pg.SPEED_OF_LIGHT          # a wavelength of one metre


def _wedge(N):
    a = N * np.pi
    x = np.array([[1.0, 0, 0], [np.cos(a), np.sin(a), 0]])
    n = np.array([[0, 1.0, 0], [np.sin(a), -np.cos(a), 0]])
    return edges.Wedges(np.array([[0, 0, -0.5]]), np.array([[0, 0, 0.5]]), x[None], n[None], np.array([N]), np.array([True]))


@pytest.mark.parametrize("N", [1.2, 1.5, 2.0])
def test_edge_currents_are_ufimtsevs_on_the_cone(N):
    w = _wedge(N)
    for p0 in np.radians([20, 70, 130, 200]):
        for p in np.radians([10, 60, 115, 170, 210]):
            ki, ks = -np.array([np.cos(p0), np.sin(p0), 0]), np.array([np.cos(p), np.sin(p), 0])
            D = edges.edge_currents(w, ki[None, None], ks[None, None])[0, 0]
            f, g = edges.fringe_2d(p, p0, N)
            assert D[2, 2] == pytest.approx(2 * f, abs=1e-8)
            assert np.cross(ks, [0, 0, 1.0]) @ D @ np.cross([0, 0, 1.0], ki) == pytest.approx(-2 * g, abs=1e-8)


def test_wedges_of_a_box_and_a_sheet():
    b = fw.box((1.0, 0.6, 0.3), 0.2)
    w = edges.wedges((b.vertices, b.faces[:, [0, 2, 1]]))                      # any orientation of a closed mesh
    assert w.solid.all() and np.allclose(w.N, 1.5) and w.length.sum() == pytest.approx(4 * 1.9)
    assert np.all(np.einsum("ei,ei->e", w.outwards, 0.5 * (w.a + w.b)) > 0)
    p = fw.plate(1.0, 0.5, 0.2)
    w = edges.wedges((p.vertices, p.faces))
    assert not w.solid.any() and np.allclose(w.N, 2) and w.length.sum() == pytest.approx(3.0)
    assert len(w.split(0.01)) == pytest.approx(300, abs=30)


def test_edges_correct_physical_optics():
    # bistatic field of a box and of a plate against the exact solution
    lam = 1.0
    ki = np.array([[-0.8, 0.1, -0.6]])
    t = np.radians(np.arange(0, 360, 12.0))
    ks = np.c_[np.sin(t) * np.cos(0.4), np.sin(t) * np.sin(0.4), np.cos(t)]
    for fine, coarse, limit in ((fw.box((1.4, 1.1, 0.8), lam / 7), fw.box((1.4, 1.1, 0.8), 9), 0.8),
                                (fw.plate(1.8, 1.5, lam / 7), fw.plate(1.8, 1.5, 9), 0.5)):
        X = fw.Model(fine).solve(FC, ki).scattering(ks)[0]
        mesh = coarse.vertices, coarse.faces
        far = np.repeat(ki, len(ks), 0)
        S = pg.radar.rcs(mesh, FC, far, ks, reference=np.zeros(3), edges=True)
        po = S - fw.edge_fields(edges.wedges(mesh), FC, far, ks)
        assert np.linalg.norm(S - X) < limit * np.linalg.norm(po - X)
        # points far away give the same as directions
        r = 3e4
        near = pg.radar.rcs(mesh, FC, source=-r * far / np.linalg.norm(ki), observer=r * ks, reference=np.zeros(3), edges=True)
        assert np.abs(near - S).max() < 2e-3 * np.abs(S).max()


def test_echo_of_a_large_plate_has_the_sign_of_a_reflection():
    v, f = pg.mesh.subdivide(np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]), 0.2)
    p = np.array([[0.01, 0.0, 8.0]])
    S = pg.radar.rcs((v, f), 3e9, source=p, observer=p, reference=np.zeros(3), edges=True)[0]
    assert np.allclose(S, -np.sqrt(4 * np.pi) * 8.0 / 2 * np.eye(2), atol=0.12 * np.sqrt(4 * np.pi) * 4)


# --------------------------------------------------------------------------- #
# antennas on platforms
# --------------------------------------------------------------------------- #

def test_mount_connects_an_antenna_to_a_curved_mesh():
    body = fw.cylinder(0.4, 1.6, 0.2)
    turned = fw.Body(body.vertices[:, [2, 0, 1]], body.faces)                       # lies along x
    mesh, foot = fw.mount(turned, (0.13, 0.05, 0.6), width=0.02)
    assert abs(foot.normal[2]) > 0.95 and abs(foot.normal @ foot.across) < 1e-12
    rod, port = fw.monopole(0.24, width=0.02, base=foot.base, axis=foot.normal, across=foot.across, segments=5)
    m = fw.Model([mesh, rod], port)
    assert m.metal.solid.sum() == len(mesh.faces)                                  # still closed
    assert np.sum(np.unique(m.metal.edge, axis=0, return_counts=True)[1] > 1) == 1  # joined along one edge
    v = np.einsum("ti,ti->", mesh.triangles()[:, 0], np.cross(mesh.triangles()[:, 1], mesh.triangles()[:, 2])) / 6
    w = np.einsum("ti,ti->", turned.triangles()[:, 0], np.cross(turned.triangles()[:, 1], turned.triangles()[:, 2])) / 6
    assert w > 0 and 0.97 * w < v <= w                                             # the new points lie on the old faces
    with pytest.raises(ValueError):
        fw.mount(turned, (0.8, 0, 0.4), width=0.02)                                # on the rim


def test_ready_made_platforms():
    c = fw.car_body(0.3)
    lo, hi = c.vertices.min(0), c.vertices.max(0)
    assert np.allclose(hi - lo, [4.5, 1.8, 1.2]) and edges.closed_outwards((c.vertices, c.faces)) is not None
    m = fw.Model(fw.aircraft(2.0, 0.12))
    assert 0.3 < m.metal.solid.mean() < 0.9 and np.ptp(m.metal.v[:, 1]) == pytest.approx(2.0, rel=0.02)


def test_antenna_under_a_round_hull():
    fuselage = fw.aircraft(6.0, 0.1)[0]
    hull, foot = fw.mount(fuselage, (0.5, 0, -5), width=0.03)                      # across a ridge of the mesh
    assert foot.normal[2] < -0.99
    rod, port = fw.monopole(0.36, width=0.03, base=foot.base, axis=foot.normal, across=foot.across, segments=6)
    m = fw.Model([hull, rod], port)
    z = m.solve(0.62 * FC, method="direct").impedance()
    assert 25 < z.real < 60 and abs(z.imag) < 40


def test_facets_of_a_round_body_are_not_edges():
    ball = fw.sphere(1.5, 0.3)
    a = np.radians(np.arange(0, 181, 10.0))
    ks = np.c_[np.sin(a), 0 * a, np.cos(a)]
    S = pg.radar.rcs((ball.vertices, ball.faces), FC, np.broadcast_to([0, 0, 1.0], ks.shape), ks, edges=True, reference=(0, 0, 0))
    d = 10 * np.log10(np.abs(S[:, 1, 1]) ** 2 / fw.mie.sphere_rcs(1.5, FC, a, None, "H"))
    assert np.abs(d).mean() < 1.0                                                  # 2.7 dB with an edge between all facets
    hull = fw.aircraft(12.0, 0.25)[:1]
    alone = fw.Model(*fw.monopole(0.24, width=0.02, segments=4), ground=True).solve(FC)
    inst = fw.Installed(alone, hull, position=(0.5, 0, 0.72), gain="gain")
    assert inst.w is None
    down = np.radians([85.0, 80, 75])                                              # no false gain along the hull
    assert 10 * np.log10(np.sum(np.abs(inst.far_field(down, 0.0)[..., 0]) ** 2, -1)).max() < 7


@pytest.mark.parametrize("kind", ["sparse", "blocks"])
def test_solver_on_a_thin_sheet(kind):
    pytest.importorskip("scipy")
    from propagon.fullwave.fast import gmres
    m = fw.Model(fw.plate(3.0, 1.0, 0.1))
    f = m.factor(FC, method="fast")
    b = m.tested(fw.mom.plane_wave(2 * np.pi, np.array([0.6, 0, -0.8]), np.array([0.8, 0, 0.6])))
    x, n = gmres(f.A, b, f.A.preconditioner(kind), 1e-3)
    ref = m.factor(FC, method="direct").solve(b)
    assert n < 40 and np.linalg.norm(x - ref) < 0.03 * np.linalg.norm(ref)


def test_a_large_body_without_scipy_says_what_is_missing(monkeypatch):
    for name in ("scipy", "scipy.sparse"):
        monkeypatch.setitem(sys.modules, name, None)                               # as if it were not installed
    m = fw.Model(fw.car_body(0.14))
    assert m.n_unknowns > 12000
    for call in (lambda: m.solve(FC, [[1.0, 0, 0]]), lambda: m.factor(FC), lambda: m.solve(FC, [[1.0, 0, 0]], method="fast")):
        with pytest.raises(ImportError, match=r"SciPy: pip install propagon\[fast\]"):
            call()
    with pytest.raises(MemoryError, match="use method='fast'"):
        m.solve(FC, [[1.0, 0, 0]], method="direct")
    extra = re.search(r"^fast = \[(.*)\]$", (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert "numba" in extra[1] and "scipy" in extra[1]


def test_iterative_solver_says_when_it_stops_early():
    pytest.importorskip("scipy")
    from propagon.fullwave.fast import gmres
    rng = np.random.default_rng(1)
    A = np.eye(60) + 0.4 * rng.normal(size=(60, 60)) / np.sqrt(60)
    b = rng.normal(size=60)
    x, n = gmres(A, b, tol=1e-8)
    assert n < 60 and np.allclose(A @ x, b, atol=1e-6)
    with pytest.warns(RuntimeWarning, match="stopped after 4 steps"):
        gmres(A, b, tol=1e-8, max_steps=4)


def test_installed_antenna_by_physical_optics():
    size, at = (2.0, 1.5, 0.5), (0.3, 0.1, 0.25)
    rod = dict(height=0.24, width=0.02, segments=5)
    alone = fw.Model(*fw.monopole(**rod), ground=True).solve(FC)
    mesh, foot = fw.mount(fw.box(size, 0.16), at, width=0.02)
    s = fw.Model([mesh, fw.monopole(base=foot.base, across=foot.across, **rod)[0]],
                 fw.monopole(base=foot.base, across=foot.across, **rod)[1]).solve(FC, method="direct")
    V = s.z_matrix()
    scale = -1j * np.sqrt(4 * np.pi / (2 * fw.ETA0) / s.input_power(V))
    t = np.radians(np.arange(0, 360, 10.0))
    d = np.c_[np.sin(t) * np.cos(0.5), np.sin(t) * np.sin(0.5), np.cos(t)]
    X = s._far_cartesian(d, s._combined(V))[..., 0] * scale
    inst = fw.Installed(alone, fw.box(size, 9.0), position=at, gain="gain")
    ant, po, rim = inst.field(d, parts=True)[..., 0]
    err = [np.linalg.norm(F - X) / np.linalg.norm(X) for F in (ant, ant + po, ant + po + rim)]
    assert err[2] < 0.25 < 0.5 < err[0] and err[2] < 0.9 * err[1]
    # the same as an antenna of Propagon, phase referred to its place on the platform
    a = inst.pattern_array(res_deg=5)
    th, ph = np.radians([35.0, 80.0, 120.0]), np.radians([20.0, -60.0, 150.0])
    F = inst.far_field(th, ph)[..., 0] * np.exp(-1j * inst.k * fw.platforms.unit_vector(th, ph) @ np.array(at))[:, None]
    assert np.allclose(np.stack(a.field_local(th, ph), 1)[..., 0], F, atol=1e-9)
    # an antenna far from the platform keeps its own pattern where the platform is dark
    far = fw.Installed(pg.AntennaArray(), fw.box((0.5, 0.5, 0.5), 9), position=(0, 0, 200.0), fc=FC)
    assert np.linalg.norm(far.field(d[:4]), axis=1).max() == pytest.approx(1.0, abs=0.02)


def test_whole_installed_pattern_is_the_sum_over_the_faces():
    """The pattern of a large roof comes from a coarse grid of directions. It must be the
    same as the direct sum in every direction, with and without compiled code."""
    from propagon import rtcore
    lam = pg.wavelength(FC)
    inst = fw.Installed(pg.AntennaArray(), fw.box((9 * lam, 6 * lam, 0.5 * lam), 9), position=(0.8 * lam, 0, 0.6 * lam), fc=FC)
    a = inst.pattern_array()
    i, j = np.random.default_rng(1).integers(0, [[len(a.elevation)], [len(a.azimuth)]], (2, 60))
    F = inst.far_field(np.pi / 2 - a.elevation[i], a.azimuth[j])[..., 0]
    d = fw.platforms.unit_vector(np.pi / 2 - a.elevation[i], a.azimuth[j])
    F = F * np.exp(-1j * inst.k * d @ inst.source.at[0])[:, None]
    got = np.stack([np.squeeze(a.e_theta)[i, j], np.squeeze(a.e_phi)[i, j]], 1)
    assert np.abs(got - F).max() < 1e-4 * np.abs(F).max()
    with_kernels = inst.field(d)
    old, rtcore.USE_KERNELS = rtcore.USE_KERNELS, False
    try:
        assert np.allclose(with_kernels, inst.field(d), atol=1e-9)
    finally:
        rtcore.USE_KERNELS = old


# --------------------------------------------------------------------------- #
# round pillars
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("eps", [None, 40 - 15j])
def test_creeping_waves_match_the_exact_cylinder(eps):
    pytest.importorskip("scipy")
    mat = "itu-metal" if eps is None else pg.materials.Material("skin", eps.real, 0, -eps.imag * 2 * np.pi * FC * 8.8541878128e-12, 0)
    p = fw.Pillar((0, 0), 1.0, 3.0, material=mat)
    phi = np.radians(np.arange(3, 181, 6.0))
    src, obs = np.array([-10.0, 0, 1.5]), np.c_[5 * np.cos(np.pi - phi), 5 * np.sin(np.pi - phi), np.full(len(phi), 1.5)]
    waves, lit = fw.pillar_field(p, src, obs, FC)
    R, k = np.linalg.norm(obs - src, axis=1), 2 * np.pi
    for j, pol in enumerate(("soft", "hard")):
        u = lit + sum(np.where(w["ok"], w["f"][:, j] * np.sqrt(R / w["length"]) * np.exp(-1j * k * (w["length"] - R)), 0) for w in waves)
        x = fw.cylinder_field(1.0, src[:2], obs[:, :2], 1.0, pol, eps)
        assert np.abs(u - x).max() < 0.05
        assert np.abs(20 * np.log10(np.abs(u[~lit] / x[~lit]))).max() < 0.5


def test_fock_integral_limits():
    # deep in the light the reflection is that of a flat surface
    x = np.array([-6.0, -7.0])
    for q, r in ((np.inf, -1.0), (0.0, 1.0)):
        R = -np.sqrt(-4 / x + 0j) * np.exp(-1j * x ** 3 / 12) * (fw.fock_integral(x, q) - np.exp(-0.25j * np.pi) / (2 * np.sqrt(np.pi) * x))
        assert np.allclose(R, r, atol=0.02)
    # deep in the shadow it decays like the first creeping mode
    P = np.abs(fw.fock_integral(np.array([5.0, 6.0]), np.inf) - np.exp(-0.25j * np.pi) / (2 * np.sqrt(np.pi) * np.array([5.0, 6.0])))
    assert np.log(P[0] / P[1]) == pytest.approx(2.33811 * np.sqrt(3) / 2, rel=0.01)


def test_pillar_in_a_traced_scene():
    pytest.importorskip("scipy")
    fc, a = 3e9, 0.4
    lam = pg.wavelength(fc)
    sc = pg.Scene(ground_material="itu-metal")
    p = sc.add_pillar("mast", (0, 0), a, height=40, velocity=(3.0, 1.0, 0))
    rt = pg.RayTracer(sc, max_depth=1, diffraction=False)
    tx, y = np.array([-20.0, 0, 2.0]), np.linspace(-2.5, 2.5, 21)
    rx = np.c_[0 * y + 12, y, 0 * y + 1.5]
    P = rt.trace(tx, rx, fc)
    k = 2 * np.pi / lam
    tot = np.einsum("npij,np->nij", P.a, np.where(P.valid, np.exp(-2j * np.pi * fc * P.delay), 0)) * 4 * np.pi / lam
    for q, pol in enumerate(("soft", "hard")):
        x = 0
        for s, g in ((tx, 1.0), (tx * [1, 1, -1], 1.0 - 2 * q)):                    # the ground doubles vertical fields
            R = np.linalg.norm(rx - s, axis=1)
            sina = np.linalg.norm((rx - s)[:, :2], axis=1).mean() / R.mean()
            x = x + g * fw.cylinder_field(a, tx[:2], rx[:, :2], lam / sina, pol) * np.exp(-1j * k * R) / R
        assert np.linalg.norm(tot[:, q, q] * (1 - 2 * q) - x) < 0.01 * np.linalg.norm(x)
    mid = 10
    kinds = P.kind[mid][P.valid[mid]]
    assert set(kinds) == {9} and len(kinds) == 4                                    # each side, with and without the ground
    # Doppler shift from the motion of the pillar
    dt = 1e-5
    before = P.delay[mid][P.valid[mid]]
    p.step(dt)
    after = rt.trace(tx, rx[mid:mid + 1], fc)
    assert np.allclose(-(after.delay[0][after.valid[0]] - before) * fc / dt, P.doppler[mid][P.valid[mid]], rtol=0.02, atol=0.05)
    sc.remove("mast")
    assert set(rt.trace(tx, rx, fc).kind.ravel()) <= {-1, 0, 1}


def test_a_wall_reflection_goes_around_a_pillar():
    sc = pg.Scene(ground_material="concrete")
    sc.ground_plane = False
    sc.add_mesh([[-20, 8, -5], [20, 8, -5], [20, 8, 15], [-20, 8, 15]], [[0, 1, 2], [0, 2, 3]], material="itu-metal")
    rt = pg.RayTracer(sc, max_depth=1, diffraction=False)
    tx, rx = np.array([-10.0, 0, 2]), np.array([[10.0, 0, 2]])
    free = rt.trace(tx, rx, 5e9)
    sc.add_pillar("column", (5.0, 4.05), 0.3, height=10, base=-2)                   # on the way from the wall to the receiver
    P = rt.trace(tx, rx, 5e9)
    v = P.valid[0]
    bent = np.nonzero(v & (P.kind[0] == 9) & (P.order[0] == 3))[0]
    assert len(bent) == 2 and free.valid[0].sum() == 2
    assert np.all(P.delay[0, bent] > free.delay[0, 1]) and np.all(np.abs(P.a[0, bent, 0, 0]) < 0.6 * np.abs(free.a[0, 1, 0, 0]))
    assert np.sum(v & (P.kind[0] == 0)) == 1
