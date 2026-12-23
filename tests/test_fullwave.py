"""Full-wave solver (7.1): exact spheres, energy, reciprocity, joins to the ray tracer."""
import numpy as np
import pytest

import propagon as pg
from propagon import fullwave as fw
from propagon import rtcore

FC = pg.SPEED_OF_LIGHT          # a wavelength of one metre


def _plane_cuts(sol, angle):
    e = np.c_[np.sin(angle), 0 * angle, np.cos(angle)]
    h = np.c_[0 * angle, np.sin(angle), np.cos(angle)]
    return 4 * np.pi * np.array([np.sum(np.abs(sol._far_cartesian(d, sol.x)[..., 0]) ** 2, 1) for d in (e, h)])


@pytest.mark.parametrize("eps, formulation, tol", [(None, "efie", 0.01), (None, "cfie", 0.02), (4 - 1j, "auto", 0.005)])
def test_sphere_matches_mie_series(eps, formulation, tol):
    m = fw.Model(fw.sphere(0.3, 0.2, material=eps))
    s = m.solve(FC, [[0, 0, 1.0]], polarization=[[1.0, 0, 0]], formulation=formulation)
    ang = np.radians([0.0, 30, 60, 90, 120, 150, 180])
    ref = np.array([fw.mie.sphere_rcs(0.3, FC, ang, eps, p) for p in "EH"])
    assert np.abs(np.sqrt(_plane_cuts(s, ang)) - np.sqrt(ref)).max() < tol * np.sqrt(ref.max())


def test_mie_series_limits():
    # Rayleigh: metal sphere backscatter 9 (k a)^4 pi a^2; optical limit pi a^2
    a = 0.005
    k = 2 * np.pi
    assert fw.mie.sphere_rcs(a, FC) == pytest.approx(9 * (k * a) ** 4 * np.pi * a ** 2, rel=0.01)
    r = np.linspace(9, 11, 101)
    assert np.mean([fw.mie.sphere_rcs(x, FC) / (np.pi * x ** 2) for x in r]) == pytest.approx(1.0, abs=0.02)
    # dielectric Rayleigh sphere: |(eps - 1) / (eps + 2)|^2 16 pi k^4 a^6 ... sigma = 4 pi k^4 a^6 |K|^2
    K = (3 - 0.5j - 1) / (3 - 0.5j + 2)
    assert fw.mie.sphere_rcs(a, FC, eps_r=3 - 0.5j) == pytest.approx(4 * np.pi * k ** 4 * a ** 6 * abs(K) ** 2, rel=0.01)


def test_compiled_and_array_filling_agree():
    if not fw.kernels.HAVE_NUMBA:
        pytest.skip("numba is not installed")
    d, p = fw.dipole(0.4, 0.004, segments=6, center=(0, 0.3, 0.5))
    m = fw.Model([d, fw.box((0.2, 0.15, 0.2), 0.12, center=(0, 0, 0.5), material=3 - 1j)], p, ground=True)
    c = fw.Model(fw.sphere(0.2, 0.2))
    old = rtcore.USE_KERNELS
    try:
        rtcore.USE_KERNELS = True
        fast = m.matrix(FC), c.matrix(FC, "cfie")
        rtcore.USE_KERNELS = False
        slow = m.matrix(FC), c.matrix(FC, "cfie")
    finally:
        rtcore.USE_KERNELS = old
    for x, y in zip(fast, slow):
        assert np.abs(x - y).max() < 1e-12 * np.abs(y).max()


def test_half_wave_dipole():
    b, p = fw.dipole(0.47, 0.002, segments=40)
    s = fw.Model(b, p).solve(FC)
    # NEC-2 with 41 segments: 72.6 + 1.8j ohm, 2.14 dBi (tools/check_fullwave.py wires)
    assert abs(s.impedance() - (72.6 + 1.8j)) < 8
    a = s.pattern_array("gain", res_deg=3)
    assert a.gain_dbi()[0] == pytest.approx(2.14, abs=0.03)
    assert a.directivity_dbi()[0] == pytest.approx(a.gain_dbi()[0], abs=0.02)
    assert s.efficiency()[0] == pytest.approx(1.0, abs=1e-3)
    ft, fp = a.field_local(np.pi / 2, 0.3)
    assert abs(np.angle(ft[0])) < 0.2 and abs(fp[0]) < 1e-3 * abs(ft[0])
    g = np.abs(s.s_matrix(73.0)[0, 0])
    r = s.pattern_array("realized", z0=73.0, res_deg=3)
    assert r.gain_dbi()[0] == pytest.approx(a.gain_dbi()[0] + 10 * np.log10(1 - g ** 2), abs=0.02)


def test_monopole_on_ground_is_half_a_dipole():
    d = fw.Model(*fw.dipole(0.47, 0.002, segments=20)).solve(FC)
    m = fw.Model(*fw.monopole(0.235, 0.002, segments=10), ground=True).solve(FC)
    assert m.impedance() == pytest.approx(d.impedance() / 2, rel=0.02)
    g = m.pattern_array("gain", res_deg=3)
    assert g.gain_dbi()[0] == pytest.approx(d.pattern_array("gain", res_deg=3).gain_dbi()[0] + 3.01, abs=0.05)
    assert np.abs(g.field_local(np.radians(100.0), 0.0)[0]).max() == 0          # nothing below the plane


def test_monopole_on_a_plate():
    w = 0.02
    foot = dict(through_x=(-w / 2, w / 2), through_y=(0.0,))
    b, p = fw.monopole(0.23, width=w, segments=8)
    s = fw.Model([fw.plate(1.0, 1.0, 0.12, **foot), b], p).solve(FC)
    assert 20 < s.impedance().real < 60
    assert s.efficiency()[0] == pytest.approx(1.0, abs=5e-3)      # junction of three sheets keeps the power balance


def test_two_ports_are_reciprocal():
    (a, pa), (b, pb) = fw.dipole(0.46, 0.002, segments=12), fw.dipole(0.40, 0.002, segments=12, center=(0.3, 0, 0.1))
    s = fw.Model([a, b], [pa, pb]).solve(FC)
    S = s.s_matrix()
    assert S[0, 1] == pytest.approx(S[1, 0], rel=1e-3)
    assert np.all(np.linalg.svd(S)[1] <= 1.0)
    P = s.pattern_array("realized", res_deg=5)
    assert P.n_elements == 2
    # what one matched port radiates plus what the two ports take back is the available power
    w = P._solid_weights()
    rad = (np.abs(P.e_theta) ** 2 + np.abs(P.e_phi) ** 2) * w
    np.testing.assert_allclose(rad.sum((1, 2)) / (4 * np.pi), 1 - np.sum(np.abs(S) ** 2, 0), atol=0.01)


def test_loss_in_a_dielectric_body():
    d, p = fw.dipole(0.46, 0.002, segments=12)
    head = fw.sphere(0.09, 0.06, center=(0.16, 0, 0), material=20 - 8j)
    s = fw.Model([d, head], p).solve(FC)
    assert 0.5 < s.efficiency()[0] < 0.95
    # the power that flows into a sphere around the body is the power that is not radiated
    u, w = np.polynomial.legendre.leggauss(10)
    t, q = np.meshgrid(np.arccos(u), np.arange(20) * np.pi / 10, indexing="ij")
    n = pg.geometry.unit_vector(t.ravel(), q.ravel())
    E, H = s.fields(np.array([0.16, 0, 0]) + 0.13 * n)
    flux = 0.5 * np.real(np.einsum("nc,nc->n", np.cross(E[:, :, 0], np.conj(H[:, :, 0])), n))
    absorbed = -np.sum(flux * np.repeat(w, 20)) * np.pi / 10 * 0.13 ** 2
    assert absorbed == pytest.approx(s.input_power()[0] - s.radiated_power()[0], rel=0.05)


def test_fields_close_to_a_dipole():
    b, p = fw.dipole(0.47, 0.002, segments=12)
    s = fw.Model(b, p).solve(FC)
    E, H = s.fields([[300.0, 0, 0]])
    F = s.far_field(np.pi / 2, 0.0)
    assert E[0, 2, 0] == pytest.approx(-F[0, 0] * np.exp(-2j * np.pi * 300) / 300, rel=2e-3)
    assert abs(E[0, 2, 0] / H[0, 1, 0]) == pytest.approx(fw.ETA0, rel=2e-3)
    # Maxwell: curl E = -j w mu H, by differences, 5 cm from the wire
    r0, h = np.array([0.05, 0.02, 0.1]), 1e-4
    pts = np.array([r0 + s_ * h * np.eye(3)[i] for i in range(3) for s_ in (1, -1)])
    e = s.fields(pts)[0][:, :, 0]
    d = (e[::2] - e[1::2]) / (2 * h)                                             # d[i, c] = dE_c / dx_i
    curl = np.array([d[1, 2] - d[2, 1], d[2, 0] - d[0, 2], d[0, 1] - d[1, 0]])
    H0 = s.fields([r0])[1][0, :, 0]
    np.testing.assert_allclose(curl, -2j * np.pi * fw.ETA0 * H0, atol=0.01 * np.abs(curl).max())


def test_object_scattering_matrix():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(6, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ki, ks = d[:3], d[3:]
    for mat in (None, 3 - 1j):
        body = fw.box((0.3, 0.2, 0.25), 0.13, material=mat)
        o = fw.FullWaveObject(body, FC, position=(3, 1, 2), orientation=(40, 10, 5))
        S = o.smatrix(ki, ks)
        turned = fw.Model(body.moved((3, 1, 2), o.rotation)).solve(FC, ki)
        for i in range(3):
            np.testing.assert_allclose(S[i], turned.scattering(ks[i], reference=o.centre)[i, 0], atol=2e-4)
        # reciprocity: S(-ks, -ki) is the transpose, up to the sign of phi for reversed directions
        B = o.smatrix(-ks, -ki)
        np.testing.assert_allclose(np.abs(B), np.abs(np.swapaxes(S, 1, 2)), atol=5e-3 * np.abs(S).max())
        # near waves from far away are plane waves
        c = o.centre
        np.testing.assert_allclose(o.smatrix(ki, ks, c - 1e4 * ki, c + 1e4 * ks), S, atol=1e-3 * np.abs(S).max())


def test_optical_theorem():
    # power taken from the wave by a lossless body = power it scatters
    o = fw.FullWaveObject(fw.box((0.4, 0.3, 0.2), 0.12), FC)
    ki = np.array([[0.6, 0.0, 0.8]])
    fwd = o.smatrix(ki, ki)[0, 0, 0]
    ext = np.sqrt(4 * np.pi) / (2 * np.pi) * np.imag(fwd)
    u, w = np.polynomial.legendre.leggauss(10)
    ph = np.arange(20) * np.pi / 10
    t, p = np.meshgrid(np.arccos(u), ph, indexing="ij")
    d = pg.geometry.unit_vector(t.ravel(), p.ravel())
    S = o.smatrix(np.broadcast_to(ki, d.shape), d)
    scat = np.sum(np.repeat(w, 20) * (np.pi / 10) * np.sum(np.abs(S[:, :, 0]) ** 2, 1)) / (4 * np.pi)
    assert abs(ext) == pytest.approx(scat, rel=0.03)


def _empty():
    s = pg.Scene()
    s.ground_plane = False
    return s


def test_object_in_the_ray_tracer_against_one_solution():
    # a metal box between a dipole and receivers: shadow, edges and near field
    fc = 3e9
    lam = pg.wavelength(fc)
    box = fw.box((0.06, 0.1, 0.12), 0.024)
    b, p = fw.dipole(0.47 * lam, 0.002 * lam, segments=8)
    tx, y = np.array([-0.5, 0, 0]), np.linspace(-0.4, 0.4, 9)
    rx = np.c_[np.full(9, 0.5), y, np.full(9, 0.02)]
    exact = fw.Model([b.moved(tx), box], p.moved(tx)).solve(fc).fields(rx)[0][:, 2, 0]
    alone = fw.Model(b.moved(tx), p.moved(tx)).solve(fc).fields(rx)[0][:, 2, 0]
    rt = pg.RayTracer(_empty(), max_depth=1)
    o = fw.FullWaveObject(box, fc, name="box")
    paths = fw.trace_with_objects(rt, tx, rx, o, fc)
    assert paths.valid.sum(1).tolist() == [2] * 9 and paths.info["objects"] == ["box"]
    assert set(paths.kind.ravel()) == {0, fw.KIND_OBJECT}
    ant = fw.Model(b, p).solve(fc).pattern_array("gain")
    h = np.array([c.coeff[0, 0, 0].sum() for c in paths.to_channel(ant)])
    h0 = np.array([c.coeff[0, 0, 0].sum() for c in rt.trace(tx, rx, fc).to_channel(ant)])
    ratio, ref = h / h0, exact / alone                     # both relative to free space
    assert np.abs(ratio - ref).max() < 0.08
    assert np.abs(ref).min() < 0.65                         # and the box does cast a shadow
    assert paths.summary()["by_kind"]["object"] == 9


def test_full_wave_target_in_radar_echoes():
    fc = 3e9
    ball = fw.FullWaveObject(fw.sphere(0.05, 0.03), fc, position=(20.0, 0, 0), velocity=(-3.0, 0, 0), name="ball")
    rt = pg.RayTracer(_empty(), max_depth=1)
    e = pg.radar.radar_echoes(rt, [0, 0, 0], [[0, 0, 0]], ball, fc)
    lam = pg.wavelength(fc)
    sigma = fw.mie.sphere_rcs(0.05, fc)
    assert e.gain_db("V", "V")[0] == pytest.approx(10 * np.log10(lam ** 2 * sigma / ((4 * np.pi) ** 3 * 20 ** 4)), abs=0.3)
    assert e.doppler[0, 0] == pytest.approx(2 * 3 / lam, rel=1e-6)
    with pytest.raises(ValueError, match="was solved at 3 GHz"):
        pg.radar.radar_echoes(rt, [0, 0, 0], [[0, 0, 0]], ball, 5e9)


def test_shapes():
    x = fw.grid_lines(-1, 1, 0.2, through=(0.3, 0.32))
    assert x[0] == -1 and x[-1] == 1 and np.isclose(x, 0.3).any() and np.isclose(x, 0.32).any()
    assert np.diff(x).max() <= 0.2001 and np.diff(x).min() > 0.005
    for b, vol in ((fw.box((1, 2, 3), 0.5), 6.0), (fw.sphere(1, 0.4), 4 / 3 * np.pi),
                   (fw.cylinder(0.5, 2, 0.15), np.pi / 2), (fw.revolve([(0, 0), (1, 0), (0, 1)], 0.1), np.pi / 3)):
        f = fw.mom.orient(b.vertices, b.faces)
        assert f is not None, b.name
        T = b.vertices[f]
        assert np.einsum("ti,ti->", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6 == pytest.approx(vol, rel=0.05)
    a = fw.almond(1.0, 0.05)
    assert fw.mom.orient(a.vertices, a.faces) is not None
    np.testing.assert_allclose(np.ptp(a.vertices, axis=0), [1.0, 2 * 0.193333, 2 * 0.064444], rtol=0.02)
    r = fw.refine(pg.objects.box(2.0, 1.0, 0.5), 0.3)
    assert fw.Model(r).max_edge() <= 0.3 + 1e-9 and fw.mom.orient(r.vertices, r.faces) is not None


def test_errors():
    b, p = fw.dipole(0.47, 0.002, segments=8)
    with pytest.raises(ValueError, match="not an edge"):
        fw.Model(b, fw.Port([((0, 0, 1.0), (0, 0.1, 1.0))], (0, 0, 1)))
    with pytest.raises(ValueError, match="closed mesh"):
        fw.Model(fw.plate(1, 1, 0.3, material=3 - 0.1j))
    with pytest.raises(ValueError, match="negative imaginary"):
        fw.Model(fw.box((0.1, 0.1, 0.1), 0.1, material=3 + 0.1j)).solve(FC, [[0, 0, 1]])
    with pytest.raises(ValueError, match="give a port"):
        fw.Model(b).solve(FC)
    with pytest.raises(MemoryError, match="unknowns"):
        fw.Model(b, p).solve(FC, max_unknowns=3)


def _body_with_monopole():
    """Closed box with a strip that stands on its roof, and the port at the foot."""
    w = 0.02
    body = fw.box((0.6, 0.4, 0.2), 0.12, through_x=(-w / 2, w / 2), through_y=(0.0,))
    return fw.Model([body, *fw.monopole(0.24, width=w, segments=6, base=(0, 0, 0.1))[:1]],
                    fw.monopole(0.24, width=w, segments=6, base=(0, 0, 0.1))[1])


@pytest.mark.parametrize("compiled", [True, False])
def test_fast_method_agrees_with_the_full_matrix(compiled):
    pytest.importorskip("scipy")
    if compiled and not fw.kernels.HAVE_NUMBA:
        pytest.skip("numba is not installed")
    m = _body_with_monopole()
    full = m.solve(FC, formulation="mixed", alpha=0.6, method="direct")
    old = rtcore.USE_KERNELS
    try:
        rtcore.USE_KERNELS = compiled
        fast = m.solve(FC, method="fast", tol=1e-4)
    finally:
        rtcore.USE_KERNELS = old
    assert m.metal.solid.sum() == len(m.metal.f) - 12 and not m.metal.closed
    assert abs(fast.impedance() / full.impedance() - 1) < 3e-3
    ang = np.linspace(0, np.pi, 19)
    a, b = fast.far_field(ang, 0.4), full.far_field(ang, 0.4)
    assert np.abs(a - b).max() < 3e-3 * np.abs(b).max()
    # the electric-field equation alone gives the same antenna
    efie = m.solve(FC, formulation="efie", method="direct")
    assert abs(fast.impedance() / efie.impedance() - 1) < 0.03


def test_fast_method_radar_picture_and_ground_plane():
    pytest.importorskip("scipy")
    m = fw.Model(fw.sphere(0.3, 0.12))
    phi = np.radians(np.arange(0, 180, 15))
    ki = -np.c_[np.cos(phi), np.sin(phi), 0 * phi]
    fac = m.factor(FC, method="fast", tol=1e-4)
    a = m.solve(FC, ki, factor=fac).monostatic()
    b = m.solve(FC, ki, formulation="cfie", alpha=0.6, method="direct").monostatic()
    assert fac.steps < 25 and np.abs(a - b).max() < 3e-3 * np.abs(b).max()
    d, p = fw.dipole(0.47, 0.004, segments=16, center=(0, 0, 0.4))
    g = fw.Model([d, fw.plate(0.3, 0.3, 0.1, z=0.1, center=(0.2, 0))], p, ground=True)
    a, b = (g.solve(FC, method=x, tol=1e-5) for x in ("fast", "direct"))
    assert abs(a.impedance() / b.impedance() - 1) < 2e-3
    with pytest.raises(ValueError, match="conductors"):
        fw.Model(fw.sphere(0.1, 0.1, material=3 - 1j)).solve(FC, [[0, 0, 1.0]], method="fast")
