"""Ray tracer: analytic checks (free space, two-ray ground, Fresnel wall reflection,
UTD knife edge vs Kirchhoff-Fresnel), path structure, channels, backends."""
import numpy as np
import pytest

import propagon as pg
from propagon import raytrace as R
from propagon.geometry import SPEED_OF_LIGHT


def lam(fc):
    return SPEED_OF_LIGHT / fc


def test_transition_function_limits():
    X = np.array([1e-6, 1e-3, 1.0, 29.0, 31.0, 1e3])
    F = R.transition_function(X)
    small = np.sqrt(np.pi * X[:2]) * np.exp(0.25j * np.pi)
    assert np.allclose(F[:2], small, rtol=0.05)
    assert abs(F[-1] - 1) < 1e-3
    assert abs(F[3] - F[4]) < 2e-3                    # quadrature and asymptotic agree
    # |F(1)| = 0.84 at about 16 degrees (Kouyoumjian and Pathak 1974, Fig. 3)
    assert abs(F[2]) == pytest.approx(0.842, abs=0.005)
    assert np.rad2deg(np.angle(F[2])) == pytest.approx(16.0, abs=1.0)


def test_free_space_and_two_ray_ground():
    fc = 3.5e9
    sc = pg.Scene(origin=(0, 0), ground_material="medium-dry-ground")
    rt = R.RayTracer(sc, max_depth=1, diffraction=False)
    ht, hr = 25.0, 1.5
    d = np.array([20.0, 50, 100, 200, 400, 800])
    rx = np.c_[d, np.zeros_like(d), np.full_like(d, hr)]
    p = rt.trace([0, 0, ht], rx, fc)
    assert np.all(p.n_paths == 2)
    d1 = np.hypot(d, ht - hr)
    d2 = np.hypot(d, ht + hr)
    assert np.allclose(p.delay[:, 0], d1 / SPEED_OF_LIGHT) and np.allclose(p.delay[:, 1], d2 / SPEED_OF_LIGHT)
    g_los = p.path_gain()[:, 0]
    assert np.allclose(10 * np.log10(g_los), 20 * np.log10(lam(fc) / (4 * np.pi * d1)), atol=1e-9)
    # theta-polarised TX: the field lies in the plane of incidence (TM) for the ground bounce
    eps = sc.ground_material.permittivity(fc, warn=False)
    cos_i = (ht + hr) / d2
    _, tm = R.fresnel_coefficients(eps, cos_i)
    k = 2 * np.pi / lam(fc)
    # analytic two-ray field on the theta-theta entry: LOS gives +1; a TM bounce keeps the
    # theta component's sign convention of eq. (7.6-...)  - compare magnitudes of the sum
    e_ref = lam(fc) / (4 * np.pi) * (np.exp(-1j * k * d1) / d1 * np.cos(np.arctan2(ht - hr, d)) ** 0)
    g = p.gain_db(coherent=True)
    th_los = np.arctan2(ht - hr, d)
    th_gr = np.arctan2(ht + hr, d)
    # vertical dipole-like field (theta components) projected: exact for horizontal links, so use far points
    far = d >= 200
    two_ray = np.abs(np.exp(-1j * k * d1) / d1 + tm * np.exp(-1j * k * d2) / d2) * lam(fc) / (4 * np.pi)
    assert np.allclose(g[far], 20 * np.log10(two_ray[far]), atol=0.5)
    del e_ref, th_los, th_gr


def test_wall_reflection_fresnel_te():
    fc = 28e9
    sc = pg.Scene(origin=(0, 0))
    sc.add_building(np.array([[-50, 30], [50, 30], [50, 40], [-50, 40]]), height=40, material="concrete")
    rt = R.RayTracer(sc, max_depth=1, diffraction=False, ground=False)
    tx, rx = np.array([-10, 0, 10.0]), np.array([[10, 0, 10.0]])
    p = rt.trace(tx, rx, fc)
    assert p.n_paths[0] == 2
    i = np.nonzero(p.kind[0] == R.KIND_REFLECTION)[0][0]
    L = 2 * np.hypot(10, 30)
    assert p.delay[0, i] == pytest.approx(L / SPEED_OF_LIGHT)
    assert np.allclose(p.points[0, i, 0], [0, 30, 10])
    eps = sc.materials[0].permittivity(fc)
    te, _ = R.fresnel_coefficients(eps, 30 / np.hypot(10, 30))
    # theta (vertical) polarisation is perpendicular to the horizontal plane of incidence: TE
    amp = lam(fc) / (4 * np.pi * L)
    assert abs(p.a[0, i, 0, 0]) == pytest.approx(abs(te) * amp, rel=1e-9)
    assert abs(p.a[0, i, 1, 0]) < 1e-12 * amp
    # roughness lowers the specular reflection by the Rayleigh factor
    rr = R.RayTracer(sc, max_depth=1, diffraction=False, ground=False, roughness={"concrete": 0.002})
    pr = rr.trace(tx, rx, fc)
    k = 2 * np.pi / lam(fc)
    assert abs(pr.a[0, i, 0, 0]) / abs(p.a[0, i, 0, 0]) == pytest.approx(
        np.exp(-2 * (k * 0.002 * 30 / np.hypot(10, 30)) ** 2))


def test_utd_half_plane_matches_kirchhoff_knife_edge():
    """Absorbing half-plane (incident terms only) vs the Fresnel-Kirchhoff knife edge."""
    fc = 10e9
    k = 2 * np.pi / lam(fc)
    d1 = d2 = 500.0
    nus = np.r_[np.linspace(-0.6, 3.0, 13), 1e-9]
    errs = []
    for nu in nus:
        h = nu / np.sqrt(2 * (d1 + d2) / (lam(fc) * d1 * d2))
        sp, s = np.hypot(d1, h), np.hypot(d2, h)
        phi_p = np.arctan2(d1, h) % (2 * np.pi)
        phi = (-np.arctan2(d2, h)) % (2 * np.pi)
        L = s * sp / (s + sp)
        Ds, _ = R.utd_coefficients(phi, phi_p, 2.0, k, L, 1.0, r0=(0, 0), rn=(0, 0))
        Ed = np.exp(-1j * k * sp) / sp * Ds * np.sqrt(sp / (s * (s + sp))) * np.exp(-1j * k * s)
        lit = h < 0
        if nu == 1e-9:          # exactly on the shadow boundary: half the free-space field
            assert abs(Ed * (d1 + d2) / np.exp(-1j * k * (d1 + d2))) == pytest.approx(0.5, abs=1e-3)
            continue
        E = Ed + (np.exp(-1j * k * (d1 + d2)) / (d1 + d2) if lit else 0)
        E0 = np.exp(-1j * k * (d1 + d2)) / (d1 + d2)
        kirch = (1 + 1j) / 2 * np.sqrt(2 / np.pi) * R._fresnel_tail(np.array(nu * np.sqrt(np.pi / 2)) if nu >= 0 else np.array(0.0))
        if nu < 0:   # int_nu^inf = int_0^inf + int_nu^0 ; use symmetry of the full integral
            full = (1 - 1j) / 2
            kirch = (1 + 1j) / 2 * (full - np.sqrt(2 / np.pi) * R._fresnel_tail(np.array(-nu * np.sqrt(np.pi / 2))) + full) / 1
            kirch = (1 + 1j) / 2 * (2 * full - np.sqrt(2 / np.pi) * R._fresnel_tail(np.array(-nu * np.sqrt(np.pi / 2))))
        errs.append(20 * np.log10(abs(E / E0)) - 20 * np.log10(abs(kirch)))
    errs = np.array(errs)
    assert np.max(np.abs(errs)) < 0.6, errs
    # and the ITU-R P.526 approximation at nu = 0: 6 dB
    assert 20 * np.log10(abs((1 + 1j) / 2 * np.sqrt(2 / np.pi) * R._fresnel_tail(np.array(0.0)))) == pytest.approx(-6.02, abs=0.05)


def test_paths_in_a_street_and_channel():
    fc = 3.5e9
    sc = pg.city_grid(3, 3, block=40, street=20, height=(20, 30), seed=2)
    rt = R.RayTracer(sc, max_depth=2, n_rays=4000)
    lo, hi = sc.bounds()
    c = (lo + hi) / 2
    tx = np.array([lo[0] - 5, c[1], 10.0])
    rx = np.array([[c[0], lo[1] - 5, 1.5], [hi[0] + 5, hi[1] + 5, 1.5], [lo[0] - 5, lo[1] - 30, 1.5]])
    p = rt.trace(tx, rx, fc)
    assert p.valid.any(1).all()
    dl = np.where(p.valid, p.delay, 1.0)
    assert np.all(np.diff(dl, axis=1) >= 0)
    kinds = set(p.kind[p.valid].tolist())
    assert {R.KIND_REFLECTION, R.KIND_DIFFRACTION} <= kinds
    # every first reflection point lies on the plane of its face (or on the ground)
    refl = p.valid & (p.kind == R.KIND_REFLECTION)
    pts, fid = p.points[refl][:, 0], p.faces[refl][:, 0]
    n, off, _ = rt._face_geom(fid)
    assert np.allclose(np.sum(pts * n, 1), off, atol=1e-6)
    assert np.all(rt._inside_face(fid, pts))
    chans = p.to_channel(rx_index=[0])
    ch = chans[0]
    assert ch.coeff.shape == (1, 1, 1, p.n_paths[0])
    assert np.sum(np.abs(ch.coeff) ** 2) == pytest.approx(p.path_gain()[0].sum(), rel=1e-6)
    H = ch.frequency_response(20e6, 64)
    assert 64 in H.shape
    # coefficients carry the carrier phase: the narrowband sum is the coherent gain
    g_coh = 10 * np.log10(np.abs(ch.coeff[0, 0, 0].sum()) ** 2)
    assert g_coh == pytest.approx(p.gain_db(coherent=True)[0], abs=1e-6)
    cov = rt.coverage(tx, np.linspace(lo[0] - 10, hi[0] + 10, 12), np.linspace(lo[1] - 10, hi[1] + 10, 12), fc=fc)
    assert cov["gain_db"].shape == (12, 12) and np.isnan(cov["gain_db"]).any()
    assert np.nanmax(cov["gain_db"]) < 0


def test_penetration_path():
    fc = 3.5e9
    sc = pg.Scene(origin=(0, 0))
    sc.add_building(np.array([[40, -50], [60, -50], [60, 50], [40, 50]]), height=60, material="brick")
    rt = R.RayTracer(sc, max_depth=0, diffraction=False, penetration=True, ground=False)
    p = rt.trace([0, 0, 10], [[100, 0, 10]], fc)
    assert p.kind[0, 0] == R.KIND_PENETRATION
    extra = -10 * np.log10(p.path_gain()[0, 0]) - 20 * np.log10(4 * np.pi * 100 / lam(fc))
    assert extra == pytest.approx(sc.materials[0].transmission_loss_db(fc), rel=1e-6)


def test_backends_agree_on_blockage():
    torch = pytest.importorskip("torch")
    del torch
    sc = pg.city_grid(3, 3, block=40, street=20, height=(20, 30), seed=1)
    rng = np.random.default_rng(0)
    lo, hi = sc.bounds()
    a = rng.uniform(lo, hi, (500, 3))
    b = rng.uniform(lo, hi, (500, 3))
    ref = R._Blocker(sc).blocked(a, b)
    with pg.use_backend("torch", device="cpu"):
        got = R._Blocker(sc).blocked(a, b)
    assert np.array_equal(ref, got)
    assert np.array_equal(ref, ~sc.is_los(a, b))


def test_diffuse_scattering_energy_and_reciprocity():
    fc = 3.5e9
    sc = pg.Scene(origin=(0, 0))
    sc.add_building(np.array([[-30, 20], [30, 20], [30, 30], [-30, 30]]), height=20, material="concrete")
    kw = dict(max_depth=1, diffraction=False, ground=False, tile_size=2.0, max_tiles=100000)
    plain = R.RayTracer(sc, **kw).trace([-5, 0, 5], [[6, 2, 1.5]], fc)
    rt = R.RayTracer(sc, scattering=True, scattering_coefficient=0.5, **kw)
    a, b = np.array([-5, 0, 5.0]), np.array([6, 2, 1.5])
    p = rt.trace(a, b[None], fc)
    q = rt.trace(b, a[None], fc)
    spec = lambda x: x.path_gain()[0][x.valid[0] & (x.kind[0] == R.KIND_REFLECTION)].sum()   # noqa: E731
    assert spec(p) == pytest.approx(0.75 * spec(plain), rel=1e-9)        # |R|^2 (1 - S^2)
    sp = p.path_gain()[0][p.kind[0] == R.KIND_SCATTERING]
    sq = q.path_gain()[0][q.kind[0] == R.KIND_SCATTERING]
    # the published model takes the reflection coefficient at the angle of incidence: a concrete wall
    # scatters almost, but not exactly, the same in both directions, a metal wall exactly
    assert len(sp) > 50 and sp.sum() == pytest.approx(sq.sum(), rel=0.01, abs=0)
    assert np.all(p.delay[0][p.kind[0] == R.KIND_SCATTERING] > p.delay[0][p.kind[0] == R.KIND_LOS][0])
    # a large wall close to both ends: the diffuse total is of the order of the specular power
    assert 0.1 < sp.sum() / spec(p) < 5.0
    sc.set_material(0, "metal")
    rt = R.RayTracer(sc, scattering=True, scattering_coefficient=0.5, **kw)
    p, q = rt.trace(a, b[None], fc), rt.trace(b, a[None], fc)
    scat = lambda x: x.path_gain()[0][x.kind[0] == R.KIND_SCATTERING].sum()    # noqa: E731
    assert scat(p) == pytest.approx(scat(q), rel=1e-3, abs=0)


@pytest.mark.parametrize("pol", ["V", "H"])
@pytest.mark.parametrize("fc", [3.5e9, 28e9])
def test_scattered_power_is_a_share_of_the_reflected_power(pol, fc):
    """Effective roughness model as published (Degli-Esposti et al. 2007): the wall integral of
    ``S^2 |R|^2 cos_i cos_s / (pi ri^2 rs^2) (lambda / 4 pi)^2``, worked out here without the tracer."""
    sc = pg.Scene(origin=(0, 0))
    sc.add_building(np.array([[-30, 20], [30, 20], [30, 30], [-30, 30]]), height=20, material="concrete")
    S = 0.4
    rt = R.RayTracer(sc, max_depth=1, los=False, reflection=False, diffraction=False, ground=False, tile_size=1.0,
                     max_tiles=100000, scattering=True, scattering_coefficient=S)
    a, b = np.array([-25, 14, 5.0]), np.array([6, -4, 1.5])
    got = rt.trace(a, b[None], fc).path_gain(pol).sum()
    h = 0.25
    x, z = np.meshgrid(np.arange(-30 + h / 2, 30, h), np.arange(h / 2, 20, h))
    P = np.c_[x.ravel(), np.full(x.size, 20.0), z.ravel()]
    ki, ko = P - a, b - P
    ri, rs = np.linalg.norm(ki, axis=1), np.linalg.norm(ko, axis=1)
    ki = ki / ri[:, None]
    ci, cs = ki[:, 1], -ko[:, 1] / rs
    eps = 5.24 - 1j * 0.0462 * (fc / 1e9) ** 0.7822 / (2 * np.pi * fc * 8.8541878128e-12)      # ITU-R P.2040 concrete
    root = np.sqrt(eps - 1 + ci ** 2)
    te, tm = np.abs((ci - root) / (ci + root)) ** 2, np.abs((eps * ci - root) / (eps * ci + root)) ** 2
    e_h = np.c_[-ki[:, 1], ki[:, 0], np.zeros(len(ki))]                # horizontal unit vector across the ray
    e_h /= np.linalg.norm(e_h, axis=1)[:, None]
    e = np.cross(ki, e_h) if pol == "V" else e_h
    across = np.cross(ki, [0.0, 1.0, 0.0])
    across /= np.linalg.norm(across, axis=1)[:, None]
    share = np.sum(e * across, 1) ** 2                                 # of the incident power in TE
    R2 = share * te + (1 - share) * tm
    want = np.sum(S ** 2 * R2 * ci * cs / (np.pi * ri ** 2 * rs ** 2)) * h * h * (lam(fc) / (4 * np.pi)) ** 2
    assert got == pytest.approx(want, rel=0.01, abs=0)
    assert got < 0.6 * want / np.sum(R2 * ci * cs / (ri * rs) ** 2) * np.sum(ci * cs / (ri * rs) ** 2)     # 9.0.0 left R2 out


def test_overlapping_walls_count_once():
    """Two buildings whose walls lie in one plane and overlap give the paths of one longer building."""
    kw = dict(max_depth=2, scattering=True, scattering_coefficient=0.4, tile_size=2.0, max_tiles=100000, mixed=True)
    rx = np.array([[6, 2, 1.5], [-20, 5, 2], [55, 25, 1.5]])

    def trace(*spans):
        sc = pg.Scene(origin=(0, 0))
        for x0, x1 in spans:
            sc.add_building(np.array([[x0, 20], [x1, 20], [x1, 30], [x0, 30.0]]), height=20, material="concrete")
        return R.RayTracer(sc, **kw).trace([-5, 0, 5], rx, 3.5e9)

    def total(p, i, *kinds):
        return p.path_gain()[i][np.isin(p.kind[i], kinds)].sum()

    one, two, same = trace((-30, 50)), trace((-30, 30), (-10, 50)), trace((-30, 50), (-30, 50))
    for i in range(len(rx)):
        assert total(two, i, R.KIND_LOS, R.KIND_REFLECTION) == pytest.approx(total(one, i, R.KIND_LOS, R.KIND_REFLECTION), rel=1e-9, abs=0)
        for k in (R.KIND_REFLECTION, R.KIND_DIFFRACTION, R.KIND_SCATTERING):
            assert total(same, i, k) == pytest.approx(total(one, i, k), rel=1e-9, abs=0)
            assert np.sum(same.kind[i] == k) == np.sum(one.kind[i] == k)
        assert total(two, i, R.KIND_SCATTERING) == pytest.approx(total(one, i, R.KIND_SCATTERING), rel=0.03, abs=0)
