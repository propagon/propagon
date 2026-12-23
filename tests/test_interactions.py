"""2.5 interaction physics: refraction, mixed paths, scattering patterns, lit region."""
import numpy as np
import pytest

import propagon as pg
import propagon.raytrace as R
from propagon.materials import slab_coefficients
from propagon.scattering import (BackscatteringPattern, DirectivePattern, LambertianPattern, _hemisphere,
                                 get_pattern)

FC = 3.5e9


def _gain_db(p, i):
    v = p.valid[i]
    return 10 * np.log10(np.abs(p.a[i, v, 0, 0]) ** 2 + np.abs(p.a[i, v, 1, 0]) ** 2)


def test_refraction_through_one_building_equals_slab_formula():
    sc = pg.city_grid(1, 1, block=20, street=10, height=10, seed=0)
    rt = R.RayTracer(sc, max_depth=1, diffraction=False, refraction=True, ground=False)
    tx = np.array([-30.0, 0.0, 5.0])
    rx = np.array([[0.0, 0.0, 5.0], [30.0, 0.0, 5.0]])        # inside, and behind the building
    p = rt.trace(tx, rx, FC)
    T = abs(slab_coefficients(sc.materials[0], FC, np.array([1.0]))[2][0])
    lam = pg.geometry.wavelength(FC)
    for i, (d, walls) in enumerate(((30.0, 1), (60.0, 2))):
        k = np.nonzero(p.valid[i] & (p.kind[i] == R.KIND_PENETRATION))[0]
        assert len(k) == 1 and p.transmissions[i, k[0]] == walls
        expect = 20 * np.log10(lam / (4 * np.pi * d)) + walls * 20 * np.log10(T)
        assert abs(_gain_db(p, i)[list(np.nonzero(p.valid[i])[0]).index(k[0])] - expect) < 1e-6


def test_refraction_limit_and_default_off():
    sc = pg.city_grid(2, 1, block=20, street=10, height=10, seed=0)
    tx, rx = np.array([-40.0, 0.0, 5.0]), np.array([[40.0, 0.0, 5.0]])   # behind two buildings: 4 walls
    assert not np.any(R.RayTracer(sc, max_depth=0, diffraction=False, ground=False).trace(tx, rx, FC).valid)
    p2 = R.RayTracer(sc, max_depth=0, diffraction=False, ground=False, refraction=True).trace(tx, rx, FC)
    assert not np.any(p2.valid)                                # max_transmissions=2 < 4
    p4 = R.RayTracer(sc, max_depth=0, diffraction=False, ground=False, refraction=True,
                     max_transmissions=4).trace(tx, rx, FC)
    assert p4.valid[0].sum() == 1 and p4.transmissions[0, p4.valid[0]][0] == 4


@pytest.fixture(scope="module")
def metal_grid():
    sc = pg.city_grid(3, 3, seed=1, material="itu-metal")
    return sc


def test_mixed_paths_are_reciprocal(metal_grid, monkeypatch):
    # with the perfectly conducting wedge coefficients UTD is reciprocal, so the
    # reflection-diffraction paths from A to B are the diffraction-reflection paths from B to A
    u = R.utd_coefficients
    monkeypatch.setattr(R, "utd_coefficients", lambda *a, r0=None, rn=None: u(*a))
    rt = R.RayTracer(metal_grid, max_depth=3, mixed=True)
    a, b = np.array([0.0, 40.0, 20.0]), np.array([35.0, -40.0, 1.5])
    pa, pb = rt.trace(a, b[None], FC), rt.trace(b, a[None], FC)

    def keyed(p, rev):
        out = {}
        for j in np.nonzero(p.valid[0])[0]:
            m = int((p.interactions[0, j] > 0).sum())
            pts = p.points[0, j, :m][::-1] if rev else p.points[0, j, :m]
            out[tuple(np.round(pts, 4).ravel())] = 10 * np.log10((np.abs(p.a[0, j]) ** 2).sum())
        return out
    da, db = keyed(pa, False), keyed(pb, True)
    common = set(da) & set(db)
    # candidates are searched from each end, so a rare path can be found in one direction only
    assert len(common) > 20 and len(common) >= 0.95 * max(len(da), len(db))
    for kk in common:
        assert abs(da[kk] - db[kk]) < 0.01
    n_mixed = int(((pa.interactions[0, pa.valid[0]] > 0).sum(-1) > 1).sum())
    assert n_mixed > 10


def _houses(rng, n=6):
    """Houses of any material, turned and placed at random: corners, height and material of each."""
    out, middle = [], []
    while len(out) < n:
        c, size, t = rng.uniform(-40, 40, 2), rng.uniform(6, 22, 2), rng.uniform(0, np.pi)
        if all(np.linalg.norm(c - q) > 25 for q in middle):
            middle.append(c)
            box = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * size / 2 @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            out.append((c + box, rng.uniform(4, 25), ["concrete", "brick", "itu-glass", "itu-metal", "wood"][len(out) % 5]))
    return out


@pytest.mark.parametrize("all_faces", [True, False])
def test_random_scenes_lose_the_same_turned_mirrored_and_backwards(all_faces, monkeypatch):
    if not all_faces:
        monkeypatch.setattr(R, "ALL_FACES", 0)                        # as in large scenes: only faces that are in sight
        monkeypatch.setattr(R, "ALL_PAIRS", 0)
    rng = np.random.default_rng(9)
    for wall_model, walls in (("half-space", False), ("slab", False), ("slab", True)):
        houses, t = _houses(rng), rng.uniform(0, 2 * np.pi)
        turn = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        ends = np.c_[rng.uniform(-50, 50, (40, 2)), rng.uniform(1.5, 20, 40)]
        gains = []
        for A in (np.eye(2), turn, np.diag([-1, 1])):
            sc = pg.Scene()
            for corners, h, material in houses:
                sc.add_building((corners @ A)[::int(np.sign(np.linalg.det(A)))], h, material=material)
            p = np.c_[ends[:, :2] @ A, ends[:, 2]]
            p = p if walls else p[sc.inside(p) < 0]
            rt = R.RayTracer(sc, max_depth=2, mixed=True, refraction=walls, wall_model=wall_model)
            gains.append(np.sum(np.abs(rt.trace(p[0], p[1:], FC).a) ** 2, axis=(1, 2, 3)))
        gains.append([np.sum(np.abs(rt.trace(q, p[:1], FC).a) ** 2) for q in p[1:]])
        assert (np.array(gains[0]) > 0).sum() > 20
        # a search by sight can miss a weak path from one of the two ends
        assert np.allclose(gains[1:], gains[0], rtol=1e-4 if all_faces else 0.1, atol=0)


@pytest.mark.parametrize("small", [True, False])
def test_waves_reflect_twice_in_rooms_and_behind_houses(small, monkeypatch):
    if not small:
        monkeypatch.setattr(R, "ALL_PAIRS", 0)                        # as in large scenes: the faces that rays hit
    rng = np.random.default_rng(3)
    houses = _houses(rng)
    sc = pg.Scene()
    for corners, h, material in houses:
        sc.add_building(corners, h, material=material)
    rooms = np.array([[*(corners.mean(0) + rng.uniform(-2, 2, 2)), 1.5] for corners, _, material in houses if material != "itu-metal"])
    rx = np.r_[rooms, np.c_[rng.uniform(-50, 50, (20, 2)), np.full(20, 1.5)]]
    tx = np.array([2.0, -48.0, 12.0])
    rt = R.RayTracer(sc, max_depth=2, diffraction=False, refraction=True, wall_model="slab")
    p = rt.trace(tx, rx, FC)
    found = np.sum(np.abs(p.a) ** 2 * (p.valid & (p.order == 2))[..., None, None], axis=(1, 2, 3))
    # one after the other, every pair of faces in the scene
    faces = [R.GROUND, *range(len(rt.faces.normal))]
    each = rt._trace_sequences(tx, rx, np.array([(a, b) for a in faces for b in faces if a != b]), FC)
    every = np.bincount(each["rx"], np.sum(np.abs(each["a"]) ** 2, axis=(1, 2)), len(rx))
    assert (every[:len(rooms)] > 0).sum() > 3 and (every[len(rooms):] > 0).sum() > 10
    assert np.allclose(found, every, rtol=1e-9 if small else 0.05, atol=0)


def test_mixed_path_geometry(metal_grid):
    rt = R.RayTracer(metal_grid, max_depth=3, mixed=True)
    tx = np.array([0.0, 40.0, 20.0])
    rng = np.random.default_rng(3)
    rx = np.c_[rng.uniform(-110, 110, (60, 2)), np.full(60, 1.5)]
    rx = rx[metal_grid.inside(rx) < 0]
    p = rt.trace(tx, rx, FC)
    n_int = (p.interactions > 0).sum(-1)
    sel = np.argwhere(p.valid & (p.kind == R.KIND_DIFFRACTION) & (n_int > 1))
    assert len(sel) > 50
    for i, j in sel[:200]:
        m = n_int[i, j]
        pts = np.r_[tx[None], p.points[i, j, :m], rx[i][None]]
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        assert abs(L / R.SPEED_OF_LIGHT - p.delay[i, j]) < 1e-12
        for q in range(m):
            f, kind = p.faces[i, j, q], p.interactions[i, j, q]
            if kind == R.INTER_REFLECTION:
                assert rt._inside_face(np.array([f]), p.points[i, j, q][None])[0]
            else:
                e = rt.edges
                w = p.points[i, j, q] - e.p0[f]
                s = w @ e.e[f]
                assert np.linalg.norm(w - s * e.e[f]) < 1e-6 and -1e-6 < s < e.length[f] + 1e-6


def test_lit_region_switch_keeps_only_shadow(metal_grid):
    tx = np.array([0.0, 40.0, 20.0])
    rng = np.random.default_rng(5)
    rx = np.c_[rng.uniform(-110, 110, (60, 2)), np.full(60, 1.5)]
    rx = rx[metal_grid.inside(rx) < 0]
    full = R.RayTracer(metal_grid, max_depth=1, reflection=False).trace(tx, rx, FC)
    shadow = R.RayTracer(metal_grid, max_depth=1, reflection=False, diffraction_lit_region=False).trace(tx, rx, FC)
    nd = lambda p: int((p.valid & (p.kind == R.KIND_DIFFRACTION)).sum())   # noqa: E731
    assert 0 < nd(shadow) < nd(full)
    E = R.RayTracer(metal_grid).edges
    for i, j in np.argwhere(shadow.valid & (shadow.kind == R.KIND_DIFFRACTION))[:100]:
        e, Q = shadow.faces[i, j, 0], shadow.points[i, j, 0]
        ev = E.e[e]

        def ang(v):
            u = v - (v @ ev) * ev
            return np.mod(np.arctan2(u @ E.n0[e], u @ E.t0[e]), 2 * np.pi)
        assert abs(ang(rx[i] - Q) - ang(tx - Q)) >= np.pi - 1e-9


@pytest.mark.parametrize("pat", [LambertianPattern(), DirectivePattern(1), DirectivePattern(12),
                                 BackscatteringPattern(5, 8, 0.6), get_pattern("backscattering")])
def test_scattering_patterns_conserve_power(pat):
    H, w = _hemisphere(20000)
    n = np.tile([0.0, 0.0, 1.0], (len(H), 1))
    for th in (0.0, 35.0, 70.0, 85.0):
        t = np.radians(th)
        ki = np.tile([np.sin(t), 0.0, -np.cos(t)], (len(H), 1))
        assert abs(np.sum(pat(ki, H, n)) * w - 1.0) < 2e-3


def test_directive_pattern_peaks_at_specular():
    pat = DirectivePattern(20)
    t = np.radians(40)
    ki = np.array([[np.sin(t), 0.0, -np.cos(t)]])
    spec = ki * [1, 1, -1]
    other = np.array([[-np.sin(t), 0.0, np.cos(t)]])
    n = np.array([[0.0, 0.0, 1.0]])
    assert pat(ki, spec, n)[0] > 50 * pat(ki, other, n)[0]


def test_scattering_xpd_and_patterns_keep_paths():
    sc = pg.city_grid(2, 2, seed=2)
    tx, rx = np.array([0.0, 0.0, 15.0]), np.array([[60.0, 5.0, 1.5], [-5.0, 60.0, 1.5]])
    base = dict(max_depth=1, diffraction=False, scattering=True, max_tiles=100)
    p0 = R.RayTracer(sc, **base).trace(tx, rx, FC)
    px = R.RayTracer(sc, scattering_xpd=0.3, **base).trace(tx, rx, FC)
    s0 = p0.valid & (p0.kind == R.KIND_SCATTERING)
    sx = px.valid & (px.kind == R.KIND_SCATTERING)
    assert s0.sum() == sx.sum() > 0
    pw = lambda p, m: (np.abs(p.a[m]) ** 2).sum((-1, -2))            # noqa: E731
    np.testing.assert_allclose(pw(px, sx), pw(p0, s0), rtol=1e-9)     # XPD moves power, keeps it
    pd = R.RayTracer(sc, scattering_pattern="directive", **base).trace(tx, rx, FC)
    assert (pd.valid & (pd.kind == R.KIND_SCATTERING)).sum() == s0.sum()
    pm = R.RayTracer(sc, scattering_pattern={"concrete": DirectivePattern(4)}, **base).trace(tx, rx, FC)
    np.testing.assert_allclose(np.sort(pw(pm, pm.valid & (pm.kind == R.KIND_SCATTERING))),
                               np.sort(pw(pd, pd.valid & (pd.kind == R.KIND_SCATTERING))), rtol=1e-9)


def test_mixed_scattering_paths():
    sc = pg.city_grid(2, 2, seed=2)
    rt = R.RayTracer(sc, max_depth=2, diffraction=False, scattering=True, max_tiles=60, mixed=True)
    p = rt.trace(np.array([0.0, 0.0, 15.0]), np.array([[60.0, 5.0, 1.5], [-5.0, 60.0, 1.5]]), FC)
    n_int = (p.interactions > 0).sum(-1)
    m = p.valid & (p.kind == R.KIND_SCATTERING) & (n_int == 2)
    assert m.sum() > 0
    assert np.all(np.isin(p.interactions[m][:, :2].ravel(), [R.INTER_REFLECTION, R.INTER_SCATTERING]))


def test_utd_matches_exact_wedge_solution():
    sp = pytest.importorskip("scipy.special")
    n, k, rho = 1.5, 2 * np.pi, 8.0
    Phi, nu = n * np.pi, 1 / n

    def exact(phi, php, soft):
        m = np.arange(1 if soft else 0, 400)
        t = np.exp(1j * m * nu * np.pi / 2) * sp.jv(m * nu, k * rho)
        if soft:
            return (4 * np.pi / Phi) * np.sum(t * np.sin(m * nu * phi) * np.sin(m * nu * php))
        return (2 * np.pi / Phi) * np.sum(np.where(m == 0, 1, 2) * t * np.cos(m * nu * phi) * np.cos(m * nu * php))

    def utd(phi, php, soft):
        u = np.exp(1j * k * rho * np.cos(phi - php)) if abs(phi - php) < np.pi else 0
        s = -1 if soft else 1
        if phi + php < np.pi:
            u += s * np.exp(1j * k * rho * np.cos(phi + php))
        if phi + php > 2 * Phi - np.pi:
            u += s * np.exp(1j * k * rho * np.cos(phi + php - 2 * Phi))
        Ds, Dh = R.utd_coefficients(np.array([phi]), np.array([php]), n, k, np.array([rho]), np.array([1.0]))
        return u + (Ds if soft else Dh)[0] * np.exp(-1j * k * rho) / np.sqrt(rho)

    for php in np.radians([30.0, 60.0, 100.0]):
        for phi in np.radians(np.arange(1.5, 270.0, 3.0)):
            for soft in (True, False):
                e = exact(phi, php, soft)
                if abs(e) > 0.05:
                    assert abs(20 * np.log10(abs(utd(phi, php, soft)) / abs(e))) < 0.05


def test_paths_interaction_fields():
    sc = pg.city_grid(2, 2, seed=2)
    p = R.RayTracer(sc, max_depth=2).trace([0, 0, 15], [[60.0, 5.0, 1.5]], FC)
    assert p.interactions.shape == p.faces.shape and p.transmissions.shape == p.kind.shape
    v = p.valid
    refl = v & (p.kind == R.KIND_REFLECTION)
    assert np.all((p.interactions[refl] > 0).sum(-1) == p.order[refl])
    assert np.all(p.interactions[v & (p.kind == R.KIND_DIFFRACTION)][:, 0] == R.INTER_DIFFRACTION)
