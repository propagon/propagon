"""Radar cross sections and radar echoes (2.9)."""
import numpy as np
import pytest

import propagon as pg
from propagon import isac, radar
from propagon.geometry import SPEED_OF_LIGHT
from propagon.mesh import icosphere, subdivide

trapezoid = getattr(np, "trapezoid", None) or np.trapz          # its name before NumPy 2


def _plate(w, h):
    v = np.array([[-w / 2, 0, -h / 2], [w / 2, 0, -h / 2], [w / 2, 0, h / 2], [-w / 2, 0, h / 2]])
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def test_plate_matches_textbook_po():
    w, h, fc = 0.3, 0.2, 10e9
    ang = np.array([0.0, 5, 10, 20, 45])
    S = radar.monostatic_pattern(_plate(w, h), fc, 90 + ang)
    assert np.allclose(radar.rcs_dbsm(S, "VV"), 10 * np.log10(radar.plate_rcs(w, h, fc, ang)), atol=0.01)
    assert np.all(radar.rcs_dbsm(S, "HV") < -200)            # no cross-polarisation from a flat plate


def test_sphere_matches_po_integral():
    k = 2 * np.pi * 1e9 / SPEED_OF_LIGHT
    mu = np.linspace(0, 1, 200001)
    exact = (k ** 2 / np.pi) * (2 * np.pi) ** 2 * abs(trapezoid(mu * np.exp(2j * k * mu), mu)) ** 2
    V, F = icosphere(5, radius=1.0)
    S = radar.monostatic_pattern((V, F), 1e9, [0, 33, 77], [0, 20, -10], two_sided=False)
    assert np.allclose(radar.rcs_dbsm(S, "VV"), 10 * np.log10(exact), atol=0.05)
    assert abs(10 * np.log10(exact / radar.sphere_rcs(1.0))) < 0.25


def test_triangle_integral_against_sampling():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(3, 3, 3)) * 0.1
    fc = 10e9
    ki, ks = np.array([0.3, -0.8, 0.5]), np.array([0.6, 0.7, 0.2])
    S = radar.rcs(T, fc, ki[None], ks[None], reference=np.zeros(3))[0]
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    ki, ks = ki / np.linalg.norm(ki), ks / np.linalg.norm(ks)
    Bi, Bs = radar._basis(-ki[None])[0], radar._basis(ks[None])[0]
    ref = np.zeros((2, 2), complex)
    n_s = 1000
    u, w = np.meshgrid((np.arange(n_s) + 0.5) / n_s, (np.arange(n_s) + 0.5) / n_s)
    m = u + w < 1
    for t in T:
        e1, e2 = t[1] - t[0], t[2] - t[0]
        cr = np.cross(e1, e2)
        n = cr / np.linalg.norm(cr)
        n = n * np.sign(-ki @ n)
        if ks @ n <= 0:
            continue
        r = t[0] + u[m][:, None] * e1 + w[m][:, None] * e2
        I = np.exp(1j * k * r @ (ks - ki)).sum() * np.linalg.norm(cr) / n_s ** 2
        for c in range(2):
            ref[:, c] += Bs @ (2 * np.cross(n, np.cross(ki, Bi[c]))) * I
    ref *= -1j * k / np.sqrt(4 * np.pi)                                 # E = -j k Z0 / (4 pi r) int J
    assert np.allclose(S, ref, atol=0.01 * np.abs(ref).max())          # midpoint sampling error ~ 1/n_s


def test_near_field_tends_to_far_field_and_matches_sampling():
    fc = 10e9
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    V, F = subdivide(*_plate(0.5, 0.5), max_edge=0.03)
    d = np.array([0.3, -1.0, 0.1]) / np.linalg.norm([0.3, -1.0, 0.1])
    far = radar.rcs_dbsm(radar.rcs(V[F], fc, incident=-d[None], reference=np.zeros(3)), "VV")[0]
    assert radar.rcs_dbsm(radar.rcs(V[F], fc, source=[1e4 * d], reference=np.zeros(3)), "VV")[0] == pytest.approx(far, abs=1e-4)
    s = 3.0 * d
    near = radar.rcs_dbsm(radar.rcs(V[F], fc, source=[s], reference=np.zeros(3)), "VV")[0]
    n = 1200
    x, z = np.meshgrid((np.arange(n) + 0.5) / n * 0.5 - 0.25, (np.arange(n) + 0.5) / n * 0.5 - 0.25)
    r = np.stack([x, np.zeros_like(x), z], -1).reshape(-1, 3)
    L = np.linalg.norm(r - s, axis=1)
    I = np.sum(np.abs((r - s)[:, 1]) / L * np.exp(-2j * k * (L - 3.0)) * (3.0 / L) ** 2) * (0.25 / n ** 2)
    assert near == pytest.approx(10 * np.log10(k ** 2 / np.pi * abs(I) ** 2), abs=0.15)   # scalar PO reference
    assert near - far > 5                                     # the plate is in its near field at 3 m


def _empty_scene():
    sc = pg.Scene()
    sc.ground_plane = False
    return sc


def test_point_target_radar_equation_and_doppler():
    fc = 28e9
    lam = SPEED_OF_LIGHT / fc
    rt = pg.RayTracer(_empty_scene(), max_depth=1)
    t = radar.PointTarget((40.0, 30.0, 1.0), rcs=10.0, velocity=(-8.0, 0.0, 0.0))
    tx = np.array([0.0, 0.0, 1.0])
    e = radar.radar_echoes(rt, tx, [tx, [80.0, 0.0, 1.0]], t, fc)
    R1 = 50.0
    R2 = np.linalg.norm(np.array([80.0, 0, 1]) - t.position)
    assert e.gain_db("V", "V")[0] == pytest.approx(10 * np.log10(lam ** 2 * 10 / ((4 * np.pi) ** 3 * R1 ** 4)), abs=1e-6)
    assert e.gain_db("V", "V")[1] == pytest.approx(10 * np.log10(lam ** 2 * 10 / ((4 * np.pi) ** 3 * R1 ** 2 * R2 ** 2)), abs=1e-6)
    assert e.range_m[0, 0] == pytest.approx(2 * R1)
    u = (t.position - tx) / R1
    assert e.doppler[0, 0] == pytest.approx(2 * (t.velocity @ -u) / lam)
    assert e.bistatic_angle_deg[0, 0] == pytest.approx(0.0, abs=1e-6)
    H = e.channel([fc, fc + 1e6], times=[0.0, 1e-3])
    assert H.shape == (2, 2, 2)


def test_ground_gives_four_echoes():
    fc = 77e9
    sc = pg.Scene()
    rt = pg.RayTracer(sc, max_depth=1)
    e = radar.radar_echoes(rt, [0, 0, 0.75], [[0, 0, 0.75]], radar.PointTarget((40, 0, 0.75), rcs=1.0), fc)
    assert e.valid.sum() == 4                       # direct-direct, direct-ground, ground-direct, ground-ground
    e3 = radar.radar_echoes(rt, [0, 0, 0.75], [[0, 0, 0.75]], radar.PointTarget((40, 0, 0.75), rcs=1.0), fc,
                            max_depth=2)
    assert e3.valid.sum() == 3                      # at most two interactions counting the target


def test_mesh_target_far_field_equals_rcs():
    fc = 3.5e9
    lam = SPEED_OF_LIGHT / fc
    sc = _empty_scene()
    car = pg.objects.car(name="car", position=(400.0, 0.0, 0.0), orientation=(80.0, 0, 0), velocity=(0, 5, 0))
    sc.add_object(car)
    rt = pg.RayTracer(sc, max_depth=1)
    tx = np.array([0.0, 0.0, 0.75])
    e = radar.radar_echoes(rt, tx, [tx], "car", fc, near_field=False)
    assert "car" in sc.objects                       # put back after tracing
    c = e.target_position
    R = np.linalg.norm(c - tx)
    S = radar.rcs(car, fc, ((c - tx) / R)[None], reference=c)
    sig = np.abs(S[0, 0, 0]) ** 2
    assert e.gain_db("V", "V")[0] == pytest.approx(10 * np.log10(lam ** 2 * sig / ((4 * np.pi) ** 3 * R ** 4)), abs=1e-6)
    assert e.info["near_field"] is False
    auto = radar.radar_echoes(rt, tx, [tx], "car", fc)
    assert auto.info["near_field"] is True           # 400 m is inside 2 D^2 / lambda for a car at 3.5 GHz


def test_the_far_side_of_a_body_does_not_reflect():
    fc, half = 10e9, 0.5 * np.array([2.0, 1.0, 0.8])
    lam = SPEED_OF_LIGHT / fc
    from propagon.fullwave import shapes
    s = shapes.sphere(1.0, 0.09)
    ball = s.vertices * 0.3
    d = np.array([[1.0, 0, 0], [0, 0.6, 0.8]])
    assert np.allclose(radar.rcs_dbsm(radar.rcs((ball, s.faces), fc, -d)), 10 * np.log10(np.pi * 0.3 ** 2), atol=0.4)
    # turned inside out it is the same body
    assert np.allclose(radar.rcs((ball, s.faces[:, ::-1]), fc, -d), radar.rcs((ball, s.faces), fc, -d))
    # an extruded object is solid from all sides, also from below
    b = pg.objects.box(*(2 * half), name="b", position=(3.0, 1.0, 0.5))
    S = radar.rcs(b, fc, [[-1, 0, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])
    area = 4 * np.array([half[1] * half[2], half[0] * half[2], half[0] * half[1], half[0] * half[1]])
    assert np.allclose(np.abs(S[:, 0, 0]), np.sqrt(4 * np.pi) * area / lam, rtol=1e-6)
    # a sheet still reflects from both sides
    v, f = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1.0]]), np.array([[0, 1, 2], [0, 2, 3]])
    P = radar.rcs((v, f), fc, [[1, 0, 0], [-1, 0, 0]])
    assert np.allclose(np.abs(P[0]), np.abs(P[1])) and abs(P[0, 0, 0]) > 1


def test_tr38901_vehicle_five_points():
    rt = pg.RayTracer(_empty_scene(), max_depth=1)
    t = isac.SensingTarget(position=(30.0, 0.0, 0.0), kind="vehicle-5", orientation=(30.0, 0, 0))
    e = radar.radar_echoes(rt, [0, 0, 1.0], [[0, 0, 1.0]], t, 28e9, near_field="deterministic", self_blocking=False)
    assert e.valid.sum() == 5
    blocked = radar.radar_echoes(rt, [0, 0, 1.0], [[0, 0, 1.0]], t, 28e9, near_field="deterministic",
                                 self_blocking="all")
    assert blocked.valid.sum() < 5                   # points on the far side are hidden by the body
    pos, sets = t.scattering_points()
    j = 0
    d = (np.array([0, 0, 1.0]) - pos[j]) / np.linalg.norm(np.array([0, 0, 1.0]) - pos[j])
    sig_db = isac.rcs_db("vehicle-5", d @ t.rotation, d @ t.rotation, sets[j])
    lam = SPEED_OF_LIGHT / 28e9
    R = np.linalg.norm(np.array([0, 0, 1.0]) - pos[j])
    g = e.gain("V", "V")[0][e.info["point"][0] == j]
    assert 10 * np.log10(g[0]) == pytest.approx(float(sig_db) + 10 * np.log10(lam ** 2 / ((4 * np.pi) ** 3 * R ** 4)), abs=1e-6)
