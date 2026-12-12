"""v1.9.0: orbits, NTN and 36.873 calibrations, mesh tools, analysis helpers."""
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import analysis as A
from propagon import mesh
from propagon import orbit as o
from propagon.calibration_36873 import reference as ref36873
from propagon.calibration_36873 import run_calibration_36873
from propagon.ntn_calibration import reference as ref38821
from propagon.ntn_calibration import run_ntn_calibration

VANGUARD = """VANGUARD 1
1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753
2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"""


# ---------------------------------------------------------------- orbits
def test_gso_is_fixed_over_ground():
    g = o.Constellation.gso(3, longitude_deg=10.0)
    lat, lon, h = g.ground_track([0, 6 * 3600, 86164.09])
    assert np.allclose(lat, 0, atol=1e-6)
    assert np.allclose(lon[0], 10.0, atol=1e-3)
    assert np.allclose(np.ptp(lon, axis=1), 0, atol=1e-3)
    assert np.allclose(h, o.GSO_RADIUS - o.EARTH_RADIUS)


def test_walker_delta_and_j2():
    w = o.Constellation.walker_delta(550e3, 53.0, 72, 22, 17)
    assert w.n_sat == 1584
    assert w.orbit_period()[0] / 60 == pytest.approx(95.5, abs=0.1)
    d_raan = np.rad2deg(w.j2_rates()[0][0]) * 86400
    assert d_raan == pytest.approx(-4.5, abs=0.1)          # deg/day for 550 km, 53 deg
    sk = o.Constellation.walker_delta(550e3, 53.0, 2, 2, 1, station_keeping=True)
    assert sk.j2_rates()[0][0] == 0
    r = np.linalg.norm(w.subset(slice(0, 5)).eci(np.linspace(0, 6000, 7)), axis=-1)
    assert np.allclose(r, o.EARTH_RADIUS + 550e3)


def test_tle_matches_vallado_example():
    t = o.Constellation.from_tle(VANGUARD)
    p, v = t.eci([0.0], velocity=True)
    # Vallado (2006) SGP4 test case 00005 at epoch: r = (7022.465, -1400.083, 0.040) km
    assert np.linalg.norm(p[0, 0] / 1e3 - [7022.465, -1400.083, 0.040]) < 15.0
    assert np.linalg.norm(v[0, 0] / 1e3 - [1.8938, 6.4059, 4.5348]) < 0.02


def test_satellite_from_ue_and_tracks():
    c = o.satellite_from_ue(48.1, 11.6, 35.0, 120.0, 600e3, epoch="2026-12-12T08:00:00Z")
    v = c.ue_perspective(48.1, 11.6, 0.0, [0.0])
    assert v["elevation"][0, 0] == pytest.approx(35.0, abs=1e-6)
    assert v["azimuth"][0, 0] == pytest.approx(120.0, abs=1e-6)
    trs = c.tracks(48.1, 11.6, np.arange(0, 300, 10.0), min_elevation_deg=10)
    assert len(trs) == 1 and trs[0].positions.shape == (30, 3)
    d = trs[0].positions[0] - [0, 0, 0]
    assert np.rad2deg(np.arcsin(d[2] / np.linalg.norm(d))) == pytest.approx(35.0, abs=1e-6)
    # Doppler from the radial velocity is within the LEO range
    assert np.abs(v["radial_velocity"]).max() < 7600


# ---------------------------------------------------------------- 38.821
@pytest.mark.parametrize("case", [1, 6, 9, 21])
def test_38821_calibration(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_ntn_calibration(case, ue_per_beam=60, seed=1)
    for m, tol in (("coupling_loss", 0.6), ("sir", 0.4), ("sinr", 0.5)):
        assert r.percentiles(m)[1] == pytest.approx(ref38821(case, m)[1], abs=tol)


# ---------------------------------------------------------------- 36.873
@pytest.mark.parametrize("scenario,antenna", [("3D-UMa", "K1M1"), ("3D-UMi", "K10M10")])
def test_36873_phase1(scenario, antenna):
    r = run_calibration_36873(scenario, 1, antenna, n_ue=1500, seed=2)
    for m, tol in (("coupling_loss", 2.0), ("geometry", 1.0), ("los_zod", 0.6)):
        p = r.percentiles(m)
        ref = ref36873(1, scenario, antenna, m)
        assert np.median(np.abs(p - ref)) < tol, m


def test_36873_phase2_small():
    r = run_calibration_36873("3D-UMa", 2, "K1M2", n_ue=120, seed=3)
    assert abs(np.median(r.metrics["sinr"]) - ref36873(2, "3D-UMa", "K1M2", "sinr")[9]) < 2.0
    assert abs(np.median(r.metrics["sv_max"]) - ref36873(2, "3D-UMa", "K1M2", "sv_max")[9]) < 1.5
    assert abs(np.median(r.metrics["zsa"]) - ref36873(2, "3D-UMa", "K1M2", "zsa")[9]) < 3.0


# ---------------------------------------------------------------- meshes
def _screen(h, x=300.0, material="metal"):
    s = pg.Scene()
    s.add_mesh([[x, -500, -50], [x, 500, -50], [x, 500, 10 + h], [x, -500, 10 + h]],
               [[0, 1, 2], [0, 2, 3]], material=material)
    return s


@pytest.mark.parametrize("h", [0.0, 2.0, 5.0, 10.0])
def test_fresnel_bundle_matches_knife_edge(h):
    fc, lam = 3e9, 299792458.0 / 3e9
    tx, rx = np.array([0, 0, 10.0]), np.array([1000, 0, 10.0])
    nu = h * np.sqrt(2 / lam * (1 / 300 + 1 / 700))
    assert mesh.diffraction_loss(_screen(h), tx, rx, fc) == pytest.approx(
        float(mesh.knife_edge_loss_db(nu)), abs=1.2)


def test_free_bundle_and_intersections():
    s = _screen(-20.0)
    assert mesh.diffraction_loss(s, [0, 0, 10.0], [1000, 0, 10.0], 3e9) < 0.5
    s = pg.Scene()
    v, f = mesh.icosphere(1, radius=5.0, center=(50, 0, 10))
    s.add_mesh(v, f, material="concrete")
    h = mesh.intersect(s, [[0, 0, 10.0], [0, 20, 10.0]], [[100, 0, 10.0], [100, 20, 10.0]])
    assert list(h["n_hits"]) == [2, 0]
    assert h["first"][0, 0] == pytest.approx(45.0, abs=0.3)
    assert h["last"][0, 0] == pytest.approx(55.0, abs=0.3)
    assert mesh.penetration_loss(s, [0, 0, 10.0], [100, 0, 10.0], 3e9, mode="per_meter",
                                 db_per_m=2.0)[0] == pytest.approx(20.0, abs=0.6)
    assert mesh.penetration_loss(s, [0, 0, 10.0], [100, 0, 10.0], 3e9)[0] > 5.0


def test_mesh_helpers(tmp_path):
    v, f = mesh.icosphere(2)
    assert v.shape == (162, 3) and f.shape == (320, 3)
    parts = mesh.split_objects(np.vstack([v, v + 5]), np.vstack([f, f + len(v)]))
    assert len(parts) == 2
    v2, f2 = mesh.subdivide(v, f, max_edge=0.2)
    assert np.linalg.norm(v2[f2] - v2[np.roll(f2, 1, 1)], axis=2).max() <= 0.2
    # binary STL round trip
    tris = v[f].astype("<f4")
    import struct
    data = b"\0" * 80 + struct.pack("<I", len(tris)) + b"".join(
        np.zeros(3, "<f4").tobytes() + t.tobytes() + b"\0\0" for t in tris)
    (tmp_path / "s.stl").write_bytes(data)
    sc = pg.scene.from_mesh(tmp_path / "s.stl")
    assert sc.n_triangles == 320
    small = mesh.reduce_to_rays(mesh.shift(sc, (100, 0, 0)), [0, 0, 0], [99.5, 0, 0], margin=0.1)
    assert 0 < small.n_triangles <= 320


def test_material_slab():
    m = pg.get_material("concrete")
    assert 3 < m.transmission_loss_db(1e9) < 10
    assert m.transmission_loss_db(28e9) > m.transmission_loss_db(3.5e9)
    assert pg.get_material("metal").transmission_loss_db(3e9) > 100


# ---------------------------------------------------------------- analysis
def test_fits_and_stats():
    rng = np.random.default_rng(1)
    x, y = 10 ** rng.uniform(0, 2, 2000), 10 ** rng.uniform(0, 1, 2000)
    v = 2 * np.log10(x) - 3 * np.log10(y) + 5 + rng.normal(0, 0.5, 2000)
    f = A.log2dfit(x, y, v)
    assert f["a"] == pytest.approx(2, abs=0.1) and f["b"] == pytest.approx(-3, abs=0.15)
    assert f["sigma"] == pytest.approx(0.5, abs=0.05)
    X = rng.uniform(0, 1, (4000, 2))
    yy = 1 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, 1, 4000) * (0.5 + X[:, 0])
    r = A.regression(X, yy)
    assert np.allclose(r["beta_mu"], [1, 2, -1], atol=0.15)
    assert np.allclose(r["beta_sigma"], [0.5, 1.0, 0.0], atol=0.15)
    b, cdfs, m, s = A.acdf(rng.normal(size=(2000, 4)), bins=[0.0])
    assert m[0] == pytest.approx(0.5, abs=0.03)
    vec, az, el = A.pack_sphere(500)
    assert np.allclose(np.linalg.norm(vec, axis=1), 1) and abs(vec.mean(0)).max() < 0.01


def test_xpr_and_sphere_spreads():
    J = np.array([[1, 0.1], [0.1j, 1]])
    x = A.calc_xpr(J)
    assert x["xpr_linear"] == pytest.approx(20.0) and x["cpr"] == pytest.approx(0.0)
    rng = np.random.default_rng(1)
    az, el, w = rng.normal(0, 10, 60), rng.normal(0, 5, 60), np.ones(60)
    v = A._unit(az, el)
    t = np.deg2rad(80)
    R = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])
    u = v @ R.T
    a2, e2 = np.rad2deg(np.arctan2(u[:, 1], u[:, 0])), np.rad2deg(np.arcsin(u[:, 2]))
    s1 = A.angular_spreads_sphere(az, el, w, bank=False)
    s2 = A.angular_spreads_sphere(a2, e2, w, bank=False)
    assert s1["as"] == pytest.approx(s2["as"], abs=0.05) and s2["el"] == pytest.approx(80, abs=2)


def test_phase_center_and_angle_estimation():
    th, ph = np.arange(0, 181, 5.0), np.arange(-180, 180, 5.0)
    T, P = np.meshgrid(np.deg2rad(th), np.deg2rad(ph), indexing="ij")
    r = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    p0 = np.array([0.01, -0.02, 0.05])
    F = np.exp(1j * 2 * np.pi * 3e9 / 299792458.0 * r @ p0) * (1 + 0.5 * np.cos(T))
    assert np.allclose(A.phase_center(th, ph, F, 3e9), p0, atol=1e-4)
    arr = pg.AntennaArray(4, 4, "VH", "3gpp", 0.5, 0.5)
    sim = pg.Simulation("Freespace", fc=3.5e9, seed=3)
    for txp in ([100, 50, 25.0], [10, 80, 60.0]):
        ch = sim.run(pg.Transmitter(txp), pg.Receiver(position=[0, 0, 1.5], array=arr))
        e = A.estimate_angles(ch, arr, n_grid=1500)
        d = np.array(txp) - [0, 0, 1.5]
        assert e["azimuth"][0] == pytest.approx(np.rad2deg(np.arctan2(d[1], d[0])), abs=0.3)
        assert e["elevation"][0] == pytest.approx(np.rad2deg(np.arcsin(d[2] / np.linalg.norm(d))),
                                                   abs=0.3)
