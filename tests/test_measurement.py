import numpy as np
import pytest

import propagon as pg
from propagon.measurement import _scaled, pdp_from_paths, powell


def _scene():
    sc = pg.Scene()
    sc.add_building([[20, 10], [60, 10], [60, 20], [20, 20]], height=20, material="concrete")
    sc.add_building([[20, -20], [60, -20], [60, -12], [20, -12]], height=20, material="itu-brick")
    return sc


def test_pdp_loss_zero_for_identical_and_shift_invariant():
    d = np.array([100e-9, 130e-9, 180e-9, 260e-9])
    p = np.array([-80.0, -86, -90, -97])
    assert pg.pdp_loss(d, p, d, p) == pytest.approx(0.0, abs=1e-12)
    out = pg.pdp_loss(d, p, d + 37e-9, p, detail=True)       # unsynchronised measurement
    assert out["total"] < 1e-6 and abs(out["shift"] + 37e-9) < 1.1e-9
    worse = pg.pdp_loss(d, p, d[[0, 2]], p[[0, 2]] + [0, 6])
    assert worse > 0.05
    assert pg.pdp_loss(np.zeros(0), np.zeros(0), d, p) == 10.0


def test_powell_bounded_quadratic():
    f = lambda x: (x[0] - 1.2) ** 2 + 3 * (x[1] + 0.7) ** 2 + (x[0] - 1.2) * (x[1] + 0.7)  # noqa: E731
    x, fx, _ = powell(f, [0.0, 0.0], radius=5.0, step=1.0, xtol=1e-4, ftol=1e-10, max_iter=30)
    np.testing.assert_allclose(x, [1.2, -0.7], atol=1e-3)
    x, _, _ = powell(lambda x: (x[0] - 3) ** 2 + x[1] ** 2, [0.0, 0.0], radius=1.0, step=0.5, xtol=1e-4)
    assert np.linalg.norm(x) <= 1.0 + 1e-6 and x[0] > 0.99          # stops on the boundary


def test_location_calibration_recovers_gps_error():
    rt = pg.RayTracer(_scene(), max_depth=2, diffraction=True)
    tx = np.array([0.0, 0.0, 5.0])
    rx_true = np.array([45.0, 2.0, 1.5])
    P = rt.trace(tx, rx_true[None], 6.75e9)
    m = pg.measurement_from_paths(P, 0, rx=rx_true + [3.0, -2.0, 0.0])
    r = pg.calibrate_location(rt, m, "rx", d_max=7.0)
    assert np.linalg.norm(r.rx - rx_true) < 0.3
    assert r.loss_after < 0.2 * r.loss_before
    assert np.allclose(r.tx, tx)


def test_material_calibration_recovers_permittivity():
    truth = _scene()
    for k, m in enumerate(truth.materials):
        if m.name == "concrete":
            truth.materials[k] = _scaled(m, 2.5, 1.0)
    tx = np.array([0.0, 0.0, 5.0])
    rxs = np.array([[x, y, 1.5] for x in (30, 40, 50, 58) for y in (-8, 0, 6)])
    P = pg.RayTracer(truth, max_depth=2, diffraction=True).trace(tx, rxs, 6.75e9)
    meas = [pg.measurement_from_paths(P, i) for i in range(len(rxs))]
    sc = _scene()
    rt = pg.RayTracer(sc, max_depth=2, diffraction=True)
    r = pg.calibrate_materials(rt, meas, ["concrete"], fit="eps")
    assert r.scales["concrete"][0] == pytest.approx(2.5, rel=0.05)
    assert r.rmse_after < 0.1 * r.rmse_before
    assert sc.materials[[m.name for m in sc.materials].index("concrete")].a == pytest.approx(5.31 * 2.5, rel=0.05)
    with pytest.raises(ValueError):
        pg.calibrate_materials(rt, meas, ["marble"])


def test_measurement_defaults():
    m = pg.Measurement([0, 0, 10], [10, 0, 1.5], 3.5e9, [1e-7, 2e-7], [-70.0, -73.0])
    assert m.path_gain_db == pytest.approx(10 * np.log10(10 ** -7 + 10 ** -7.3))
    d, p = pdp_from_paths(pg.RayTracer(pg.Scene(), ground=False).trace([0, 0, 10], [[10, 0, 1.5]], 3.5e9))
    assert len(d) == 1
