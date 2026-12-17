import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import environment as env
from propagon import tcsl


def _median_ds(sc, fc, los, n=1500):
    m = pg.TCSLModel(sc, seed=1)
    g = np.random.default_rng(2)
    if sc == "UMi":
        d = g.uniform(30, 60, n) if los else g.uniform(60, 200, n)
    else:
        d = g.uniform(4, 46, n)
    return np.median([m.generate(x, fc, los).delay_spread() * 1e9 for x in d])


@pytest.mark.parametrize("sc,f,los,tol", [
    ("UMi", 28, True, 0.1), ("UMi", 28, False, 0.1), ("UMi", 73, False, 0.1),
    ("InH", 28, True, 0.15), ("InH", 28, False, 0.1), ("InH", 140, True, 0.2), ("InH", 140, False, 0.2),
])
def test_published_delay_spread_medians(sc, f, los, tol):
    ref = tcsl.tables()["published_sim_omni_ds_median_ns"][sc][str(f)]["LOS" if los else "NLOS"]
    assert abs(_median_ds(sc, f * 1e9, los) - ref) / ref < tol


def test_power_and_structure():
    m = pg.TCSLModel("UMi", seed=3, apply_threshold=False)
    c = m.generate(120.0, 28e9, los=False)
    assert np.isclose(10 * np.log10(c.power.sum()), -c.pl_db)
    assert 1 <= c.n_clusters <= 6 and max(c.n_lobes) <= 5
    # clusters do not overlap: minimum 25 ns void between consecutive clusters
    t = (c.delay - c.delay.min()) * 1e9
    for n in range(1, c.n_clusters):
        assert t[c.cluster == n].min() - t[c.cluster == n - 1].max() >= 25 - 1e-9
    assert np.isclose(c.delay.min(), 120.0 / tcsl.C)


def test_ci_path_loss_interpolation():
    pl, n, s = tcsl.ci_path_loss(100.0, 28e9, "UMi", los=False, shadow=False)
    assert np.isclose(n, 3.56) and np.isclose(s, 8.91)
    assert np.isclose(pl, 20 * np.log10(4 * np.pi * 28e9 / tcsl.C) + 71.2)
    _, n2, _ = tcsl.ci_path_loss(100.0, np.sqrt(28e9 * 73e9), "UMi", los=False, shadow=False)
    assert np.isclose(n2, (3.56 + 2.79) / 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tcsl.ci_path_loss(10.0, 2e9, "InH", los=True)
        assert any(issubclass(x.category, tcsl.ExtrapolationWarning) for x in w)


def test_paths_and_mimo():
    m = pg.TCSLModel("InH", seed=0)
    p = m.paths([0, 0, 3], [[10, 5, 1.5], [20, -3, 1.5]], 140e9, los=[True, False], xpr_db=20)
    assert p.kind[0, 0] == 0 and np.allclose(p.dod[0, 0], np.array([10, 5, -1.5]) / np.linalg.norm([10, 5, -1.5]))
    g = p.gain_db()
    for k, c in enumerate(p.info["channels"]):
        assert abs(g[k] + c.pl_db) < 0.5        # XPR leakage only
    ch = p.to_channel(tx_array=pg.AntennaArray.ula(4, fc=140e9) if hasattr(pg.AntennaArray, "ula") else None)
    assert ch[0].coeff.shape[-1] == p.n_paths[0]


def test_rain_p838_table5():
    # Table 5 of ITU-R P.838-3
    for f, kH, aH, kV, aV in [(28, 0.2051, 0.9679, 0.1964, 0.9277), (60, 0.8606, 0.7656, 0.8515, 0.7486),
                              (150, 1.5823, 0.6494, 1.5896, 0.6466), (10, 0.01217, 1.2571, 0.01129, 1.2156)]:
        k, a = env.rain_coefficients(f, polarization="H")
        assert np.isclose(k, kH, rtol=2e-3) and np.isclose(a, aH, atol=2e-3)
        k, a = env.rain_coefficients(f, polarization="V")
        assert np.isclose(k, kV, rtol=2e-3) and np.isclose(a, aV, atol=2e-3)
    assert np.isclose(env.rain_loss(28e9, 25, 1000), 0.1964 * 25 ** 0.9277, rtol=3e-3)


def test_blockage_model_a_and_b():
    L, reg = env.blockage_model_a([-100.0, 80.0], [100.0, 90.0], 28e9, regions=np.empty((0, 5)))
    assert L[0] == 30.0 and L[1] == 0.0                  # self-blocking region, portrait
    reg = np.array([[0.0, 10.0, 90.0, 5.0, 10.0]])
    L, _ = env.blockage_model_a([0.0, 7.0, 30.0], [90.0, 90.0, 90.0], 28e9, self_blocking=False, regions=reg)
    assert L[0] > L[1] > L[2] == 0.0 and L[0] > 5
    tx = np.array([[0, 0, 1.5]])
    near = env.screen_loss(tx, np.array([20, 0, 1.5]), (19.5, 0, 0.85), 0.3, 1.7, 28e9)
    mid = env.screen_loss(tx, np.array([20, 0, 1.5]), (10, 0, 0.85), 0.3, 1.7, 28e9)
    off = env.screen_loss(tx, np.array([20, 0, 1.5]), (10, 2, 0.85), 0.3, 1.7, 28e9)
    hi = env.screen_loss(tx, np.array([20, 0, 1.5]), (19.5, 0, 0.85), 0.3, 1.7, 140e9)
    assert hi[0] > near[0] > mid[0] > off[0] >= 0 and off[0] < 0.1


def test_foliage():
    assert np.isclose(env.woodland_loss(1e9, 1e4, 0.2, site="mulhouse-forest"), 1.15 * 1000 ** 0.43)
    assert env.woodland_loss(1e9, 10, 0.2) < 2.0 + 1e-9
    assert np.isclose(env.foliage_path_loss(2e9, 16, 1.0), 0.25 * 2000 ** 0.39 * 2)
    x = env.tree_attenuation_60ghz("birch", "summer", size=20000, rng=1)
    assert abs(np.median(x) - 27.53 * np.log(2) ** (1 / 7.16)) < 0.3


def test_blockage_b_on_paths():
    m = pg.TCSLModel("UMi", seed=4)
    p = m.paths([0, 0, 10], [[40, 0, 1.5]], 28e9, los=True)
    q, loss = env.blockage_model_b(p, [[39.5, 0.0]], "human")
    assert loss[0, 0] > 3 and q.gain_db()[0] < p.gain_db()[0]
    q2, loss2 = env.blockage_model_b(p, [[20.0, 15.0]], "human")
    assert loss2[0, 0] < 0.1


def test_delay_scaling_follows_measured_trend():
    assert tcsl.delay_scale("UMi", 28e9, False) == 1.0
    a = pg.TCSLModel("UMi", seed=5).generate(100, 6.75e9, los=False)
    b = pg.TCSLModel("UMi", seed=5, delay_scaling="none").generate(100, 6.75e9, los=False)
    ex = lambda c: c.delay - c.delay.min()  # noqa: E731
    assert np.allclose(ex(a), ex(b) * 75.6 / 46.3)


def test_ds_calibration_factor_scales_delays_only():
    f = tcsl.ds_calibration_factor("InH", 28e9, True)
    assert 1.3 < f < 1.5
    a = pg.TCSLModel("InH", seed=9).generate(10, 28e9, los=True)
    b = pg.TCSLModel("InH", seed=9, ds_calibration=False).generate(10, 28e9, los=True)
    assert np.allclose(a.power, b.power)
    assert np.allclose(a.delay - a.delay.min(), (b.delay - b.delay.min()) * f)
    assert a.params["ds_calibration"] == pytest.approx(f)


def test_fr3_indoor_lobe_spreads():
    t = tcsl.tables()["fr3_lobe_spread"]["InH"]
    p = tcsl.parameter_set("InH", 16.95e9, False)
    assert p["s_az_aoa"] == pytest.approx(t["16.95"]["NLOS"]["s_az_aoa"])
    assert tcsl.parameter_set("InH", 3e9, True)["s_az_aod"] == pytest.approx(t["6.75"]["LOS"]["s_az_aod"])
    p28 = tcsl.parameter_set("InH", 28e9, True)
    assert "lobe_spread_source" not in p28
    mid = tcsl.parameter_set("InH", 22e9, True)["s_az_aoa"]
    assert min(t["16.95"]["LOS"]["s_az_aoa"], p28["s_az_aoa"]) < mid < max(t["16.95"]["LOS"]["s_az_aoa"], p28["s_az_aoa"])
