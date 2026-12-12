import numpy as np
import pytest

import propagon as pg

C0 = 299792458.0


def _empty_scene():
    return pg.Scene()


def test_free_space_raytrace_matches_friis():
    sc = _empty_scene()
    x = np.array([-200.0, 50.0, 300.0])
    cm = pg.coverage_map(pg.Site([0, 0, 30]), x, np.array([0.0]), z=1.5, fc=3.5e9, scene=sc,
                         method="raytrace", ground=False)
    d = np.sqrt(x ** 2 + 28.5 ** 2)
    fspl = 20 * np.log10(4 * np.pi * d * 3.5e9 / C0)
    np.testing.assert_allclose(cm.gain_db[0, 0], -fspl, atol=1e-6)
    assert cm.los.all()
    assert np.allclose(cm.delay_spread, 0)
    np.testing.assert_allclose(cm.best_rx_dbm[0], 46 - fspl, atol=1e-6)


def test_3gpp_method_equals_scenario_formula_and_antenna():
    sc = pg.get_scenario("UMa")
    site = pg.Site([0, 0, 25], antenna=pg.AntennaArray(element="3gpp"), azimuth_deg=0, downtilt_deg=0)
    x = np.array([100.0, 400.0])
    y = np.array([0.0])
    cm = pg.coverage_map(site, x, y, fc=3.5e9, method="3gpp", scene=_empty_scene())
    d3 = np.sqrt(x ** 2 + 23.5 ** 2)
    pl, _ = sc.pathloss(x, d3, 25.0, 1.5, 3.5, True)
    th = np.rad2deg(np.arccos(-23.5 / d3))
    a_v = -np.minimum(12 * ((th - 90) / 65) ** 2, 30)
    g = -np.minimum(-a_v, 30) + 8
    np.testing.assert_allclose(cm.gain_db[0, 0], -pl + g, atol=1e-6)


def test_sinr_two_equal_sites_interference_limited():
    sites = [pg.Site([-100, 0, 30], power_dbm=60), pg.Site([100, 0, 30], power_dbm=60)]
    cm = pg.coverage_map(sites, np.array([0.0]), np.array([0.0]), fc=3.5e9, scene=_empty_scene(),
                         method="raytrace", ground=False)
    assert abs(cm.sinr_db[0, 0]) < 0.01                      # S = I >> N
    cm1 = cm.subset([0])
    assert cm1.sinr_db[0, 0] > 20                            # noise only


def test_tri_sector_best_server_follows_azimuth():
    sites = pg.Site.tri_sector([0, 0, 30], azimuth0_deg=0)  # 0, 120, 240 deg from east
    ang = np.deg2rad([0, 120, 240])
    x = 200 * np.cos(ang)
    y = 200 * np.sin(ang)
    for k in range(3):
        cm = pg.coverage_map(sites, np.array([x[k]]), np.array([y[k]]), fc=3.5e9, scene=_empty_scene(),
                             method="raytrace", ground=False)
        assert cm.best_server[0, 0] == k


def test_buildings_masked_and_map_los_used():
    sc = pg.Scene()
    sc.add_building([[40, -20], [60, -20], [60, 20], [40, 20]], height=40)
    x = np.array([20.0, 50.0, 100.0])
    cm = pg.coverage_map(pg.Site([0, 0, 10]), x, np.array([0.0]), fc=3.5e9, scene=sc, method="3gpp")
    assert np.isnan(cm.gain_db[0, 0, 1]) and cm.indoor[0, 1]
    assert cm.los[0, 0, 0] and not cm.los[0, 0, 2]
    cm2 = pg.coverage_map(pg.Site([0, 0, 10]), x, np.array([0.0]), fc=3.5e9, scene=sc, method="raytrace")
    assert np.isnan(cm2.gain_db[0, 0, 1])
    assert cm2.gain_db[0, 0, 2] < cm2.gain_db[0, 0, 0] - 20   # shadowed by the block


def test_greedy_planning_monotone_and_picks_best_first():
    sc = _empty_scene()
    x = np.linspace(0, 1000, 21)
    y = np.linspace(-50, 50, 3)
    cands = np.array([[500.0, 0, 30], [0.0, 0, 30], [1000.0, 0, 30], [5000.0, 0, 30]])
    plan = pg.plan_sites(cands, x, y, n_sites=3, fc=3.5e9, scene=sc, method="3gpp", rx_dbm=-75)
    assert plan.selected[0] == 0                             # the centre covers most
    assert 3 not in plan.selected
    assert all(b >= a for a, b in zip(plan.history, plan.history[1:]))
    assert plan.coverage.n_sites == 3
    with pytest.raises(ValueError):
        pg.plan_sites(cands, x, y, n_sites=1, scene=sc, method="3gpp", objective="nope")


def test_roof_candidates_and_summary():
    sc = pg.Scene()
    sc.add_building([[0, 0], [10, 0], [10, 10], [0, 10]], height=30)
    sc.add_building([[50, 0], [60, 0], [60, 10], [50, 10]], height=5)
    c = pg.roof_candidates(sc, min_height=10, mast=3)
    np.testing.assert_allclose(c, [[5, 5, 33]])
    cm = pg.coverage_map(c, np.linspace(-50, 100, 7), np.linspace(-50, 50, 5), scene=sc, method="raytrace")
    s = cm.summary()
    assert s["sites"] == 1 and 0 <= s["coverage_rx"] <= 1 and np.isfinite(s["median_rx_dbm"])
    se = cm.spectral_efficiency()
    assert np.nanmax(se) <= 7.4
