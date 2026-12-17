import math

import numpy as np
import pytest

import propagon as pg
from propagon.coverage import _angular_spread_deg
from propagon.raytrace import Paths


def _paths(n, kinds, delays, gains, rx=(200.0, 0.0, 1.5), fc=3.5e9):
    P = len(kinds)
    a = np.zeros((n, P, 2, 2), complex)
    g = np.sqrt(np.asarray(gains, float))
    a[..., 0, 0] = g
    a[..., 1, 1] = -g
    return Paths(tx=np.array([0, 0, 10.0]), rx=np.tile(rx, (n, 1)), fc=fc, a=a,
                 delay=np.tile(np.asarray(delays, float), (n, 1)),
                 dod=np.tile([1.0, 0, 0], (n, P, 1)), doa=np.tile([-1.0, 0, 0], (n, P, 1)),
                 kind=np.tile(kinds, (n, 1)), order=np.ones((n, P), int),
                 points=np.full((n, P, 1, 3), np.nan), faces=np.full((n, P, 1), -1), valid=np.ones((n, P), bool))


def test_one_nlos_path_reproduces_3gpp_spreads():
    H = pg.HybridModel("UMi", seed=3).apply(_paths(300, [1], [700e-9], [1e-10]))
    p = pg.get_scenario("UMi").params("NLOS", 3.5, 200, 1.5, 10)
    ds = np.median(H.delay_spread())
    asa = np.median(_angular_spread_deg(H.path_gain(), H.doa))
    assert abs(ds / 10 ** p.mu["DS"] - 1) < 0.2
    assert abs(asa / 10 ** p.mu["ASA"] - 1) < 0.2


def test_deterministic_power_kept_and_los_exact():
    P = _paths(20, [0, 1, 2], [600e-9, 650e-9, 900e-9], [1e-9, 2e-10, 5e-11])
    H = pg.HybridModel("UMi", seed=1).apply(P)
    det = H.info["deterministic"]
    pg_ = H.path_gain()
    np.testing.assert_allclose((pg_ * det).sum(1), P.path_gain().sum(1), rtol=1e-9)
    assert np.all(pg_.sum(1) >= P.path_gain().sum(1) * (1 - 1e-12))  # random clusters add power
    assert np.mean(pg_.sum(1) > P.path_gain().sum(1) * 1.001) > 0.5
    los = H.valid & (H.kind == 0)
    assert los.sum(1).tolist() == [1] * 20
    np.testing.assert_allclose(H.a[los], P.a[:, 0])
    assert H.los().all()


def test_random_delays_respect_min_gap_and_count():
    m = pg.HybridModel("UMa", n_random=12, p0=0.2, seed=5)
    rng = np.random.default_rng(0)
    P = _paths(1, [1, 1], [700e-9, 760e-9], [1e-10, 5e-11])
    L = m.link(P, 0, rng)
    assert L["info"]["L_RC"] <= 12
    rnd = ~L["deterministic"]
    t_rt = np.array([700e-9, 760e-9])
    t_rc = np.unique(L["delay"][rnd])
    assert np.all(t_rc > 700e-9)
    lsp = L["info"]["lsp"]
    p = pg.get_scenario("UMa").params("NLOS", 3.5, 200, 1.5, 10)
    mu = max(p.r_tau * lsp["DS"] + 2 / 13 * (p.r_tau * lsp["DS"] - 30e-9), 30e-9)
    gap = mu * math.log(1 / 0.8)
    assert np.all(np.min(np.abs(t_rc[:, None] - t_rt[None]), 1) >= gap - 1e-15)


def test_no_path_zero_or_3gpp_fill():
    P = _paths(200, [1], [700e-9], [1e-10])
    P.valid[:] = False
    H0 = pg.HybridModel("UMi").apply(P)
    assert not H0.valid.any() and np.all(np.isinf(H0.gain_db()))
    H = pg.HybridModel("UMi", no_path="3gpp", seed=2).apply(P)
    g = H.gain_db()
    sc = pg.get_scenario("UMi")
    d3 = np.hypot(200, 8.5)
    pl, _ = sc.pathloss(200.0, d3, 10.0, 1.5, 3.5, False)
    assert abs(np.median(g) + pl) < 2.0                              # median = path loss (SF is zero-mean)


def test_channel_and_coverage_hybrid():
    sc = pg.Scene()
    sc.add_building([[40, -20], [60, -20], [60, 20], [40, 20]], height=40)
    x = np.array([20.0, 100.0])
    cm = pg.coverage_map(pg.Site([0, 0, 10]), x, np.array([0.0, 30.0]), fc=3.5e9, scene=sc, method="hybrid",
                         scenario="UMi", hybrid=dict(no_path="3gpp"))
    assert np.all(np.isfinite(cm.gain_db))
    rt = pg.RayTracer(sc)
    H = pg.hybrid_paths(rt.trace([0, 0, 10], [[20, 30, 1.5]], 3.5e9), "UMi")
    ch = H.to_channel(tx_array=pg.AntennaArray(rows=2, cols=2, polarization="X", element="3gpp"))[0]
    assert ch.coeff.shape[2] == 8
    with pytest.raises(ValueError):
        pg.HybridModel("UMi", no_path="maybe")
