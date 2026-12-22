import numpy as np
import pytest

from propagon.scenarios import LSP_NAMES, InF, get_scenario
from propagon.simulation import psd_sqrt

NAMES = ["UMa", "UMi", "RMa", "InH-Office-Mixed", "InH-Office-Open"]


@pytest.mark.parametrize("name", NAMES)
def test_los_probability_range(name):
    sc = get_scenario(name)
    d = np.linspace(1, 5000, 500)
    p = sc.los_probability(d, 1.5)
    assert np.all((p >= 0) & (p <= 1))
    assert p[0] == 1.0
    assert np.all(np.diff(p) <= 1e-12)


@pytest.mark.parametrize("name", ["UMa", "UMi", "RMa", "InH"])
@pytest.mark.parametrize("state", ["LOS", "NLOS", "O2I"])
def test_params_consistent(name, state):
    sc = get_scenario(name)
    if sc.indoor and state == "O2I":
        pytest.skip("indoor scenario has no O2I state")
    p = sc.params(state, 28.0, 120.0, 1.5, sc.h_bs_default)
    assert p.corr.shape == (len(LSP_NAMES),) * 2
    np.testing.assert_allclose(p.corr, p.corr.T)
    L = psd_sqrt(p.corr)
    assert np.all(np.isfinite(L))
    assert p.n_rays == 20 and p.n_clusters >= 10


def test_uma_los_pathloss_value():
    sc = get_scenario("UMa")
    # d3D ~ 100 m, 3.5 GHz, below the breakpoint: PL1 = 28 + 22 log10(d) + 20 log10(fc)
    d2d = 96.9
    d3d = np.hypot(d2d, 23.5)
    pl, sf = sc.pathloss(d2d, d3d, 25.0, 1.5, 3.5, True)
    assert abs(pl - (28 + 22 * np.log10(d3d) + 20 * np.log10(3.5))) < 1e-9
    assert sf == 4.0


def test_nlos_pathloss_not_below_los():
    for name in ["UMa", "UMi", "RMa", "InH"]:
        sc = get_scenario(name)
        d = np.linspace(20, 1000, 100)
        h = sc.h_bs_default
        a, _ = sc.pathloss(d, np.hypot(d, h - 1.5), h, 1.5, 6.0, True)
        b, _ = sc.pathloss(d, np.hypot(d, h - 1.5), h, 1.5, 6.0, False)
        assert np.all(b >= a - 1e-9)


@pytest.mark.parametrize("variant", ["SL", "DL", "SH", "DH", "HH"])
def test_inf_variants(variant):
    sc = get_scenario(f"InF-{variant}")
    d = np.linspace(1, 300, 300)
    p = sc.los_probability(d, 1.5, h_bs=sc.h_bs_default)
    assert np.all((p >= 0) & (p <= 1)) and p[0] > 0.5
    if variant == "HH":
        assert np.all(p == 1)
    pl_l, _ = sc.pathloss(d, np.hypot(d, 2), sc.h_bs_default, 1.5, 28.0, True)
    pl_n, sf = sc.pathloss(d, np.hypot(d, 2), sc.h_bs_default, 1.5, 28.0, False)
    assert np.all(pl_n >= pl_l - 1e-9)
    for st in ("LOS", "NLOS"):
        prm = sc.params(st, 28.0, 50.0, 1.5, sc.h_bs_default)
        assert prm.n_clusters == 25


def test_inf_delay_spread_from_hall_size():
    small = get_scenario("InF-SL").params("NLOS", 3.5, 20, 1.5, 1.5).mu["DS"]
    big = InF("SL", hall=(300, 150, 10)).params("NLOS", 3.5, 20, 1.5, 1.5).mu["DS"]
    # V/S = 4 m for the small hall, 4.55 m for the big one (Table 7.5-6 part 3)
    assert abs(small - (np.log10(30 * 4 + 32) - 9.44)) < 1e-9
    assert big > small


def test_inf_channel_runs():
    import propagon as pg
    sim = pg.Simulation("InF-DH", fc=28e9, seed=2)
    bs = pg.Transmitter([0, 0, 8], pg.AntennaArray(2, 2, "X", "3gpp"), (0, 30, 0))
    tr = pg.Track.linear([20, 5, 1.5], heading=0, distance=1.0, speed=1.0, spacing=0.01)
    ch = sim.run(bs, pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni")))
    assert ch.coeff.shape[0] == 101 and np.isfinite(ch.coeff).all()


@pytest.mark.parametrize("variant, r, d_c, h_c", [("SH", 0.2, 10.0, 2.0), ("DH", 0.6, 2.0, 6.0)])
def test_inf_high_bs_los_probability(variant, r, d_c, h_c):
    # TR 38.901 V19.5.0 Table 7.4.2-1: k_subsce = -d_clutter / ln(1 - r) * (h_BS - h_UT) / (h_c - h_UT),
    # so a BS above the clutter sees more LOS than the low-BS variants
    sc = InF(variant)
    d = np.array([10.0, 40.0])
    k = -d_c / np.log(1 - r) * (8.0 - 1.5) / (h_c - 1.5)
    assert np.allclose(sc.los_probability(d, 1.5, h_bs=8.0), np.exp(-d / k))
    low = InF("SL" if variant == "SH" else "DL")
    assert np.all(sc.los_probability(d, 1.5, h_bs=8.0) > low.los_probability(d, 1.5, h_bs=1.0))
