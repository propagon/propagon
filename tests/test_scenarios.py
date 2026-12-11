import numpy as np
import pytest

from propagon.scenarios import LSP_NAMES, get_scenario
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
