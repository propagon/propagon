"""Measured urban macro scenarios of Dresden and Berlin (Jaeckel, Ph.D. thesis, 2017)."""
import numpy as np
import pytest

import propagon as pg
from propagon.layout import Track
from propagon.metrics import circular_angle_spread
from propagon.scenarios import get_scenario


def test_table_values_and_path_loss():
    d, b = get_scenario("Dresden-UMa"), get_scenario("Berlin-UMa")
    p = d.params("NLOS", 2.53, 500.0, 1.5, 45.0)
    assert (p.mu["K"], p.mu["DS"], p.n_clusters, p.corr_dist["SF"]) == (-10.4, -6.54, 20, 170.0)
    q = b.params("LOS", 2.68, 500.0, 1.5, 65.0)
    assert (q.mu["DS"], q.sigma["K"], q.c_asa, q.xpr_mu) == (-6.69, 2.3, 12.0, 9.0)
    names = pg.scenarios.LSP_NAMES
    c = d.params("LOS", 2.53, 500.0, 1.5, 45.0).corr
    assert c[names.index("DS"), names.index("K")] == -0.8
    assert p.corr[names.index("ASA"), names.index("ZSA")] == 0.7
    # eqs. (4.1) and (4.2)
    pl, sf = d.pathloss(500.0, 500.0, 45.0, 1.5, 2.53, np.array([True, False]))
    assert pl == pytest.approx([24 * np.log10(0.5) + 114, 46 * np.log10(0.5) + 136.5])
    assert tuple(sf) == (6.1, 3.0)
    assert d.los_probability(np.zeros(3), 1.5) == pytest.approx(0.22)
    with pytest.raises(ValueError):
        b.params("O2I", 2.68, 500.0, 1.5, 65.0)


@pytest.mark.parametrize("name", ["Dresden-UMa", "Berlin-UMa"])
@pytest.mark.parametrize("state", ["LOS", "NLOS"])
def test_statistics_follow_the_table(name, state):
    sc = get_scenario(name)
    ds, asa, k = [], [], []
    for s in range(150):
        sim = pg.Simulation(sc, fc=sc.f0 * 1e9, seed=s, atmosphere=None)
        ch = sim._segment(pg.Transmitter(position=[0, 0, sc.h_bs_default]),
                          pg.Receiver(position=[400.0, 100.0, 1.5]), np.arange(1),
                          np.random.default_rng(s), 2e6, force_state=state)["channel"]
        assert ch.state == state and ch.clusters.k_factor > 0       # NLOS keeps a direct path
        ds.append(np.log10(ch.rms_delay_spread()))
        asa.append(np.log10(circular_angle_spread(ch.path_info["aoa"], ch.path_info["power"])))
        k.append(10 * np.log10(ch.clusters.k_factor))
    p = sc.params(state, sc.f0, 400.0, 1.5, sc.h_bs_default)
    assert np.median(ds) == pytest.approx(p.mu["DS"], abs=0.12)
    assert np.median(k) == pytest.approx(p.mu["K"], abs=1.7)
    assert np.median(asa) == pytest.approx(p.mu["ASA"], abs=0.12)


def test_direct_path_is_kept_across_segments():
    sc = get_scenario("Berlin-UMa")
    rx = pg.Receiver(track=Track.linear(np.array([300.0, 0.0, 1.5]), 90, 60, 5))
    ch = pg.Simulation(sc, fc=2.68e9, seed=2).run(
        pg.Transmitter(position=[0, 0, 65.0]), rx, segment_length=20.0)
    assert len(ch.segments) > 1 and np.isfinite(ch.coeff).all()
    d3 = np.linalg.norm(ch.rx_positions - np.array([0, 0, 65.0]), axis=1)
    assert np.allclose(ch.delays[:, 0], d3 / pg.SPEED_OF_LIGHT, rtol=1e-6)
