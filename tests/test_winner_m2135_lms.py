"""WINNER II, ITU-R M.2135, arXiv:2010.01002 satellite tables and ITU-R P.681 fading."""
import numpy as np
import pytest

import propagon as pg
from propagon import ntn, pathloss
from propagon.lms import LandMobileSatellite, _rice_cdf, available
from propagon.metrics import circular_angle_spread
from propagon.scenarios import SCENARIOS, get_scenario
from propagon.scenarios.m2135 import M2135UMi
from propagon.scenarios.winner2 import WinnerA1, WinnerB1

NAMES = [n for n in SCENARIOS if n.startswith(("WINNER-", "M.2135-"))]


def lg(x):
    return np.log10(x)


def test_registered_and_table_values():
    assert len(NAMES) == 13
    p = get_scenario("WINNER-C2").params("NLOS", 2.0, 100.0, 1.5, 25.0)     # Table 4-5
    assert p.mu["DS"] == -6.63 and p.sigma["ASA"] == 0.14 and p.n_clusters == 20 and p.c_asa == 15
    p = get_scenario("M.2135-RMa").params("LOS", 0.8, 100.0, 1.5, 35.0)      # Table A1-7
    assert p.mu["DS"] == -7.49 and p.r_tau == 3.8 and p.xpr_mu == 12.0
    # outdoor-to-indoor: the WINNER column lists the indoor side first; M.2135 is its later copy
    w = get_scenario("WINNER-C4").params("O2I", 2.0, 100.0, 1.5, 25.0)
    m = get_scenario("M.2135-UMi").params("O2I", 2.0, 100.0, 1.5, 10.0)
    assert (w.mu["ASD"], w.mu["ASA"], w.c_asd, w.c_asa) == (m.mu["ASD"], m.mu["ASA"], m.c_asd, m.c_asa)
    assert w.corr_dist["ASA"] == m.corr_dist["ASA"] == 17.0
    with pytest.raises(ValueError):
        get_scenario("M.2135-UMa").params("O2I", 2.0, 100.0, 1.5, 25.0)


def test_path_loss_against_the_formulas():
    d, f, hb, hm = 200.0, 2.6, 25.0, 1.5
    pl, sf = get_scenario("WINNER-C2").pathloss(d, d, hb, hm, f, False)
    assert pl == pytest.approx((44.9 - 6.55 * lg(hb)) * lg(d) + 34.46 + 5.83 * lg(hb) + 23 * lg(f / 5))
    assert sf == 8.0
    c1 = get_scenario("WINNER-C1")
    d_bp = 4 * hb * hm * f * 1e9 / 3e8
    a, sa = c1.pathloss(d_bp * 0.999, d_bp * 0.999, hb, hm, f, True)
    b, sb = c1.pathloss(d_bp * 1.001, d_bp * 1.001, hb, hm, f, True)
    assert abs(a - b) < 0.5 and (sa, sb) == (4.0, 6.0)          # nearly continuous at the break point
    pl, _ = get_scenario("M.2135-UMi").pathloss(d, d, 10.0, 1.5, f, False)
    assert pl == pytest.approx(36.7 * lg(d) + 22.7 + 26 * lg(f))
    # M.2135 macro NLOS is the law TR 36.873 3D-UMa reuses at 1.5 m
    ref = get_scenario("3D-UMa").pathloss(500.0, 500.0, 25.0, 1.5, f, False)[0]
    assert get_scenario("M.2135-UMa").pathloss(500.0, 500.0, 25.0, 1.5, f, False)[0] == pytest.approx(ref)
    a1 = WinnerA1(n_walls=3, walls="heavy", n_floors=2)
    assert a1.pathloss(20.0, 20.0, 2.0, 1.5, 5.0, False)[0] == pytest.approx(
        36.8 * lg(20) + 43.8 + 24 + 21)
    assert a1.los_probability(2.0, 1.5) == 1.0
    assert a1.los_probability(10.0, 1.5) == pytest.approx(1 - 0.9 * (1 - 0.63 ** 3) ** (1 / 3))


def test_generic_winner_models():
    p = dict(model="winner_pathloss", A=18.7, B=46.8, C=20.0, X=5.0)
    assert pathloss.evaluate(p, 10.0, 10.0, 2.0, 1.5, 5.0)[0] == pytest.approx(70.5)
    p = dict(model="winner_nlos", B=31.46)
    ref = get_scenario("WINNER-C1").pathloss(300.0, 300.0, 25.0, 1.5, 2.0, False)[0]
    assert pathloss.evaluate(p, 300.0, 300.0, 25.0, 1.5, 2.0)[0] == pytest.approx(ref)
    sim = pg.Simulation(pg.params.ScenarioParameters(dict(PL_model="winner_los", PL_A=26.0, PL_B=39.0,
                                                          PL_C=20.0, PL_B2=13.47, KF_mu=7.0)), fc=2e9)
    ch = sim.run(pg.Transmitter(position=[0, 0, 25.0]), pg.Receiver(position=[100.0, 0, 1.5]))
    assert np.isfinite(ch.coeff).all()


def test_street_grid_path_loss():
    sc = WinnerB1()
    same, _ = sc.pathloss_xy(100.0, 3.0, 100.4, 10.0, 1.5, 5.0, False)      # still in the BS street
    assert same == pytest.approx(22.7 * lg(100.4) + 41.0)
    corner, _ = sc.pathloss_xy(100.0, 60.0, 117.0, 10.0, 1.5, 5.0, False)
    assert corner > same + 15
    assert corner == pytest.approx(sc.pathloss_xy(60.0, 100.0, 117.0, 10.0, 1.5, 5.0, False)[0])
    turned = WinnerB1(street_bearing_deg=30.0)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    assert turned.pathloss_xy(100 * c - 60 * s, 100 * s + 60 * c, 117.0, 10.0, 1.5, 5.0,
                              False)[0] == pytest.approx(corner)
    m = M2135UMi(layout="manhattan")
    sim = pg.Simulation(m, fc=2.5e9, seed=1)
    ls = sim.large_scale(pg.Transmitter(position=[0, 0, 10.0]), pg.Receiver(position=[100.0, 60.0, 1.5]),
                         force_state="NLOS")
    assert ls["pathloss_db"].ravel()[0] == pytest.approx(float(m.street_loss(100.0, 60.0, 10.0, 1.5, 2.5)))


def test_outdoor_to_indoor():
    tx = pg.Transmitter(position=[0, 0, 10.0])
    rx = pg.Receiver(position=[80.0, 60.0, 1.5], d2d_in=10.0)        # not marked indoor
    sc = pg.scenarios.winner2.WinnerB4(wall_angle_deg=90.0)
    ls = pg.Simulation(sc, fc=5e9, seed=2).large_scale(tx, rx)
    assert ls["state"] == "O2I"
    assert float(ls["loss_db"][0] - ls["pathloss_db"][0] + ls["lsp"]["SF"]) == pytest.approx(34.0)
    # the mean wall loss of B4 over all angles is the 17.4 dB constant of C4
    rng = np.random.default_rng(0)
    w = [WinnerB1().o2i_loss_db(5.0, 0.0, rng) for _ in range(20000)]
    assert np.mean(w) == pytest.approx(17.4, abs=0.1)


def _spreads(name, state, n=120):
    ds, asa = [], []
    sc = SCENARIOS[name]()
    for s in range(n):
        sim = pg.Simulation(sc, fc=3.5e9, seed=s, atmosphere=None)
        ch = sim._segment(pg.Transmitter(position=np.array([0, 0, sc.h_bs_default])),
                          pg.Receiver(position=np.array([45.0, 30.0, 1.5])), np.arange(1),
                          np.random.default_rng(s), 2e6, force_state=state)["channel"]
        assert np.isfinite(ch.coeff).all()
        ds.append(ch.rms_delay_spread())
        asa.append(circular_angle_spread(ch.path_info["aoa"], ch.path_info["power"]))
        if ch.path_info["zoa"].size and name not in ("WINNER-A1",):
            assert np.ptp(ch.path_info["zoa"]) < 0.05         # two-dimensional model
    return np.median(ds), np.median(asa)


@pytest.mark.parametrize("name,ds,asa", [("WINNER-A1", 25, 49), ("WINNER-B1", 76, 35),
                                         ("WINNER-C1", 75, 45), ("WINNER-C2", 234, 53),
                                         ("WINNER-D1", 37, 33)])
def test_winner_nlos_reference_output(name, ds, asa):
    """Median delay spread [ns] and angle spread of WINNER II Table 4-8."""
    d, a = _spreads(name, "NLOS")
    assert d * 1e9 == pytest.approx(ds, rel=0.35)
    assert a == pytest.approx(asa, rel=0.25)


def test_all_scenarios_run_on_a_track():
    from propagon.layout import Track
    for n in NAMES:
        sc = SCENARIOS[n]()
        ch = pg.Simulation(sc, fc=2.5e9, seed=4).run(
            pg.Transmitter(position=np.array([0, 0, sc.h_bs_default])),
            pg.Receiver(track=Track.linear(np.array([40.0, 25.0, 1.5]), 0, 1, 5)))
        assert np.isfinite(ch.coeff).all() and ch.received_power_db().max() < -40


def test_satellite_tables():
    fams = [f for f in pg.scenarios.generic.list_families() if f.startswith("Jaeckel2020")]
    assert len(fams) == 4
    sc = get_scenario("Jaeckel2020_NTN_Rural")
    tx = pg.Transmitter(position=ntn.satellite_position(50.0, altitude_m=600e3))
    d2, h = tx.position[0], tx.position[2]
    d3 = np.hypot(d2, h - 1.5)
    el = np.arctan2(h - 1.5, d2)
    p = sc.params("NLOS", 20.0, d2, 1.5, h)
    assert p.mu["ASD"] == pytest.approx(3.75 - 0.95 * lg(d3) - 0.25 * lg(el))      # Table III
    assert p.n_clusters == 6 and p.mu["DS"] == -6.1
    pl, _ = sc.pathloss(d2, d3, h, 1.5, 2.0, False)
    assert pl == pytest.approx(47.5 + 20 * lg(d3) + 22.8 * lg(2.0) - 8.4 * lg(el), abs=0.2)
    p = sc.params("LOS", 2.0, d2, 1.5, h)
    assert p.mu["K"] == pytest.approx(15.0 + 2.8 * lg(2) - 8.3 * lg(el))
    # the LOS probability is the one of TR 38.811
    assert sc.los_probability(d2, 1.5, h) == get_scenario("NTN-Rural").los_probability(d2, 1.5, h)
    ch = pg.Simulation(sc, fc=2e9, seed=1).run(tx, pg.Receiver(position=[0, 0, 1.5]))
    assert ch.received_power_db()[0] == pytest.approx(-157, abs=6)      # no per-metre absorption


def test_p681_tables_and_selection():
    assert len(available()) == 54
    m = LandMobileSatellite("urban", 33.0, 2.0e9)
    assert (m.table["elevation"], m.table["fc_ghz"]) == (30, 2.2)
    assert m.table["good"]["mu_ma"] == -2.3773 and m.table["bad"]["h2"] == -0.8009
    with pytest.raises(ValueError):
        LandMobileSatellite("urban", 30.0, 7e9)
    with pytest.raises(ValueError):
        LandMobileSatellite("highway", 30.0, 2e9)


def test_p681_synthesis_matches_the_statistical_method():
    m = LandMobileSatellite("urban", 30.0, 2.2e9)
    runs = [m.simulate(20000.0, spacing=0.2, seed=s) for s in range(6)]
    pg_, pb = m.state_probability()
    assert pg_ + pb == pytest.approx(1.0)
    assert np.mean([r.state.mean() for r in runs]) == pytest.approx(pg_, abs=0.05)
    lv = np.array([-20.0, -10.0, -5.0, 0.0])
    e = np.concatenate([r.level_db for r in runs])
    assert np.allclose([np.mean(e <= v) for v in lv], m.cdf(lv), atol=0.05)
    assert np.all(np.diff(m.cdf(np.linspace(-40, 10, 26))) >= -1e-9)
    # events respect the minimum durations
    for ev in runs[0].events:
        assert ev["length"] >= m.table[ev["state"]]["dur_min"]


def test_rice_cdf_and_lms_channel():
    x = np.array([0.5, 1.0, 1.5])
    assert np.allclose(_rice_cdf(x, 0.0, 0.7), 1 - np.exp(-x ** 2 / (2 * 0.49)), atol=2e-3)
    ch = LandMobileSatellite("suburban", 60.0).channel(20.0, speed=10.0, seed=1)
    assert ch.shape[1:] == (1, 1, 1) and ch.times[-1] == pytest.approx(2.0, abs=0.01)
    fspl = 20 * lg(4 * np.pi * ch.delays[0, 0] * 2.2e9)
    assert np.median(ch.received_power_db()) == pytest.approx(-fspl, abs=15)


@pytest.mark.parametrize("family", ["DenseUrban", "Rural"])
def test_satellite_los_delay_spread_follows_the_table(family):
    """At K factors of 20 dB and more the drawn delay spread is met, direct path included."""
    sc = get_scenario("Jaeckel2020_NTN_" + family)
    tx = pg.Transmitter(position=ntn.satellite_position(20.0, altitude_m=600e3))
    rx = pg.Receiver(position=np.array([0, 0, 1.5]))
    ds = [np.log10(pg.Simulation(sc, fc=2e9, seed=s)._segment(
        tx, rx, np.arange(1), np.random.default_rng(s), 2e6, force_state="LOS")
        ["channel"].rms_delay_spread()) for s in range(120)]
    x, _, z = tx.position
    p = sc.params("LOS", 2.0, float(np.hypot(x, tx.position[1])), 1.5, z)
    assert np.median(ds) == pytest.approx(p.mu["DS"], abs=3 * 1.25 * p.sigma["DS"] / np.sqrt(120) + 0.05)


def test_device_to_device():
    from propagon.scenarios.d2d import winner_plus_b1
    sc = get_scenario("D2D-Urban")
    d = 100.0
    nlos = (44.9 - 6.55 * lg(1.5)) * 2 + 5.83 * lg(1.5) + 14.78 + 34.97 * lg(2.0)     # R1-131923
    assert winner_plus_b1(d, 2.0, False) == pytest.approx(nlos)
    assert sc.pathloss(d, d, 1.5, 1.5, 2.0, False)[0] == pytest.approx(nlos - 5)
    # 700 MHz follows the 20 lg(f) rule of TR 36.843 note a (from the 1.5 GHz band edge)
    assert (winner_plus_b1(d, 1.5, False) - winner_plus_b1(d, 0.7, False)
            == pytest.approx(20 * lg(1.5 / 0.7)))
    bp = 4 * 0.8 ** 2 * 2e9 / 3e8
    assert winner_plus_b1(bp * 0.999, 2.0, True) == pytest.approx(winner_plus_b1(bp * 1.001, 2.0, True), abs=0.1)
    dd = np.linspace(3, 500, 50)
    free = 20 * lg(4 * np.pi * dd * 2e9 / 299792458.0)
    for los in (True, False):
        assert np.all(sc.pathloss(dd, dd, 1.5, 1.5, 2.0, los)[0] >= free - 1e-9)
    for st in ("LOS", "NLOS", "O2I"):
        p = sc.params(st, 2.0, d, 1.5, 1.5)
        assert p.mu["ASD"] == p.mu["ASA"] and p.c_asd == p.c_asa
        assert np.allclose(p.corr, p.corr.T) and np.linalg.eigvalsh(p.corr).min() > -0.2
    from propagon.layout import Track
    tx = pg.Transmitter(track=Track.linear(np.array([0, 0, 1.5]), 90, 5, 10))
    rx = pg.Receiver(track=Track.linear(np.array([60.0, 20.0, 1.5]), 0, 5, 10))
    ch = pg.Simulation(sc, fc=2e9, seed=3).run(tx, rx)
    assert np.isfinite(ch.coeff).all() and ch.shape[0] == 51
    sim = pg.Simulation(sc, fc=2e9, seed=3)
    ls = sim.large_scale(pg.Transmitter(position=[0, 0, 1.5]),
                         pg.Receiver(position=[60.0, 0, 1.5], indoor=True, d2d_in=10.0))
    extra = float(ls["loss_db"][0] - ls["pathloss_db"][0] + ls["lsp"]["SF"])
    assert extra in (pytest.approx(25.0), pytest.approx(23.8))
