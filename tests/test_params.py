"""Parameter tables, generic path-loss models, table-driven scenarios and the
v1.3 simulation settings (QuaDRiGa-parity milestone P1)."""
import math
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import pathloss as plm
from propagon.calibration import run_calibration
from propagon.params import ScenarioParameters, from_json, parse_conf
from propagon.scenarios.generic import (GenericScenario, bundled_scenario, list_families,
                                        list_tables)

C = 299_792_458.0

CONF = """
% Test table written for Propagon's own tests
% See: unit test
ShortName =   T1        % short name
DS_mu =       -7.0      % log10(s)
DS_sigma =    0.3
DS_gamma =    -0.1
DS_omega =    1
DS_epsilon =  0.05
DS_zeta =     0.02
DS_alpha =    -0.03
DS_delta =    0.01
DS_kappa =    0.02
DS_tau =      0.03
DS_beta =     0.04
KF_mu =       Inf
SF_sigma =    4
ds_kf =       -0.4      % lower-case pair
asD_ds =      0.4
DS_SF =       -0.5
GR_epsilon =  5+0.3j
SubpathMethod = legacy
PL_model =    logdist
PL_A =        20
"""


def test_parse_conf_values_and_correlation_keys():
    t = parse_conf(CONF, name="T1")
    assert t.source == "unit test"
    assert t["ShortName"] == "T1"
    assert t["KF_mu"] == math.inf
    assert t["GR_epsilon"] == complex(5, 0.3)
    assert t["SubpathMethod"] == "legacy"
    corr = t.correlation(("DS", "KF", "SF", "AS_D"))
    assert corr[0, 1] == pytest.approx(-0.4)
    assert corr[0, 2] == pytest.approx(-0.5)
    assert corr[0, 3] == pytest.approx(0.4)
    assert np.allclose(corr, corr.T)
    assert t.pathloss == {"model": "logdist", "A": 20}


def test_lsp_dependency_formula():
    t = parse_conf(CONF)
    f, d, h, a = 3.5, 200.0, 25.0, 0.2
    mu, s = t.lsp_moments("DS", f, d, h, a)
    lf, ld, lh, la = math.log10(1 + f), math.log10(d), math.log10(h), math.log10(a)
    assert mu == pytest.approx(-7.0 - 0.1 * lf + 0.05 * ld + 0.02 * lh - 0.03 * la)
    assert s == pytest.approx(0.3 + 0.01 * lf + 0.02 * ld + 0.03 * lh + 0.04 * la)
    m_arr, s_arr = t.lsp_moments("DS", f, np.array([d, 2 * d]), h, a)
    assert m_arr[0] == pytest.approx(mu) and s_arr.shape == (2,)


def test_esd_distance_law_and_floor():
    t = ScenarioParameters(dict(ES_D_mu=0.75, ES_D_mu_A=-2.1, ES_D_mu_min=-0.5))
    assert t.lsp_moments("ES_D", 3.5, 100.0)[0] == pytest.approx(0.75 - 0.21)
    assert t.lsp_moments("ES_D", 3.5, 5000.0)[0] == pytest.approx(-0.5)


def test_conf_and_json_round_trip(tmp_path):
    t = parse_conf(CONF, name="T1")
    t2 = parse_conf(t.write_conf())
    t3 = from_json(t.to_json())
    for other in (t2, t3):
        for k, v in t.values.items():
            assert other[k] == v, k
    t.to_json(tmp_path / "x.json")
    t.write_conf(tmp_path / "x.conf", write_defaults=True)
    assert pg.params.load(tmp_path / "x.json")["DS_mu"] == -7.0
    assert pg.params.load(tmp_path / "x.conf")["NumSubPaths"] == 20


# --------------------------------------------------------------------------- path loss
def test_logdist_is_free_space():
    d = np.array([10.0, 1000.0])
    pl, _ = plm.evaluate({"model": "logdist", "A": 20, "B": 20 * math.log10(4e9 * math.pi / C),
                          "C": 20}, d, d, 25, 1.5, 3.5)
    assert np.allclose(pl, 20 * np.log10(4 * np.pi * d * 3.5e9 / C))


def test_dual_slope_and_nlos_match_38901_uma():
    uma = pg.scenarios.UMa(release=18)
    tab = bundled_scenario("3GPP_38.901_UMa")
    d2d = np.linspace(20, 4000, 300)
    d3d = np.hypot(d2d, 23.5)
    for los in (True, False):
        ref, _ = uma.pathloss(d2d, d3d, 25.0, 1.5, 6.0, los)
        got, sf = tab.pathloss(d2d, d3d, 25.0, 1.5, 6.0, np.full(d2d.shape, los))
        assert np.allclose(got, ref, atol=1e-6)
        assert np.allclose(sf, 4.0 if los else 6.0)


def test_dual_and_triple_slope_continuity():
    p = dict(model="triple_slope", A1=20, A2=25, A3=40, B=30, C=20, E1=5.0, E2=40.0,
             hE1=0.0, hE2=0.0, sig1=1, sig2=2, sig3=3)
    bp1 = 5.0 * 25 * 1.5 * 3.5
    bp2 = 40.0 * 25 * 1.5 * 3.5
    for bp in (bp1, bp2):
        d = np.array([bp - 1e-6, bp + 1e-6])
        pl, sf = plm.evaluate(p, d, np.hypot(d, 23.5), 25.0, 1.5, 3.5)
        assert abs(pl[1] - pl[0]) < 1e-3
    _, sf = plm.evaluate(p, np.array([10.0, bp1 + 1, bp2 + 1]), np.array([30, bp1, bp2]),
                         25.0, 1.5, 3.5)
    assert list(sf) == [1, 2, 3]


def test_satellite_law_with_absorption():
    p = dict(model="satellite", A=20, B=32.45, C=20, D=-5, usePLa=1)
    el = np.deg2rad(30.0)
    pl, _ = plm.evaluate(p, 0.0, 1e6, 600e3, 1.5, 20.0, el)
    ref = 20 * 6 + 32.45 + 20 * math.log10(20) - 5 * math.log10(el)
    ref += pg.zenith_attenuation_db(20.0) / math.sin(el)
    assert float(pl) == pytest.approx(ref)


# --------------------------------------------------------------------------- scenarios
def _link(d=100.0):
    return pg.Transmitter([0.0, 0.0, 25.0]), pg.Receiver(position=[d, 0.0, 1.5])


def test_freespace_losonly_null():
    tx, rx = _link()
    d = math.hypot(100.0, 23.5)
    ch = pg.Simulation("Freespace", fc=3.5e9, atmosphere=None).run(tx, rx)
    assert ch.shape == (1, 1, 1, 1)
    assert -20 * math.log10(abs(ch.coeff[0, 0, 0, 0])) == pytest.approx(
        20 * math.log10(4 * math.pi * d * 3.5e9 / C), abs=1e-6)
    ch = pg.Simulation("LOSonly", fc=3.5e9, atmosphere=None).run(tx, rx)
    assert abs(ch.coeff[0, 0, 0, 0]) == pytest.approx(1.0)
    ch = pg.Simulation("Null", fc=3.5e9).run(tx, rx)
    assert np.all(ch.coeff == 0)


def test_bundled_tables_listed_and_loadable():
    assert "3GPP_38.901_UMa_LOS" in list_tables()
    assert {"3GPP_38.901_UMa", "3GPP_38.901_UMi", "3GPP_38.901_Indoor"} <= set(list_families())
    for fam in list_families():
        sc = pg.get_scenario(fam)
        assert isinstance(sc, GenericScenario)
        ch = pg.Simulation(sc, fc=6e9, seed=4).run(*_link(60.0))
        assert np.isfinite(ch.coeff).all()


def test_scenario_from_files_and_objects(tmp_path):
    t = parse_conf(CONF, name="T1")
    p = tmp_path / "T1_LOS.conf"
    t.write_conf(p)
    for spec in (str(p), p, t, {"LOS": t}):
        sc = pg.get_scenario(spec)
        assert isinstance(sc, GenericScenario)
        assert float(sc.los_probability(100.0, 1.5)) == 1.0


def test_generic_los_probability_options():
    a = pg.params.ScenarioParameters({"KF_mu": 9.0}, name="a")
    b = pg.params.ScenarioParameters({}, name="b")
    assert float(GenericScenario({"LOS": a, "NLOS": b}).los_probability(50, 1.5)) == 0.5
    assert float(GenericScenario({"LOS": a, "NLOS": b}, 0.2).los_probability(50, 1.5)) == 0.2
    uma = pg.scenarios.UMa()
    g = GenericScenario({"LOS": a, "NLOS": b}, "UMa")
    assert np.allclose(g.los_probability([30, 300], 1.5), uma.los_probability([30, 300], 1.5))
    with pytest.raises(ValueError):
        GenericScenario({"FOO": a})


@pytest.mark.parametrize("scen,family", [("UMa", "3GPP_38.901_UMa"),
                                         ("UMi", "3GPP_38.901_UMi")])
def test_generic_tables_reproduce_builtin_calibration(scen, family):
    """The bundled tables give the same 38.901 calibration statistics as the
    hand-coded scenario (Rel-18 tables), apart from the terms the generic form
    approximates (UMa random h_E, UT-height terms)."""
    a = run_calibration(scen, fc=6e9, n_ue=400, seed=5, release=18)
    b = run_calibration(scen, fc=6e9, n_ue=400, seed=5, release=18,
                        scenario_object=bundled_scenario(family))
    assert abs(np.median(a.coupling_loss) - np.median(b.coupling_loss)) < 1.0
    assert abs(np.median(a.geometry) - np.median(b.geometry)) < 0.5
    for m in ("ds", "asd", "asa", "zsa"):
        x, y = np.median(getattr(a, m)), np.median(getattr(b, m))
        assert abs(x - y) <= 0.05 * x, m
    assert abs(np.median(a.zsd) - np.median(b.zsd)) < 0.6


# --------------------------------------------------------------------------- settings
def test_relative_delays_put_los_at_zero():
    tx, rx = _link()
    sim = pg.Simulation("UMa", fc=3.5e9, seed=1, absolute_delays=False)
    ch = sim.run(tx, rx)
    ref = pg.Simulation("UMa", fc=3.5e9, seed=1).run(tx, rx)
    los_delay = math.hypot(100, 23.5) / C
    assert np.allclose(ch.delays, ref.delays - los_delay)
    if ch.los:
        assert ch.delays[0, 0] == pytest.approx(0.0, abs=1e-15)


def test_zero_initial_phases():
    tx, rx = _link()
    ch = pg.Simulation("UMa", fc=3.5e9, seed=1, random_initial_phase=False).run(tx, rx)
    assert np.all(ch.clusters.phases == 0)
    ch2 = pg.Simulation("UMa", fc=3.5e9, seed=1).run(tx, rx)
    assert np.any(ch2.clusters.phases != 0)
    assert np.allclose(ch.clusters.aoa, ch2.clusters.aoa)   # same random stream otherwise


def test_3gpp_baseline_mode_freezes_geometry():
    tx = pg.Transmitter([0.0, 0.0, 25.0])
    tr = pg.Track.linear([100.0, 0.0, 1.5], heading=90.0, distance=5.0, n_snapshots=51)
    rx = pg.Receiver(track=tr)
    sim = pg.Simulation("UMi", fc=3.5e9, seed=2, use_3gpp_baseline=True, atmosphere=None)
    ch = sim.run(tx, rx)
    assert np.allclose(ch.delays, ch.delays[:1])                 # delays fixed
    assert np.allclose(ch.loss_db, ch.loss_db[0])                # LSPs frozen
    rel = pg.Simulation("UMi", fc=3.5e9, seed=2, use_3gpp_baseline=True, atmosphere=None,
                        absolute_delays=False).run(tx, rx)
    assert np.allclose(rel.delays, rel.delays[:1])              # still fixed, relative
    assert np.allclose(rel.delays[0], ch.delays[0] - ch.delays[0].min())
    # a single path: constant amplitude, phase rotating at the LOS Doppler shift
    fs = pg.Simulation("Freespace", fc=3.5e9, use_3gpp_baseline=True, atmosphere=None)
    c = fs.run(tx, rx).coeff[:, 0, 0, 0]
    assert np.allclose(np.abs(c), np.abs(c[0]))
    u = np.array([0.0, 0.0, 25.0]) - tr.positions[0]
    u /= np.linalg.norm(u)
    k0 = 2 * np.pi * 3.5e9 / C
    expect = k0 * (tr.positions - tr.positions[0]) @ u        # path gets shorter
    assert np.allclose(np.unwrap(np.angle(c / c[0])), expect, atol=1e-9)
    with pytest.raises(ValueError):
        pg.Simulation("UMi", use_3gpp_baseline=True, spherical_waves=True)
    long = pg.Receiver(track=pg.Track.linear([100.0, 0, 1.5], distance=30.0, n_snapshots=4))
    with pytest.warns(UserWarning, match="10 m"):
        sim.run(tx, long, segment_length=None)


def test_sample_density_and_track_resampling():
    sim = pg.Simulation("UMa", fc=3e9)
    assert sim.samples_per_meter == pytest.approx(2 * 3e9 * 2.5 / C)
    sd = sim.set_speed(36.0, 1e-3)      # 10 m/s sampled every ms -> 100 samples/m
    assert sim.samples_per_meter == pytest.approx(100.0)
    assert sd == pytest.approx(C / (2 * 3e9 * 10 * 1e-3))
    tr = pg.Track.from_waypoints([[0, 0, 1.5], [10, 0, 1.5], [10, 10, 1.5]], spacing=5.0)
    assert tr.length == pytest.approx(20.0)
    rs = tr.resample(sim.samples_per_meter)
    assert rs.n_snapshots == 2001
    assert np.allclose(np.diff(rs.distances), 0.01)
    assert np.allclose(rs.positions[-1], [10, 10, 1.5])


def test_checksum_tracks_settings():
    a = pg.Simulation("UMa", fc=3.5e9, seed=1)
    b = pg.Simulation("UMa", fc=3.5e9, seed=1)
    assert a.checksum() == b.checksum()
    assert a.checksum() != pg.Simulation("UMa", fc=3.5e9, seed=2).checksum()
    assert a.checksum() != pg.Simulation("UMa", fc=3.5e9, seed=1,
                                         absolute_delays=False).checksum()


def test_run_many_progress(capsys):
    sim = pg.Simulation("Freespace", fc=3.5e9)
    txs = [pg.Transmitter([0, 0, 25]), pg.Transmitter([50, 0, 25])]
    rxs = [pg.Receiver(position=[100, 0, 1.5])]
    out = sim.run_many(txs, rxs, progress=True)
    assert len(out) == 1 and len(out[0]) == 2
    assert "2/2" in capsys.readouterr().err


def test_generic_runs_with_tracks_and_segments():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = pg.Simulation("3GPP_38.901_UMi", fc=3.5e9, seed=3)
    tr = pg.Track.linear([60.0, 0, 1.5], heading=90.0, distance=60.0, spacing=0.5)
    ch = sim.run(pg.Transmitter([0, 0, 10.0]), pg.Receiver(track=tr), segment_length=20.0)
    assert len(ch.segments) >= 3
    assert np.isfinite(ch.coeff).all()
