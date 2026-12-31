"""The draft study on the 6G radio, TR 38.760-1 V1.0.0: drones over suburbs, base
station antennas and power, traffic of immersive games."""
import math

import numpy as np
import pytest

from propagon.isac import ISACSimulation, SensingNode, SensingTarget, _bg_zoa_min
from propagon.scenarios.tr36777 import RMaAV, SMaAV, UEAerial, UMiAV
from propagon.scenarios.tr38901 import SMa
from propagon.system import XRTraffic, bs_antennas_38760, bs_array_38760
from propagon.system.energy import PowerModel

C = 299792458.0


def test_sma_av_formulas():
    s = SMaAV()
    d2, h = 900.0, 120.0
    d3 = math.hypot(d2, h - 35.0)
    pl, _ = s.pathloss(d2, d3, 35.0, h, 4.0, True)
    los = max(23.9 - 1.8 * math.log10(h), 20.0) * math.log10(d3) + 20 * math.log10(40 * math.pi * 4.0 / 3)
    assert float(pl) == pytest.approx(los, abs=1e-6)                       # Table A.9-2, LOS
    pn, _ = s.pathloss(d2, d3, 35.0, h, 4.0, False)
    nlos = -12 + (35 - 5.3 * math.log10(h)) * math.log10(d3) + 20 * math.log10(40 * math.pi * 4.0 / 3)
    assert float(pn) == pytest.approx(max(los, nlos), abs=1e-6)            # Table A.9-2, NLOS
    p = float(s.los_probability(d2, 25.0))                                 # Table A.9-1, 10 m < h <= 40 m
    p1 = max(15021 * math.log10(25.0) - 16053, 1000.0)
    d1 = max(1350.8 * math.log10(25.0) - 1602, 18.0)
    assert p == pytest.approx(d1 / d2 + math.exp(-d2 / p1) * (1 - d1 / d2) if d2 > d1 else 1.0, abs=1e-9)
    assert float(s.los_probability(3000.0, 200.0)) == 1.0


def test_sma_av_is_sma_near_the_ground():
    s, g = SMaAV(), SMa()
    for los in (True, False):
        a, b = s.pathloss(400.0, 401.0, 35.0, 1.5, 7.0, los), g.pathloss(400.0, 401.0, 35.0, 1.5, 7.0, los)
        assert np.allclose(a, b)
    assert float(s.los_probability(400.0, 1.5)) == pytest.approx(float(g.los_probability(400.0, 1.5)))
    assert s.params("LOS", 7.0, 400.0, 1.5, 35.0).mu == g.params("LOS", 7.0, 400.0, 1.5, 35.0).mu
    assert s.params("LOS", 4.0, 400.0, 80.0, 35.0).mu == RMaAV().params("LOS", 4.0, 400.0, 80.0, 35.0).mu


def test_link_between_a_phone_and_a_drone():
    u, m = UEAerial(), UMiAV()
    a = u.pathloss(200.0, 220.0, 10.0, 90.0, 4.0, False)                   # the height given for the BS is not used
    b = m.pathloss(200.0, 220.0, 1.5, 90.0, 4.0, False)
    assert np.allclose(a, b)
    assert float(UEAerial(sensing="RMa").los_probability(2000.0, 30.0)) == \
        pytest.approx(float(RMaAV().los_probability(2000.0, 30.0)))        # TR 38.901 Table 7.9.3-4


@pytest.mark.parametrize("scenario", ["SMa", "RMa", "UMa", "UMi"])
def test_drone_seen_from_a_phone_and_a_mast(scenario):
    sim = ISACSimulation(scenario, 4e9, seed=2)
    tg = SensingTarget([300.0, 0.0, 200.0], "uav-small")
    for node, z in ((SensingNode([0.0, 0.0, 35.0]), 35.0), (SensingNode([0.0, 0.0, 1.5], "ue"), 1.5)):
        ch = sim.run(node, None, [tg], background=False)
        assert np.min(np.abs(ch.delays * C / 2 - math.hypot(300.0, 200.0 - z))) < 0.05
        assert np.all(np.isfinite(ch.coeff))
    ch = sim.run(SensingNode([0.0, 0.0, 35.0]), SensingNode([100.0, 50.0, 1.5], "ue"), [tg])
    assert ch.n_paths > 0 and np.all(np.isfinite(ch.coeff))


def test_suburban_background_is_the_rural_one():
    out = []
    for name in ("SMa", "RMa"):
        ch = ISACSimulation(name, 4e9, seed=5).run(SensingNode([0.0, 0.0, 35.0]), None, [], background=True)
        out.append(np.sort(ch.delays))
    assert np.allclose(out[0], out[1])


def test_background_rule_of_v1960():
    assert [_bg_zoa_min("UMa", h, "height") for h in (1.5, 10, 24.9, 25, 34.9, 35)] == [0, 50, 50, 80, 80, 90]
    assert [_bg_zoa_min(s, 1.5, "scenario") for s in ("UMi", "UMa", "RMa", "InF-SH")] == [50, 80, 90, 0]
    node = SensingNode([0.0, 0.0, 25.0])
    a, b = (ISACSimulation("UMa", 6e9, seed=1, background_drop=r).run(node, None, [], background=True)
            for r in ("scenario", "height"))
    assert np.array_equal(a.coeff, b.coeff)                                # UMa at 25 m: both rules say 80 degrees
    ue = SensingNode([0.0, 0.0, 1.5], "ue")
    a, b = (ISACSimulation("UMa", 6e9, seed=1, background_drop=r).run(ue, None, [], background=True)
            for r in ("scenario", "height"))
    assert b.power_db(-1) > a.power_db(-1)                                 # a phone keeps the steep rays
    with pytest.raises(ValueError):
        ISACSimulation("UMa", 6e9, background_drop="none")


def test_power_model_around_7_ghz():
    m = PowerModel(ref_set=4)
    assert m.draft and m.p == dict(deep_sleep=1, light_sleep=31, micro_sleep=85, active_dl=530, active_ul=175)
    assert m.e == dict(light_sleep=163, deep_sleep=1075) and m.t_ms == dict(light_sleep=6, deep_sleep=50)
    assert m.reference["n_tx_ru"] == 256 and float(m.p_dl()) == pytest.approx(530)
    c = PowerModel(category=2.1, ref_set=4)
    assert c.t_ms == dict(light_sleep=100, deep_sleep=2000) and c.e == dict(light_sleep=210, deep_sleep=6300)
    assert PowerModel(category=2, ref_set=4).e == dict(light_sleep=1344, deep_sleep=31500)
    assert not PowerModel(category=2, ref_set=3).draft
    for bad in (dict(category=3), dict(ref_set=5)):
        with pytest.raises(ValueError):
            PowerModel(**bad)


def test_part_of_the_transceivers_asleep():
    m = PowerModel(ref_set=4)
    assert m.partial_sleep("micro_sleep", "deep_sleep", 1.0) == pytest.approx(85)
    assert m.partial_sleep("micro_sleep", "deep_sleep", 0.2, k=0.5) == pytest.approx(0.5 * 85 + 0.5 * (0.25 * 85 + 0.75))
    assert m.partial_sleep("micro_sleep", "light_sleep", 0.3) == m.partial_sleep("micro_sleep", "light_sleep", 0.5)
    for bad in (("deep_sleep", "micro_sleep", 0.5), ("micro_sleep", "deep_sleep", 0.0)):
        with pytest.raises(ValueError):
            m.partial_sleep(*bad)
    with pytest.raises(ValueError):
        PowerModel(ref_set=1).partial_sleep("micro_sleep", "deep_sleep", 0.5)


def test_traffic_of_games_and_uplink_video():
    g = XRTraffic("gaming", rate_mbps=300, fps=120)
    pk = g.arrivals(20, 2.0, seed=1)
    m = 300e6 / 120
    assert pk.bits.min() >= 0.25 * m and pk.bits.max() <= 3 * m and g.direction == "DL" and g.pdb_ms == 15
    assert pk.bits.mean() == pytest.approx(m, rel=0.02) and pk.bits.std() == pytest.approx(0.25 * m, rel=0.1)
    u = XRTraffic("UL-video", rate_mbps=60, fps=30)
    pk = u.arrivals(5, 1.0, seed=1)
    assert u.direction == "UL" and u.jitter is None and u.pdb_ms == 10
    assert pk.bits.max() <= 1.5 * 2e6
    assert XRTraffic("UL-video", size_model="optional").size_params() == (0.25, 0.25, 3.0)
    assert XRTraffic("VR").jitter == "baseline"
    with pytest.raises(ValueError):
        XRTraffic("gaming", size_model="optional")


def test_base_station_antennas():
    t = bs_antennas_38760("7GHz")
    assert t[1]["bs"] == [24, 16, 2] and t[1]["n_txru"] == 128 and t[1]["spacing"] == [0.5, 0.8]
    a = bs_array_38760("7GHz", 1)
    assert a.coupling.shape == (768, 128) and np.allclose(np.sum(np.abs(a.coupling) ** 2, axis=0), 1.0)
    assert bs_array_38760("4GHz", 2, "indoor").coupling.shape == (128, 32)
    with pytest.raises(NotImplementedError):
        bs_array_38760("30GHz", 1)
    for bad in (("5GHz", 1), ("7GHz", 9), ("700MHz", 1, "indoor")):
        with pytest.raises(ValueError):
            bs_array_38760(*bad)
