"""TR 36.777 Annex B aerial links (UMa-AV, UMi-AV, RMa-AV) and ISAC UAV targets."""
import math

import numpy as np
import pytest

from propagon.isac import ISACSimulation, SensingNode, SensingTarget
from propagon.scenarios import get_scenario
from propagon.scenarios.tr36777 import K_AERIAL_DB, RMaAV, SMaAV, UEAerial, UMaAV, UMiAV, aerial_scenario

C = 299_792_458.0


def test_los_probability_uma_av():
    sc = UMaAV()
    h, d = 30.0, 200.0
    p1 = 4300 * math.log10(h) - 3800
    d1 = max(460 * math.log10(h) - 700, 18.0)
    assert sc.los_probability(d, h) == pytest.approx(d1 / d + math.exp(-d / p1) * (1 - d1 / d))
    assert sc.los_probability(d, h) == pytest.approx(0.9314, abs=1e-4)
    assert sc.los_probability(10.0, h) == 1.0                    # d2D <= d1
    assert sc.los_probability(3000.0, 150.0) == 1.0              # above 100 m: always LOS
    # up to 22.5 m: the terrestrial UMa model
    assert sc.los_probability(200.0, 1.5) == pytest.approx(float(get_scenario("UMa").los_probability(200.0, 1.5)))


def test_los_probability_umi_rma_av():
    h, d = 50.0, 300.0
    p1 = 233.98 * math.log10(h) - 0.95
    d1 = max(294.05 * math.log10(h) - 432.94, 18.0)
    assert UMiAV().los_probability(d, h) == pytest.approx(d1 / d + math.exp(-d / p1) * (1 - d1 / d))
    h, d = 20.0, 2000.0
    p1 = max(15021 * math.log10(h) - 16053, 1000.0)
    d1 = max(1350.8 * math.log10(h) - 1602, 18.0)
    assert RMaAV().los_probability(d, h) == pytest.approx(d1 / d + math.exp(-d / p1) * (1 - d1 / d))
    assert RMaAV().los_probability(5000.0, 60.0) == 1.0          # above 40 m


def test_pathloss_and_shadowing():
    fc, d3, h = 4.0, 300.0, 100.0
    pl, sf = UMaAV().pathloss(290.0, d3, 25.0, h, fc, True)
    assert float(pl) == pytest.approx(28 + 22 * math.log10(d3) + 20 * math.log10(fc))
    assert float(sf) == pytest.approx(4.64 * math.exp(-0.0066 * h))
    pl, sf = UMaAV().pathloss(290.0, d3, 25.0, h, fc, False)
    assert float(pl) == pytest.approx(-17.5 + (46 - 7 * math.log10(h)) * math.log10(d3)
                                      + 20 * math.log10(40 * math.pi * fc / 3))
    assert float(sf) == 6.0
    # UMi-AV LOS is at least free space; NLOS at least LOS
    pl_l, sf_l = UMiAV().pathloss(100.0, 120.0, 10.0, 60.0, fc, True)
    fspl = 20 * math.log10(4 * math.pi * 120.0 * fc * 1e9 / C)
    assert float(pl_l) >= fspl - 1e-9
    pl_n, sf_n = UMiAV().pathloss(100.0, 120.0, 10.0, 60.0, fc, False)
    assert float(pl_n) >= float(pl_l) and float(sf_n) == 8.0
    assert float(sf_l) == pytest.approx(max(5 * math.exp(-0.01 * 60.0), 2.0))
    pl, sf = RMaAV().pathloss(1000.0, 1000.5, 35.0, 30.0, fc, True)
    assert float(pl) == pytest.approx(max(23.9 - 1.8 * math.log10(30.0), 20.0) * math.log10(1000.5)
                                      + 20 * math.log10(40 * math.pi * fc / 3))
    assert float(sf) == pytest.approx(4.2 * math.exp(-0.0046 * 30.0))
    # terrestrial heights fall back to TR 38.901
    pl_t, _ = UMaAV().pathloss(200.0, 201.0, 25.0, 1.5, fc, True)
    ref, _ = get_scenario("UMa").pathloss(200.0, 201.0, 25.0, 1.5, fc, True)
    assert float(pl_t) == pytest.approx(float(ref))


def test_k_factor_alternative_3():
    sc = UMaAV()
    p = sc.params("LOS", 4.0, 200.0, 100.0, 25.0)
    assert p.mu["K"] == K_AERIAL_DB == 15.0 and p.sigma["K"] == 0.0
    t = sc.params("LOS", 4.0, 200.0, 1.5, 25.0)                   # terrestrial UE: 38.901 UMa K
    assert t.mu["K"] == get_scenario("UMa").params("LOS", 4.0, 200.0, 1.5, 25.0).mu["K"]
    ref = get_scenario("UMa").params("LOS", 4.0, 200.0, 100.0, 25.0)
    assert p.mu["DS"] == ref.mu["DS"]                             # every other parameter reused


def test_aerial_scenario():
    assert isinstance(aerial_scenario(get_scenario("UMa")), UMaAV)
    assert isinstance(aerial_scenario(get_scenario("UMi")), UMiAV)
    assert isinstance(aerial_scenario(get_scenario("RMa")), RMaAV)
    with pytest.raises(NotImplementedError):
        aerial_scenario(get_scenario("InH-Office-Open"))
    sma = aerial_scenario(get_scenario("SMa-DenseVegetation"))
    assert isinstance(sma, SMaAV) and sma.vegetation == get_scenario("SMa-DenseVegetation").vegetation


def test_isac_uav_target_monostatic():
    fc = 4e9
    sim = ISACSimulation("UMa", fc, seed=3)
    trp = SensingNode([0.0, 0.0, 25.0], "trp")
    tg = SensingTarget([180.0, 0.0, 125.0], "uav-small", velocity=(-20.0, 0.0, 0.0))   # above 100 m: LOS
    ch = sim.run(trp, None, [tg], background=False)
    p = np.sum(np.abs(ch.coeff[0]) ** 2, axis=(0, 1))
    k = int(np.argmax(p))
    r = math.hypot(180.0, 100.0)
    assert ch.delays[k] * C / 2 == pytest.approx(r, abs=0.05)                 # LOS echo at the range
    assert ch.doppler[k] == pytest.approx(2 * 20.0 * (180.0 / r) * fc / C, rel=1e-3)   # approaching: +2 v_r / lambda
    assert ch.info["links"][0]["los_tx"]
    assert isinstance(sim._aerial, UMaAV)
    ue = sim.run(SensingNode([0.0, 0.0, 1.5], "ue"), None, [tg], background=False)   # UE-UAV: UMi-AV, h_BS 1.5 m
    r = math.hypot(180.0, 123.5)
    assert np.min(np.abs(ue.delays * C / 2 - r)) < 0.05
    assert isinstance(sim._ue_aerial, UEAerial)
