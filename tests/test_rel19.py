"""Rel-19 (TR 38.901 V19) additions: SMa, O2I updates, cluster-number and
polarization power variability, frequency-range warnings."""
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon.clusters import polarization_powers
from propagon.scenarios import SMa, car_loss, material_loss, o2i_loss

C = 299_792_458.0


def test_sma_pathloss_formulas():
    s = SMa()
    fc, hb, hu = 7.0, 35.0, 1.5
    d_bp = 2 * np.pi * hb * hu * fc * 1e9 / C
    d = np.array([50.0, d_bp - 1, d_bp + 1, 1.3 * d_bp])
    d3 = np.hypot(d, hb - hu)
    pl, sf = s.pathloss(d, d3, hb, hu, fc, np.ones(4, bool))
    h = 10.0
    pl1 = lambda x: (20 * np.log10(40 * np.pi * x * fc / 3) + min(0.03 * h ** 1.72, 10) * np.log10(x)
                     - min(0.044 * h ** 1.72, 14.77) + 0.002 * np.log10(h) * x)
    assert pl[0] == pytest.approx(pl1(d3[0]))
    assert pl[3] == pytest.approx(pl1(d_bp) + 40 * np.log10(d3[3] / d_bp))
    assert list(sf) == [4.0, 4.0, 6.0, 6.0]
    # NLOS (Table 7.4.1-1 with h = W = 10 m), hand-evaluated at 1 km, 7 GHz
    pln, sfn = s.pathloss(np.array([1000.0]), np.array([1000.0]), hb, hu, fc, np.array([False]))
    w = 10.0
    ref = (161.04 - 7.1 * np.log10(w) + 7.5 * np.log10(h) - (24.37 - 3.7 * (h / hb) ** 2) * np.log10(hb)
           + (43.42 - 3.1 * np.log10(hb)) * (np.log10(1000.0) - 3) + 20 * np.log10(fc)
           - (3.2 * np.log10(11.75 * hu) ** 2 - 4.97))
    assert pln[0] == pytest.approx(ref) and sfn[0] == 8.0


def test_sma_los_probability():
    d, hu, hb = 200.0, 1.5, 35.0
    for veg, rv in (("none", 0.0), ("sparse", 0.1), ("dense", 0.2)):
        inv_k = (-np.log(0.98) / 30 * (20 - hu) / (hb - hu)
                 - np.log(0.82) / 30 * (8 - hu) / (hb - hu)
                 - np.log(1 - rv) / 30 * (15 - hu) / (hb - hu))
        assert SMa(veg).los_probability(d, hu, hb) == pytest.approx(np.exp(-d * inv_k))
    assert SMa().los_probability(8.0, hu, hb) == 1.0
    assert SMa("dense").los_probability(300, hu, hb) < SMa("none").los_probability(300, hu, hb)


def test_sma_zod_offset():
    s = SMa()
    assert s.params("NLOS", 7, 100, 4.5, 35).zod_offset == 0.0
    off = s.params("NLOS", 7, 100, 1.5, 35).zod_offset
    assert off == pytest.approx(np.rad2deg(np.arctan(31.5 / 100) - np.arctan(33.5 / 100)))


def test_o2i_models():
    rng = np.random.default_rng(0)
    assert material_loss("irr_glass", 10, 19) == pytest.approx(25.4 + 1.1)
    assert material_loss("irr_glass", 10, 18) == pytest.approx(26.0)
    n = 20000
    low_a = o2i_loss(7.0, False, np.zeros(n), rng, model="low-A")
    wall = 5 - 10 * np.log10(0.3 * 10 ** (-(2 + 1.4) / 10) + 0.7 * 10 ** (-(1.03 + 0.17 * 7) / 10))
    assert np.mean(low_a) == pytest.approx(wall, abs=0.15)
    assert np.std(low_a) == pytest.approx(4.4, abs=0.15)
    with pytest.raises(ValueError):
        o2i_loss(7.0, False, 0.0, rng, model="nope")
    c = car_loss(rng, size=n)
    assert np.mean(c) == pytest.approx(9, abs=0.15) and np.std(c) == pytest.approx(5, abs=0.15)


def test_sma_simulation_runs_and_warns_above_24ghz():
    tx = pg.Transmitter(position=(0, 0, 35))
    rx = pg.Receiver(position=(300, 40, 1.5), indoor=True, o2i_model="low-A", building="residential")
    ch = pg.Simulation("SMa", fc=10e9, seed=1).run(tx, rx)
    assert np.isfinite(ch.received_power_db()).all()
    with pytest.warns(pg.ExtrapolationWarning):
        pg.Simulation("SMa", fc=28e9)
    with pytest.warns(pg.ExtrapolationWarning):
        pg.Simulation("RMa", fc=10e9)
    with pytest.raises(ValueError):
        pg.Simulation("UMa", fc=7e9, seed=1).run(
            tx, pg.Receiver(position=(100, 0, 1.5), indoor=True, o2i_model="low-A"))


def test_cluster_variability():
    tx = pg.Transmitter(position=(0, 0, 25))
    counts = set()
    for k in range(30):
        rx = pg.Receiver(position=(150 + 7 * k, 80, 1.5), name=f"u{k}")
        sim = pg.Simulation("UMa", fc=7e9, seed=k, n_clusters="random")
        ls = sim.large_scale(tx, rx)
        lo, hi = pg.get_scenario("UMa").cluster_range[ls["state"]]
        assert lo <= ls["params"].n_clusters <= hi
        counts.add(ls["params"].n_clusters)
    assert len(counts) > 3
    sim = pg.Simulation("UMi", fc=7e9, seed=1, n_clusters=7)
    ch = sim.run(tx, pg.Receiver(position=(120, 30, 1.5)))
    assert ch.n_paths <= 7 + 4 + 1  # two strongest split into 3 sub-clusters, +LOS
    with pytest.raises(ValueError):
        pg.Simulation("RMa", seed=1, n_clusters="random").large_scale(tx, pg.Receiver(position=(500, 0, 1.5)))


def test_polarization_power_variability_normalisation():
    rng = np.random.default_rng(1)
    kappa = 10 ** (rng.normal(8, 4, 200000) / 10)
    eta = polarization_powers(kappa, rng)
    total = eta[:, 0] + eta[:, 3] + (eta[:, 1] + eta[:, 2]) / kappa
    assert np.allclose(total, 2 + 2 / kappa)   # eq. 7.6-62: ray power preserved exactly
    q = 10 * np.log10(eta[:, 0] / eta[:, 3])
    assert np.std(q) == pytest.approx(3 * np.sqrt(2), rel=0.05)


def test_polarization_variability_in_channel():
    tx = pg.Transmitter(position=(0, 0, 25), array=pg.AntennaArray(1, 1, "X", "3gpp", fc=7e9))
    rx = pg.Receiver(position=(200, 50, 1.5), array=pg.AntennaArray(1, 1, "X", "omni", fc=7e9))
    a = pg.Simulation("UMa", fc=7e9, seed=4).run(tx, rx)
    b = pg.Simulation("UMa", fc=7e9, seed=4, polarization_variability=True).run(tx, rx)
    assert a.coeff.shape == b.coeff.shape
    assert not np.allclose(a.coeff, b.coeff)
    # total power stays the same on average (within a few dB for one link)
    assert abs(a.received_power_db().mean() - b.received_power_db().mean()) < 6


def test_release_selection_by_name():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert pg.Simulation("UMa", release=18).scenario.release == 18
    assert pg.Simulation("UMa").scenario.release == 19
    with pytest.raises(ValueError):
        pg.get_scenario("UMa", release=17)


def test_handheld_element_pattern():
    from propagon.antenna import ELEMENT_PATTERNS
    g = ELEMENT_PATTERNS["handheld"]
    assert 10 * np.log10(g(np.pi / 2, 0.0)) == pytest.approx(5.3)
    # 3 dB down at half the 125 deg beamwidth
    assert 10 * np.log10(g(np.pi / 2, np.deg2rad(62.5))) == pytest.approx(5.3 - 3.0)
    assert 10 * np.log10(g(np.pi / 2, np.pi)) == pytest.approx(5.3 - 22.5)


def test_stochastic_sns_factors():
    arr = pg.AntennaArray(8, 16, "V", "omni", fc=7e9)
    sns = pg.StochasticSNS()
    rng = np.random.default_rng(3)
    hit, frac = 0, []
    for _ in range(300):
        a = sns.factors(arr, np.array([0.0, -3.0, -10.0, -20.0]), "UMa", rng)
        assert a.shape == (4, arr.n_elements) and np.all((a > 0) & (a <= 1))
        for row in a:
            if row.min() < 1:
                hit += 1
                frac.append(np.mean(row == 1.0))
    # about mu = 0.56 of the clusters are visibility-limited in UMa
    assert hit / 1200 == pytest.approx(0.56, abs=0.06)
    # visible share ~ V_n (B = 0.45 plus up to A = 0.15), allowing for element quantisation
    assert 0.3 < np.mean(frac) < 0.75
    with pytest.raises(ValueError):
        sns.factors(arr, np.zeros(2), "Foo", rng)


def test_stochastic_sns_in_channel():
    arr = pg.AntennaArray(4, 16, "V", "omni", fc=7e9)
    tx = pg.Transmitter(position=(0, 0, 25), array=arr)
    rx = pg.Receiver(position=(150, 60, 1.5))
    a = pg.Simulation("UMa", fc=7e9, seed=2).run(tx, rx)
    b = pg.Simulation("UMa", fc=7e9, seed=2, visibility=pg.StochasticSNS()).run(tx, rx)
    pa = np.sum(np.abs(a.coeff[0]) ** 2, axis=(0, 2))
    pb = np.sum(np.abs(b.coeff[0]) ** 2, axis=(0, 2))
    assert np.all(pb <= pa * (1 + 1e-9))


def test_grip_attenuation():
    rng = np.random.default_rng(0)
    L = pg.grip_attenuation_db([1, 3, 5, 7], 7e9, usage="dual_hand")
    assert list(L) == [11.0, 10.5, 1.5, 1.3]
    assert list(pg.grip_attenuation_db([4, 8], 15e9, usage="one_hand")) == [3.6, 1.0]
    with pytest.raises(ValueError):
        pg.grip_attenuation_db([1], 0.8e9, usage="one_hand")
    with pytest.raises(ValueError):
        pg.grip_attenuation_db([1], 11e9, usage="one_hand")
    zeros = sum(not pg.grip_attenuation_db([1, 7], 3e9, rng).any() for _ in range(2000))
    assert zeros / 2000 == pytest.approx(0.1, abs=0.03)
    def power(loss):
        rx = pg.Receiver(position=(100, 0, 1.5), array=pg.AntennaArray(1, 2, "V", "omni"),
                         element_loss_db=loss)
        ch = pg.Simulation("UMi", fc=7e9, seed=1).run(pg.Transmitter(position=(0, 0, 10)), rx)
        return np.sum(np.abs(ch.coeff[0]) ** 2, axis=(1, 2))
    ratio = 10 * np.log10(power(None) / power([0.0, 10.0]))
    assert ratio == pytest.approx([0.0, 10.0], abs=1e-6)


def test_near_field_3gpp_scatterer_distances():
    tx = pg.Transmitter(position=(0, 0, 25), array=pg.AntennaArray(1, 64, "V", "omni", fc=7e9))
    rx = pg.Receiver(position=(120, 40, 1.5))
    sim = pg.Simulation("UMa", fc=7e9, seed=5, spherical_waves=True, near_field="3gpp")
    ch = sim.run(tx, rx)
    assert np.isfinite(ch.coeff).all()
    with pytest.raises(ValueError):
        pg.Simulation("SMa", near_field="3gpp")
    with pytest.raises(ValueError):
        pg.Simulation("UMa", near_field="exact")
