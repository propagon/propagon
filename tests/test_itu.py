"""ITU-R terrain, clutter, building and aeronautical models (v2.20).

The full comparison with the validation files of ITU-R Study Group 3 (658
terrain cases, 50 tables of aircraft links) is ``tools/validate_itu.py``; the
reference numbers below are single results of those files on flat profiles."""
import numpy as np
import pytest

from propagon import itu


@pytest.mark.parametrize("f, p, n, d, lat, dn, n0, clutter, expect", [
    (2.0, 50.0, 101, 100.0, 51.35, 42.496465, 326.521892, None, 194.24974628),
    (10.0, 50.0, 101, 100.0, 51.35, 42.496465, 326.521892, None, 210.86331887),
    (2.0, 0.02, 101, 100.0, 51.35, 42.496465, 326.521892, None, 133.78691028),
    (0.25, 50.0, 501, 5.0, 51.18, 42.531260, 326.678815, 25.0, 138.09011409),
])
def test_p452_reproduces_itu_validation_results(f, p, n, d, lat, dn, n0, clutter, expect):
    c = np.zeros(n)
    if clutter:
        c[2:6] = c[-6:-2] = clutter
    prof = itu.PathProfile(np.round(np.linspace(0, d, n), 6), np.zeros(n), c)
    r = itu.p452(prof, f * 1e9, 10, 10, p, "V", 20, 5, dn, n0, lat, 1013.0, 288.15)
    assert r.loss == pytest.approx(expect, abs=1e-3)


def test_p1812_behaviour():
    prof = itu.PathProfile.flat(30.0, 301, clutter="open")
    L = [itu.p1812(prof, 700e6, 100, h, latitude=50).loss for h in (1.5, 10, 30)]
    assert L[0] > L[1] > L[2] > itu.p1812(prof, 700e6, 100, 30).free_space - 3
    t = [itu.p1812(prof, 700e6, 100, 10, p).loss for p in (1, 10, 50)]
    assert t[0] <= t[1] <= t[2]
    q = [itu.p1812(prof, 700e6, 100, 1.5, 50, x).loss for x in (10, 50, 90)]
    sig = (0.024 * 0.7 + 0.52) * 100 ** 0.28
    assert q[2] - q[1] == pytest.approx(1.2816 * sig * 0.85, rel=2e-3)         # 1.5 m above bare ground
    hill = itu.PathProfile(prof.d, 200 * np.exp(-((prof.d - 15) / 2) ** 2))
    assert itu.p1812(hill, 700e6, 100, 10).loss > t[2] + 5
    with pytest.raises(ValueError):
        itu.p1812(prof, 10e9, 100, 10)


def test_reciprocity_and_zones():
    rng = np.random.default_rng(3)
    d = np.linspace(0, 60, 121)
    h = np.abs(np.cumsum(rng.normal(0, 8, 121)))
    zone = np.where(d < 20, 0, np.where(d < 25, 1, 2))
    a = itu.PathProfile(d, h, 0.0, zone)
    b = itu.PathProfile(d, h[::-1], 0.0, zone[::-1])
    assert a.dlm == pytest.approx(19.75) and a.dtm == pytest.approx(24.75)
    assert a.omega == pytest.approx(35.25 / 60)
    assert a.coast_distance() == pytest.approx((24.75, 0.0))
    for p in (1, 50):
        x, y = itu.p1812(a, 2e9, 40, 10, p).loss, itu.p1812(b, 2e9, 10, 40, p).loss
        assert x == pytest.approx(y, abs=0.05)


def test_smooth_earth_uses_spherical_diffraction():
    prof = itu.PathProfile.flat(60.0, 601)
    r = itu.p452(prof, 2e9, 10, 10)
    ae = itu.effective_earth_radius(45)
    assert r.parts["median_diffraction"] == pytest.approx(itu.spherical_earth_loss(60, 10, 10, 2.0, ae), abs=0.6)


def test_statistical_corrections():
    # values computed by the ITU-R workbook "Clutter and BEL", fc = 1.5 GHz, h = 2 m
    assert itu.clutter_height_gain(1.5e9, 2.0, "open") == pytest.approx(16.000657644780453)
    assert itu.clutter_height_gain(1.5e9, 2.0, "suburban") == pytest.approx(20.45270257326031)
    # Fig. 2 and Fig. 3 of P.2108-2: probability of a Fresnel-clear path
    assert itu.slant_clutter_probabilities(3e9, 30, 5, "low-rise")[1] == pytest.approx(48.5, abs=1)
    assert itu.slant_clutter_probabilities(30e9, 20, 18, "high-rise")[1] == pytest.approx(51, abs=1)
    x = itu.clutter_loss_terrestrial(3.5e9, 1500.0, None, size=20000, rng=1)
    assert np.median(x) == pytest.approx(itu.clutter_loss_terrestrial(3.5e9, 1500.0), abs=0.2)
    y = itu.clutter_loss_slant(20e9, 30, None, size=20000, rng=1)
    for q in (30, 80):
        assert np.percentile(y, q) == pytest.approx(itu.clutter_loss_slant(20e9, 30, q), abs=0.6)
    assert itu.building_entry_loss(28e9) < itu.building_entry_loss(28e9, building="thermally-efficient")
    a = [itu.building_entry_loss(6e9, p) for p in (10, 50, 90)]
    assert a[0] < a[1] < a[2]


def test_p528_matches_the_itu_tables():
    # Data Tables/1,200 MHz - Lb(0.50): 10 km and 20 km terminals, printed with 0.1 dB
    r = itu.p528([60, 150, 400], 60, 20000, 1.2e9)
    assert np.allclose(r.loss, [130.1, 137.9, 148.3], atol=0.4)
    r = itu.p528([999], 1.5, 1000, 1.2e9)
    assert r.loss[0] == pytest.approx(262.7, abs=0.4) and r.region == ["troposcatter"]
    s = itu.p528(np.arange(50, 700, 50), 15, 10000, 5e9, 95).loss - itu.p528(np.arange(50, 700, 50), 15, 10000, 5e9, 5).loss
    assert np.all(s > 0)


@pytest.mark.skipif(not (itu.data.data_dir() / "p1546_tables.npz").exists(), reason="needs the P.1546 tables of ITU-R")
def test_p1546_curves():
    t = itu.field_strength_tables()
    i = list(t["distance"]).index(20)
    r = itu.p1546(20, 600e6, 75)
    assert r.field_strength[0] == pytest.approx(t[("land", 600, 50)][i, 3], abs=0.01)
    # close to Okumura-Hata up to 10 km (Annex 8)
    from propagon.empirical import okumura_hata
    d = np.array([1, 2, 5, 10.0])
    assert np.allclose(itu.p1546(d, 900e6, 30, 1.5, clutter="urban").loss, okumura_hata(d * 1e3, 900e6, 30, 1.5), atol=3.5)
