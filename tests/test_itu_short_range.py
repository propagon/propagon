"""Short links: Rec. ITU-R P.1238-13 (indoors) and P.1411-13 (outdoors)."""
import math

import numpy as np
import pytest

from propagon import itu
from propagon.empirical import EmpiricalRangeWarning, walfisch_ikegami

C = 299792458.0


def fs(d, fc):
    return 20 * math.log10(4 * math.pi * d * fc / C)


def test_indoor_loss():
    assert itu.p1238(10.0, 28e9) == pytest.approx(14.7 + 34.17 + 20.8 * math.log10(28), abs=1e-9)
    assert itu.p1238(10.0, 28e9, "corridor", los=False) == pytest.approx(27.8 + 28.62 + 25.4 * math.log10(28), abs=1e-9)
    assert itu.p1238(10.0, 28e9, "industrial", directional=True) == pytest.approx(18.4 + 24.6 + 24.3 * math.log10(28), abs=1e-9)
    assert itu.p1238([5.0, 20.0], 3.5e9).shape == (2,)
    with pytest.raises(ValueError):
        itu.p1238(10.0, 28e9, "conference", directional=True)
    with pytest.warns(EmpiricalRangeWarning):
        itu.p1238(100.0, 28e9)


def test_random_locations():
    d = np.full(40000, 20.0)
    x = itu.p1238(d, 28e9, los=True, rng=1)
    assert np.median(x) == pytest.approx(itu.p1238(20.0, 28e9), abs=0.1) and np.std(x) == pytest.approx(3.68, rel=0.02)
    y = itu.p1411(d, 28e9, los=False, rng=1)
    assert y.min() > fs(20.0, 28e9)                                        # never less than free space
    m = itu.p1411(20.0, 28e9, los=False) - fs(20.0, 28e9)
    assert np.median(y) == pytest.approx(fs(20.0, 28e9) + 10 * math.log10(10 ** (0.1 * m) + 1), abs=0.2)
    assert np.array_equal(y, itu.p1411(d, 28e9, los=False, rng=1))


def test_floors():
    assert [itu.p1238_floor_loss(0.9e9, n) for n in range(4)] == [0, 9, 19, 24]
    assert itu.p1238_floor_loss(1.9e9, 3) == 23 and itu.p1238_floor_loss(1.9e9, 3, "residential") == 12
    assert itu.p1238_floor_loss(1.9e9, 2, "commercial") == 9 and itu.p1238_floor_loss(3.6e9, 2) == 26
    with pytest.raises(ValueError):
        itu.p1238_floor_loss(5.2e9, 2)
    assert itu.p1238_power_law(10.0, 0.9e9, 30, floors=1) == pytest.approx(20 * math.log10(900) - 28 + 30 + 9)


def test_outdoor_loss():
    f = math.log10(28)
    assert itu.p1411(100.0, 28e9) == pytest.approx(41.4 + 31.23 + 20.6 * f, abs=1e-9)
    assert itu.p1411(100.0, 28e9, "residential", los=False) == pytest.approx(60.2 + 18.8 + 20.7 * f, abs=1e-9)
    assert itu.p1411(500.0, 28e9, los=False, above_roof=True) == \
        pytest.approx(43.9 * math.log10(500) - 6.27 + 23.0 * f, abs=1e-9)
    for bad in (dict(environment="residential"), dict(environment="urban-low-rise", los=False, above_roof=True)):
        with pytest.raises(ValueError):
            itu.p1411(100.0, 28e9, **bad)
    with pytest.warns(EmpiricalRangeWarning):                              # Table 4, note 2: 150 m above 82 GHz
        itu.p1411(300.0, 100e9, los=False)


def test_low_terminals_give_table_9():
    f = 400e6
    los = 32.45 + 20 * math.log10(400) + 20 * math.log10(0.005)
    nlos = 9.5 + 45 * math.log10(400) + 40 * math.log10(2.0)
    p = np.array([1, 10, 50, 90, 99])
    assert np.allclose(itu.p1411_low_terminals(5.0, f, p, "suburban") - los, [-11.3, -7.9, 0.0, 10.6, 20.3], atol=0.06)
    assert np.allclose(itu.p1411_low_terminals(2000.0, f, p, "suburban") - nlos, [-16.3, -9.0, 0.0, 9.0, 16.3], atol=0.06)
    corner = [976, 276, 44, 16, 10]                                        # the jump begins there
    for q, d in zip(p, corner):
        a, b = itu.p1411_low_terminals([d - 1.0, d + 2.0], f, q, "suburban")
        assert b - a > 2.0
    assert itu.p1411_low_terminals(200.0, f, 50, "suburban", corner_m=300) == pytest.approx(los + 20 * math.log10(40), abs=0.01)


def test_along_a_street():
    fc, h1, h2 = 2e9, 5.0, 1.5
    r = 4 * h1 * h2 * fc / C
    assert itu.p1411_los(50.0, fc, h1, h2) == pytest.approx(fs(50.0, fc), abs=0.03)     # before the breakpoint: free space
    assert itu.p1411_los(10 * r, fc, h1, h2) - itu.p1411_los(r, fc, h1, h2) == pytest.approx(40)
    lo, mid, up = (itu.p1411_los(80.0, fc, h1, h2, bound=b) for b in ("lower", "median", "upper"))
    assert mid - lo == pytest.approx(6) and up > mid
    a = itu.p1411_los([20.0, 200.0], 8.45e9, 4.0, 1.6, road_height=1.6)                 # no breakpoint, cubic from 20 m
    assert a[0] == pytest.approx(fs(20.0, 8.45e9), abs=0.03) and a[1] - a[0] == pytest.approx(30)
    assert itu.p1411_los(100.0, 28e9, 5, 1.5, exponent=2.0) == pytest.approx(fs(100.0, 28e9), abs=0.5)


def test_round_a_corner():
    x2 = np.array([11.0, 41.0, 100.0])
    loss = itu.p1411_corner(100.0, x2, 3.5e9, w1=20.0)
    along = itu.p1411_los(100.0, 3.5e9, 4.0, 1.5)
    assert loss[0] == pytest.approx(along, abs=1e-9) and loss[1] == pytest.approx(along + 20, abs=0.1)
    assert loss[2] == pytest.approx(along + 20 + 60 * math.log10(200 / 140), abs=1e-6)
    assert itu.p1411_corner(100.0, 100.0, 3.5e9, 20.0, residential=True) > loss[2] + 5
    assert itu.p1411_corner(100.0, 100.0, 3.5e9, 20.0, chamfered=True) < loss[2]
    # 0.8 to 2 GHz: the two waves together lose less than either, and both ends can be swapped
    a = itu.p1411_corner(80.0, 60.0, 1e9, 20.0, 15.0)
    assert a == pytest.approx(itu.p1411_corner(60.0, 80.0, 1e9, 15.0, 20.0)) and fs(140.0, 1e9) < a < 130
    with pytest.raises(ValueError):
        itu.p1411_corner(80.0, 60.0, 1e9, 20.0)


def test_street_grid():
    fc = 2.4e9
    assert itu.p1411_street_grid([(100,)], fc) == pytest.approx(itu.p1411_los(100.0, fc, 1.5, 1.5))
    one = [itu.p1411_street_grid((100, x), fc) for x in (0, 15, 30, 30.001, 60)]
    assert np.all(np.diff(one) >= -1e-9) and one[3] - one[2] < 0.01                     # no jump behind the corner
    s1 = 3.45e4 * fc ** -0.46
    assert one[4] == pytest.approx(itu.p1411_los(160.0, fc, 1.5, 1.5) + 10 * math.log10(6000 / 160) - 20 * math.log10(s1))
    a = itu.p1411_street_grid((60, 100, 60), fc)
    assert itu.p1411_street_grid([(60, 100, 60), (60, 100, 60)], fc) == pytest.approx(a - 10 * math.log10(2))
    assert a > itu.p1411_street_grid((60, 160), fc)


def test_over_the_roofs():
    d = np.geomspace(25, 4900, 4000)
    for fc in (0.9e9, 3.5e9, 26e9):
        for h1 in (5.0, 12.0, 15.0, 15.2, 18.0, 30.0, 50.0):
            loss = itu.p1411_over_roofs(d, fc, h1, h_roof=15.0)
            assert np.all(loss >= 32.4 + 20 * np.log10(d / 1000) + 20 * math.log10(fc / 1e6) - 1e-9)
            if h1 != 5.0:                                                  # equation (39) changes at 500 m by itself
                assert np.max(np.abs(np.diff(loss))) < 1.0                 # no jump at the settled field distance
    high, low = (itu.p1411_over_roofs(500.0, 3.5e9, h) for h in (40.0, 10.0))
    assert high < low - 20
    # Far inside a town and up to 2 GHz, eqs. (37)-(41) are the COST 231 model with 8.7 dB more into the street
    kw = dict(h_roof=15.0, street_width=20.0, building_separation=40.0)
    ours = itu.p1411_over_roofs(300.0, 1.8e9, 30.0, 1.5, covered_m=1e5, **kw)
    assert ours == pytest.approx(walfisch_ikegami(300.0, 1.8e9, 30.0, 1.5, **kw) + 8.7, abs=0.05)


def test_over_suburban_roofs():
    d = np.geomspace(10, 5000, 5000)
    for phi in (30.0, 90.0):
        loss = itu.p1411_over_roofs_suburban(d, 3.5e9, 20.0, 1.5, 7.5, 15.0, phi)
        assert np.max(np.abs(np.diff(loss))) < 0.6 and np.all(loss >= [fs(x, 3.5e9) - 1e-9 for x in d])
    assert loss[0] == pytest.approx(fs(10.0, 3.5e9), abs=1e-6)
    a, b = itu.p1411_over_roofs_suburban([1000.0, 4000.0], 3.5e9, 20.0, 1.5, 7.5)
    assert b - a == pytest.approx(32.1 * math.log10(4))


def test_among_houses():
    loss, p = itu.p1411_residential(200.0, 5e9, corners=[(90, 140, 140)], parts=True)
    assert 20 < p["visible_m"] < 100                                       # (82) is in km: metres would give 4 cm
    assert p["road"] == pytest.approx(fs(200, 5e9) + (7.18 * math.log10(90) + 0.97 * math.log10(5) + 6.1)
                                      * (1 - math.exp(-3.72e-5 * 90 * 140 * 140)))
    assert loss < min(p["road"], p["houses"], p["roofs"])
    assert itu.p1411_residential(200.0, 5e9, corners=[(90, 100, 100), (90, 180, 60)]) > loss
    near = itu.p1411_residential(10.0, 5e9, parts=True)[1]
    assert near["houses"] >= near["road"] and near["roofs"] == math.inf
