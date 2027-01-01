"""Navigation satellites of the Moon (propagon.lunanet) and the geometry of a position fix (Constellation.dilution)."""
import numpy as np
import pytest

from propagon import deepspace as ds
from propagon import lunanet as net
from propagon.orbit import Constellation


def _far(directions, body="moon"):
    """Satellites that stand in these directions (elevation, azimuth from north over east) over the north pole, so far away that nothing changes."""
    el, az = np.radians(np.array(directions, float)).T
    lon = np.pi - az                                                       # at the pole, north is the direction of longitude 180
    x, y, z = np.cos(el) * np.cos(lon), np.cos(el) * np.sin(lon), np.sin(el)
    inc = np.where(z >= 0, np.arccos(np.hypot(x, y).clip(0, 1)), 0)
    return Constellation(1e15, 0.0, np.degrees(inc), np.degrees(np.arctan2(y, x)) - 90, 0.0, 90.0, body=body), np.c_[x, y, z]


def test_geometry_by_hand():
    # one satellite overhead and three on the horizon: the best that four can do
    c, _ = _far([(90, 0), (0, 0), (0, 120), (0, 240)])
    d = c.dilution(90, 0, 0.0, -1)
    want = dict(horizontal=(4 / 3) ** 0.5, vertical=(4 / 3) ** 0.5, position=(8 / 3) ** 0.5, time=(1 / 3) ** 0.5, total=3 ** 0.5)
    assert d["satellites"].tolist() == [4]
    for k, v in want.items():
        assert d[k][0] == pytest.approx(v, rel=1e-6), k
    # any other places in the sky: the inverse of the normal matrix, written out
    where = [(80, 10), (35, 70), (20, 200), (50, 300), (12, 140)]
    c, way = _far(where)
    a = np.c_[way, np.ones(5)]
    q = np.diag(np.linalg.inv(a.T @ a))
    d = c.dilution(90, 0, 0.0)
    assert [d[k][0] for k in ("horizontal", "vertical", "time", "total")] == pytest.approx([np.sqrt(q[0] + q[1]), np.sqrt(q[2]), np.sqrt(q[3]), np.sqrt(q.sum())], rel=1e-6)
    # a skyline hides what stands below it: here the two satellites in the south
    d = c.dilution(90, 0, 0.0, skyline=([0, 100, 130, 210, 240], [0, 0, 30, 30, 0]))
    assert d["satellites"][0] == 3 and np.isinf(d["position"][0])
    # three satellites are enough with a height from the map, and that height is then the better one
    d = c.dilution(90, 0, 0.0, skyline=([0, 100, 130, 210, 240], [0, 0, 30, 30, 0]), height_error=0.5)
    assert np.isfinite(d["position"][0]) and d["vertical"][0] < 0.5001
    with pytest.raises(ValueError, match="one place"):
        c.dilution([90, 80], 0, 0.0, skyline=([0, 90], [1, 1]))


def test_gps_on_the_earth():
    """Its operator promises a PDOP of 6 or less in 98 % of the time; with 32 satellites it is far better."""
    lat, lon = np.array([0.0, 35.0, 52.0, -70.0]), np.array([10.0, -100.0, 5.0, 60.0])
    d = ds.navigation_satellites("GPS").dilution(lat, lon, np.arange(0, 86164, 1200.0))
    assert d["satellites"].shape == (4, 72)
    assert np.mean(d["position"] <= 6) > 0.98 and 1.2 < np.median(d["position"]) < 2.0
    assert np.all(d["vertical"].mean(1) > d["horizontal"].mean(1))                   # nothing from below: the height is worse, as everyone sees


def test_against_published_studies():
    # arXiv:2607.06212, Table 1: satellites on planes of their own, seen from the south pole: median GDOP and share of the time below 6
    for n, median, below in ((6, 21.5, 16), (8, 7.3, 40), (12, 5.2, 80), (24, 3.4, 100)):
        node, mean = net._spread(n, 1)
        d = net._fleet(6142e3, 0.6, 57.7, node, 90.0, mean, []).dilution(-90, 0, np.arange(0, 43194, 60.0))
        assert np.median(d["total"]) == pytest.approx(median, rel=0.06) and 100 * np.mean(d["total"] < 6) == pytest.approx(below, abs=3)
    # arXiv:2510.16030, Table 4: circular orbits of 48 hours, whole Moon: four in view, and PDOP of 6 or less
    i = (np.arange(300) + 0.5) / 300
    lat, lon = np.degrees(np.arcsin(1 - 2 * i)), np.degrees(np.pi * (1 + 5 ** 0.5) * 300 * i) % 360
    for planes, each, four, good in ((3, 3, 54.89, 31.96), (3, 4, 93.78, 84.65), (4, 3, 96.91, 27.85)):
        d = net.frozen_orbits(planes, each, 15478e3, 39.232).dilution(lat, lon, np.arange(0, 172800, 600.0))
        assert 100 * np.mean(d["satellites"] >= 4) == pytest.approx(four, abs=1.5) and 100 * np.mean(d["position"] <= 6) == pytest.approx(good, abs=2)


def test_planned_satellites():
    c = net.satellites(("LCRNS", "LCNS", "LNSS"))
    assert c.n_sat == 17 and c.names[0] == "LCRNS 1" and c.names[-1] == "LNSS 8"
    assert np.round(c.orbit_period() / 3600).tolist() == [30] * 5 + [24] * 4 + [13] * 8
    low, high = c.semi_major_axis * (1 - c.eccentricity) - 1737.4e3, c.semi_major_axis * (1 + c.eccentricity)
    assert low.min() > 500e3 and high.max() < 20000e3
    # they stay long over the south
    t = np.arange(0, 5 * 86400, 600.0)
    south = c.dilution([-90, 90], 0, t)["satellites"].mean(1)
    assert south[0] > 12 and south[1] < 2
    # NASA's five alone: at least four in view near the pole for four fifths of the time, on the equator almost never
    five = net.satellites()
    d = five.dilution([-89.45, 0], [221.56, 0], t)["satellites"]
    assert 0.75 < np.mean(d[0] >= 4) < 0.85 and np.mean(d[1] >= 4) < 0.1
    # the first one is the relay satellite that the package had before
    from propagon.orbit import lunar_relays
    assert five.semi_major_axis[0] == pytest.approx(lunar_relays("LCRNS").semi_major_axis[0], rel=1e-4)
    with pytest.raises(ValueError, match="unknown service"):
        net.satellites("GPS")


def test_frozen_orbits():
    c = net.frozen_orbits(2, 3)
    assert c.n_sat == 6 and c.names == ["P0S0", "P0S1", "P0S2", "P1S0", "P1S1", "P1S2"]
    assert c.eccentricity[0] ** 2 + 5 / 3 * np.cos(np.radians(55)) ** 2 == pytest.approx(1)
    # equal times between the satellites of a plane: each is where the one before was a third of a round ago
    T = c.orbit_period()[0]
    c.station_keeping = True
    assert np.allclose(c.eci(0.0)[1], c.eci(T / 3)[0], atol=1.0)
    # six satellites are enough for four in view everywhere south of 70 degrees, all the time
    lat, lon = (q.ravel() for q in np.meshgrid([-90, -80, -70], np.arange(0, 360, 60)))
    t = np.arange(0, T, 300)
    assert c.dilution(lat, lon, t)["satellites"].min() >= 4
    # turned over: the same for the north
    assert net.frozen_orbits(2, 3, north=True).dilution(-lat, lon, t)["satellites"].min() >= 4
    assert net.frozen_orbits(4, 6, 9751e3, 39.232).eccentricity.max() < 0.01                    # circles
    with pytest.raises(ValueError, match="39.23"):
        net.frozen_orbits(2, 3, inclination=30)
    with pytest.raises(ValueError, match="over the ground"):
        net.frozen_orbits(2, 3, 5000e3, 60)


def test_noise_and_position():
    # the study arXiv:2610.25720 found 0.33 to 0.35 m (68 %) at -157 to -158 dBW with chips of 977.5 ns
    assert float(net.distance_noise(204 - 157.5, 1 / 977.5e-9, 0.1, 0.01)) == pytest.approx(0.34, abs=0.05)
    assert net.distance_noise(30.0) / net.distance_noise(40.0) == pytest.approx(10 ** 0.5, rel=0.06)
    t = np.arange(0, 108000, 300.0)
    a = net.position(-89.45, 221.56, t)
    fix = np.isfinite(a["vertical"])
    assert np.array_equal(fix, a["satellites"] >= 4) and 4.5 < a["distance_error"] < 4.6
    assert 5 < np.median(a["horizontal"][fix]) < 10 < np.median(a["vertical"][fix]) < 40
    # better: a station nearby, a height from the map, and transmitters on the ground
    b = net.position(-89.45, 221.56, t, station=True)
    assert np.allclose(b["vertical"][fix] / a["vertical"][fix], b["distance_error"] / a["distance_error"]) and b["distance_error"] < 0.6
    m = net.position(-89.45, 221.56, t, map_error=5.0)
    more = np.isfinite(m["vertical"])
    assert more.sum() > fix.sum() and m["vertical"][more].max() < 5.001
    masts = [(-88.5, lon, 2000.0) for lon in (0, 120, 240)]
    g = net.position(-89.45, 221.56, t, beacons=masts)
    assert np.isfinite(g["vertical"]).mean() > 0.95 and np.all(g["horizontal"][fix] <= a["horizontal"][fix] + 1e-9)
    # behind the edge of the world a mast is of no use, and on a high tower it is
    assert net.position(-80.0, 0.0, 0.0, beacons=[(-88.5, 0, 50.0)])["satellites"] == net.position(-80.0, 0.0, 0.0)["satellites"]
    assert net.position(-80.0, 0.0, 0.0, beacons=[(-88.5, 0, 50.0)], height=30e3)["satellites"] == net.position(-80.0, 0.0, 0.0, height=30e3)["satellites"] + 1
    # shapes: places, then times
    many = net.position(np.full((2, 3), -85.0), np.arange(3) * 100.0, t[:4], net.satellites(("LCRNS", "LCNS")))
    assert many["time"].shape == (2, 3, 4)


def test_the_signal_has_its_band():
    assert ds.allowed(net.SIGNAL["frequency"], "moon", "orbit to ground")
    assert not ds.allowed(net.SIGNAL["frequency"], "moon", "ground to orbit")
    assert net.SIGNAL["highest_dbw"] - net.SIGNAL["least_dbw"] == 13
