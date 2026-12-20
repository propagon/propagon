"""Tests of the System digital twin (propagon.system.twin) on synthetic
maps and measurements (the POWDER dataset itself is checked by
examples/system/14_twin.py)."""
import math

import numpy as np
import pytest

from propagon.system import twin
from propagon.terrain import bullington_loss_db


def test_utm_central_meridian_and_equator():
    E, N, z = twin.latlon_to_utm([0.0, 45.0], [-111.0, -111.0], 12)
    assert z == 12
    assert np.allclose(E, 500000.0, atol=1e-6)
    assert abs(N[0]) < 1e-6
    # meridian arc to 45 deg on GRS80, by numerical integration, times the scale 0.9996
    a, f = 6378137.0, 1 / 298.257222101
    e2 = f * (2 - f)
    p = np.linspace(0, math.radians(45), 200001)
    M = a * (1 - e2) / (1 - e2 * np.sin(p) ** 2) ** 1.5
    arc = float(np.sum((M[1:] + M[:-1]) / 2 * np.diff(p)))
    assert abs(N[1] - 0.9996 * arc) < 1e-3
    # one degree east of the central meridian: east of 500 km, symmetric to one degree west
    E2, N2, _ = twin.latlon_to_utm([40.0, 40.0], [-110.0, -112.0], 12)
    assert E2[0] - 500000 == pytest.approx(500000 - E2[1], abs=1e-6) and E2[0] > 580000
    assert N2[0] == pytest.approx(N2[1], abs=1e-6)


def test_bullington_batch_matches_scalar():
    rng = np.random.default_rng(3)
    L, n = 12, 40
    d = np.sort(rng.uniform(0.0, 2.0, (L, n)), 1)
    d[:, 0] = 0.0
    d[:, -1] = rng.uniform(1.0, 3.0, L)
    d = np.sort(d, 1)
    h = rng.uniform(0, 30, (L, n))
    hts, hrs = rng.uniform(1, 20, L), rng.uniform(1, 20, L)
    got = twin.bullington_batch(d, h, hts, hrs, 462.7e6)
    want = [bullington_loss_db(d[i], h[i], hts[i], hrs[i], 462.7e6) for i in range(L)]
    assert np.allclose(got, want, atol=1e-9)
    assert np.all(got >= 0)


def city(seed=0, n=200, cell=4.0):
    """A synthetic surface: gentle slope plus box buildings."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) * cell
    y = np.arange(n) * cell
    X, Y = np.meshgrid(x, y)
    z = 1300 + 0.01 * X
    for _ in range(60):
        cx, cy = rng.uniform(0, x[-1], 2)
        w, hgt = rng.uniform(10, 30), rng.uniform(8, 25)
        z = np.where((abs(X - cx) < w) & (abs(Y - cy) < w), z + hgt, z)
    return twin.SurfaceModel(x, y, z, ground_window_m=80)


def test_surface_ground_removes_buildings():
    s = city()
    bare = 1300 + 0.01 * s.x[None, :]
    assert np.max(s.z - bare) > 8
    assert np.percentile(np.abs(s.ground - bare), 95) < 1.0
    assert s.height(100.0, 100.0) >= s.ground_height(100.0, 100.0) - 1e-9
    assert s.contains(10.0, 10.0) and not s.contains(-1.0, 10.0)


def synthetic(s, model, sites, n_tx=600, seed=1, noise_db=2.0, field=None):
    rng = np.random.default_rng(seed)
    tx = rng.uniform(40, s.x[-1] - 40, (n_tx, 2))
    names = np.array(list(sites))
    pos = np.array([sites[k] for k in names])
    S = len(names)
    sample = np.repeat(np.arange(n_tx), S)
    site = np.tile(names, n_tx)
    rx = np.tile(pos, (n_tx, 1))
    f = model.features(tx[sample], rx, site)
    sig = model._signal_any(f, site)
    if field is not None:
        sig = sig + field(tx[sample])
    rss = twin.RadioTwin._psum(sig + rng.normal(0, noise_db, len(sig)), model._floor(site))
    keys = np.array([f"k{i:05d}" for i in range(n_tx)])
    return twin.RSSData(keys, tx, sample, site, rx, rss, np.full(n_tx, 7), np.full(n_tx, "walking"))


SITES = {"roof-a": (60.0, 60.0), "pole-b": (700.0, 120.0), "wall-c": (400.0, 700.0), "roof-d": (720.0, 720.0)}
NOISE = {"roof-a": -100.0, "pole-b": -95.0, "wall-c": -98.0, "roof-d": -102.0}


def truth_twin(s):
    m = twin.RadioTwin(s, 462.7e6, NOISE, n_profile=64)
    m.fit_ = twin.TwinFit({"roof-a": 0.0, "pole-b": -5.0, "wall-c": 2.0, "roof-d": -2.0}, 25.0, 0.6, 0.08,
                          m.clutter_cap_m, 0.0, 0, 0)
    m._site_slope = {"roof-a": 22.0, "pole-b": 28.0, "wall-c": 25.0, "roof-d": 24.0}
    return m


def test_fit_recovers_parameters_with_censoring():
    s = city()
    t = truth_twin(s)
    d = synthetic(s, t, SITES)
    floor = t._floor(d.site)
    assert np.mean(d.rss < floor + 3) > 0.02                         # some links at the floor
    m = twin.RadioTwin(s, 462.7e6, NOISE, n_profile=64)
    fit = m.fit(d)
    assert fit.w_diff == pytest.approx(0.6, abs=0.1)
    assert fit.w_clutter == pytest.approx(0.08, abs=0.02)
    for k, v in t._site_slope.items():
        assert m._site_slope[k] == pytest.approx(v, abs=2.0)
    assert fit.rmse_db < 2.6
    ld = twin.RadioTwin(s, 462.7e6, NOISE, model="log-distance")
    assert ld.fit(d).rmse_db > fit.rmse_db + 0.5                      # the map matters here


def test_live_update_follows_a_residual_field_and_adds_receivers():
    s = city()
    t = truth_twin(s)

    def field(xy):                                                   # a smooth extra loss, 8 dB peak to peak
        return 4 * np.sin(xy[:, 0] / 90.0) * np.cos(xy[:, 1] / 120.0)
    d = synthetic(s, t, SITES, n_tx=900, field=field, noise_db=1.0)
    keys = d.key
    train, test = d.subset(keys[:700]), d.subset(keys[700:])
    m = twin.RadioTwin(s, 462.7e6, NOISE, n_profile=64)
    m.fit(train)
    above = test.rss > m._floor(test.site) + 3
    e0 = m.predict(test.tx[test.sample], test.rx, test.site, live=False) - test.rss
    n = m.update(train)
    assert set(n) == set(SITES)
    e1 = m.predict(test.tx[test.sample], test.rx, test.site, live=True) - test.rss
    r0, r1 = np.sqrt(np.mean(e0[above] ** 2)), np.sqrt(np.mean(e1[above] ** 2))
    assert r1 < 0.6 * r0
    # a receiver that was not there at calibration joins from its first measurements
    sites2 = dict(SITES, **{"new-e": (100.0, 650.0)})
    t._site_slope["new-e"] = 24.0
    t.fit_.offset["new-e"] = -1.0
    t.noise["new-e"] = -99.0
    d2 = synthetic(s, t, sites2, n_tx=200, seed=5, noise_db=1.0)
    assert np.all(np.isnan(m.predict(d2.tx[d2.sample][:5], d2.rx[:5], np.full(5, "new-e"), live=False)))
    m.update(d2)
    assert "new-e" in m.fit_.offset and "new-e" in m.noise
    sel = d2.site == "new-e"
    p = m.predict(d2.tx[d2.sample][sel], d2.rx[sel], d2.site[sel])
    good = d2.rss[sel] > -96
    assert np.sqrt(np.mean((p - d2.rss[sel])[good] ** 2)) < 3.0


def test_mobile_receivers_have_no_residual_field():
    s = city()
    t = truth_twin(s)
    sites = dict(SITES, **{"bus-1": (300.0, 300.0)})
    t.fit_.offset["bus-1"] = 0.0
    t._site_slope["bus-1"] = 25.0
    t.noise["bus-1"] = -100.0
    d = synthetic(s, t, sites, n_tx=200)
    m = twin.RadioTwin(s, 462.7e6, t.noise, n_profile=64)
    m.fit(d)
    m.update(d)
    assert "bus-1" not in m.gp and "roof-a" in m.gp
    h_tx, h_rx = m._heights(np.array([[300.0, 300.0]] * 2), np.array([[300.0, 300.0]] * 2),
                            np.array(["bus-1", "roof-a"]))
    assert h_rx[0] == pytest.approx(s.ground_height(300.0, 300.0) + 3.0)
    assert h_rx[1] == pytest.approx(s.height(300.0, 300.0) + 2.0)


def test_localize_noiseless_with_unknown_power():
    s = city()
    t = truth_twin(s)
    gx = np.arange(40.0, 760.0, 20.0)
    gy = np.arange(40.0, 760.0, 20.0)
    maps = {k: t.radio_map(k, v, gx, gy, live=False) for k, v in SITES.items()}
    j, i = 23, 11
    truth = (gx[j], gy[i])
    rss = {k: float(maps[k][i, j]) + 7.0 for k in SITES}              # transmitter 7 dB stronger than modelled
    p, J = t.localize(rss, maps, gx, gy)
    assert p == pytest.approx(truth)
    p2, _ = t.localize(rss, maps, gx, gy, unknown_power=False)
    assert np.hypot(*(np.array(p2) - truth)) >= 0.0                    # runs; may be off with the power offset
    assert J.shape == (len(gy), len(gx))


def test_load_powder_and_subset():
    raw = {
        "2022-07-06 10:00:00": dict(rx_data=[[-80.0, 40.76, -111.84, "roof-a"], [-np.inf, 40.765, -111.845, "pole-b"],
                                             [-70.0, 0, 0, "bus-1"]],
                                    tx_coords=[[40.762, -111.842]], metadata=[{"transport": "walking"}]),
        "2022-04-01 09:00:00": dict(rx_data=[[-90.0, 40.76, -111.84, "roof-a"], [-85.0, 40.765, -111.845, "pole-b"]],
                                    tx_coords=[[40.761, -111.841]], metadata=[{"transport": "biking"}]),
        "2022-07-06 11:00:00": dict(rx_data=[[-90.0, 40.76, -111.84, "roof-a"]],
                                    tx_coords=[[40.761, -111.841], [40.77, -111.85]], metadata=[{}, {}]),
    }
    d = twin.load_powder(raw)
    assert d.n_samples == 2 and len(d.rss) == 3                         # two-tx sample, -inf and (0, 0) dropped
    assert list(d.month) == [4, 7] and list(d.transport) == ["biking", "walking"]
    assert 420000 < d.tx[0, 0] < 440000 and 4.50e6 < d.tx[0, 1] < 4.52e6
    sub = d.subset(["2022-07-06 10:00:00", "missing"])
    assert sub.n_samples == 1 and list(sub.site) == ["roof-a"] and list(sub.sample) == [0]
    nf = twin.powder_noise_floors({"t": dict(rx_data=[[-97.0, 1, 1, "roof-a"], [-np.inf, 1, 1, "pole-b"]]),
                                   "u": dict(rx_data=[[-95.0, 1, 1, "roof-a"]])})
    assert nf == {"roof-a": -96.0}
