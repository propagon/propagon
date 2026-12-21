"""2.7 radio maps: surfaces, precoded and beam-swept maps, metrics, sampling."""
import numpy as np
import pytest

import propagon as pg
from propagon import radiomap as rm
from propagon.coverage import Site, coverage_map
from propagon.geometry import wavelength

FC = 3.5e9


@pytest.fixture(scope="module")
def city():
    return pg.city_grid(3, 3, seed=2)


def test_ground_map_equals_coverage_map(city):
    x = np.linspace(-110, 110, 23)
    s = Site([0, 40, 20])
    cm = coverage_map([s], x, x, scene=city, max_depth=2)
    m = rm.radio_map([s], rm.ground(x, x, 1.5, city), FC, scene=city, max_depth=2)
    a, b = cm.gain_db[0].ravel(), m.path_gain_db[0]
    assert np.array_equal(np.isnan(a), np.isnan(b))
    ok = np.isfinite(a)
    assert np.allclose(a[ok], b[ok], atol=1e-9)


def test_steering_precoder_gives_array_gain_in_free_space():
    sc = pg.Scene()
    ant = pg.AntennaArray(4, 4, element="omni")
    tx = np.array([0.0, 0.0, 10.0])
    rx = np.array([[60.0, 25.0, 1.5]])
    d = (rx[0] - tx) / np.linalg.norm(rx[0] - tx)
    w = rm.steering_precoder(ant, d, FC, orientation=(30.0, 0.0, 0.0))
    surf = rm.MapSurface(rx, np.array([[0, 0, 1.0]]), np.ones(1), np.ones(1, bool))
    m = rm.radio_map([Site(tx, antenna=ant, azimuth_deg=30.0)], surf, FC, scene=sc, precoders=[w],
                     reflection=False, ground=False, diffraction=False)
    fspl = (wavelength(FC) / (4 * np.pi * np.linalg.norm(rx[0] - tx))) ** 2
    assert np.isclose(m.path_gain[0, 0], 16 * fspl, rtol=1e-9)
    # a beam sweep picks the beam that points closest to the user
    cb = rm.dft_codebook(ant, FC, n_az=9, az_range=(-80, 80), orientation=(0.0, 0.0, 0.0))
    m2 = rm.radio_map([Site(tx, antenna=ant)], surf, FC, scene=sc, precoders=[cb],
                      reflection=False, ground=False, diffraction=False)
    az = np.degrees(np.arctan2(d[1], d[0]))
    assert abs(np.linspace(-80, 80, 9)[m2.best_beam[0, 0]] - az) <= 10.0
    assert m2.beam_gain.shape == (1, 9, 1) and m2.path_gain[0, 0] <= 16 * fspl * (1 + 1e-9)


def test_coherent_cell_samples_and_sinr(city):
    x = np.linspace(-100, 100, 11)
    s1, s2 = Site([0, 40, 20], power_dbm=40), Site([-40, -40, 15], power_dbm=43)
    m = rm.radio_map([s1, s2], rm.ground(x, x, 1.5, city), FC, scene=city, max_depth=1, n_rays=4000)
    p = m._rss_lin()
    n = 10 ** (m.noise_dbm / 10)
    ok = city.inside(m.surface.points) < 0
    with np.errstate(divide="ignore"):
        ref = 10 * np.log10(p[0] / (p[1] + n))
    assert np.allclose(m.sinr_db[0][ok & (p[0] > 0)], ref[ok & (p[0] > 0)])
    t = m.tx_association("rss")
    assert np.all((t[ok] >= 0) | (p[:, ok].max(0) == 0)) and np.all(t[~ok] == -1)
    # coherent sum differs from the power sum but has the same mean order of magnitude
    mc = rm.radio_map([s1], rm.ground(x, x, 1.5, city), FC, scene=city, max_depth=1, n_rays=4000, coherent=True)
    a, b = mc.path_gain[0][ok], m.path_gain[0][ok]
    good = (a > 0) & (b > 0)
    assert not np.allclose(a[good], b[good]) and abs(np.mean(10 * np.log10(a[good] / b[good]))) < 3
    # cell averages: the mean of the sub-points
    surf = rm.ground([25.0], [-40.0], 1.5, city, cell_samples=2)
    mm = rm.radio_map([s1], surf, FC, scene=city, max_depth=1, n_rays=4000)
    sub = rm.MapSurface(surf.samples[0], np.tile([0, 0, 1.0], (4, 1)), np.ones(4), np.ones(4, bool))
    ms = rm.radio_map([s1], sub, FC, scene=city, max_depth=1, n_rays=4000)
    assert np.isclose(mm.path_gain[0, 0], ms.path_gain[0].mean())


def test_surfaces(city):
    pl = rm.plane([0, 30.5, 15], (60, 30), 2.0, normal=(0, 1, 0), scene=city)
    assert pl.shape == (15, 30) and np.allclose(pl.points[:, 1], 30.5) and np.allclose(pl.normals, [0, 1, 0])
    assert np.isclose(pl.points[:, 2].min(), 1.0) and np.isclose(pl.points[:, 2].max(), 29.0)
    f = rm.facades(city, spacing=4)
    assert f.n > 100 and np.all(city.inside(f.points) < 0)
    r = rm.roofs(city, spacing=5)
    tops = np.array([b.top for b in city.buildings])
    assert np.allclose(r.points[:, 2], tops[r.info["building"]] + 1.5)
    ro = rm.route([[0, -40], [100, -40], [100, 0]], spacing=5)
    assert ro.n == 29 and np.isclose(ro.info["distance"][-1], 140)
    v = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0.0]])
    me = rm.mesh(v, [[0, 1, 2]], offset=1.0, max_cell=6)
    assert np.isclose(me.areas.sum(), 200) and np.allclose(me.points[:, 2], 1.0)


def test_sample_positions(city):
    x = np.linspace(-110, 110, 45)
    m = rm.radio_map([Site([0, 40, 20])], rm.ground(x, x, 1.5, city), FC, scene=city, max_depth=2)
    s = m.sample_positions(200, metric="rss", min_val=-80, max_val=-50, min_dist=20, max_dist=120, seed=3)
    assert s["positions"].shape == (200, 3)
    assert np.all((s["value"] >= -80) & (s["value"] <= -50))
    d = np.linalg.norm(m.surface.points[s["cell"]] - [0, 40, 20], axis=1)
    assert np.all((d >= 20) & (d <= 120))
    assert np.all(np.abs(s["positions"][:, :2] - m.surface.points[s["cell"], :2]) <= 2.5 + 1e-9)
    s2 = m.sample_positions(200, metric="rss", min_val=-80, max_val=-50, min_dist=20, max_dist=120, seed=3)
    assert np.allclose(s["positions"], s2["positions"])
    with pytest.raises(ValueError):
        m.sample_positions(5, metric="rss", min_val=50)
    v, q = m.cdf("rss")
    assert np.all(np.diff(v[np.isfinite(v)]) >= 0) and np.isclose(q[-1], 1.0)
    assert 0 < m.coverage("rss", -90) <= 1
