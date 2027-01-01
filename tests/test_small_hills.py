"""Typical small hills for places on Mars without a fine map."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from propagon import picture_maps as pm
from propagon import planets as pp
from propagon import small_hills as sh
from propagon import surface
from propagon.terrain import MapProjection
from test_planets import write_map

R = pp.MARS.radius
KEYS = {1024: 1, 2057: R, 2058: R, 3075: 17, 3078: 10.6, 3088: 0.0}
HERE = (10.6, -100.5)
X = np.arange(-2560, 2560, 20.0)


def plain(**changes):
    """The table without the differences between places and without uneven ground: each drawing has exactly the heights of the lines."""
    return dict(sh._table(), wider=0.0, uneven=0.0, uneven_varies=0.0, scale=1.0, **changes)


def east_of_here(metres):
    return tuple(float(v) for v in pp.travel(pp.MARS, HERE, 90.0, metres))


def heights(z, d, edges):
    """Heights (rms) of the waves between each pair of ``edges``."""
    n = len(z)
    w = np.outer(np.hanning(n), np.hanning(n))
    F = np.abs(np.fft.fft2(z * w / np.sqrt((w ** 2).mean()))) ** 2 / n ** 4
    wave = 1 / np.maximum(np.hypot(np.fft.fftfreq(n, d)[:, None], np.fft.fftfreq(n, d)[None]), 1e-12)
    return np.sqrt([F[(wave < a) & (wave >= b)].sum() for a, b in zip(edges[:-1], edges[1:])])


def test_heights_of_each_wavelength():
    t = plain()
    for relief in (0.3, 1.5):
        want = 10 ** (t["slope"] * relief + t["level"])
        got = np.sqrt(np.mean([heights(sh.draw(relief, X, X, seed, table=t), 20.0, t["edges_m"]) ** 2 for seed in range(8)], 0))
        assert got[2:10] == pytest.approx(want[2:10], rel=0.1)
    fine = np.arange(-320, 320, 2.5)                                       # waves that the 1 m maps were not read for
    z = np.sqrt(np.mean([heights(sh.draw(1.0, fine, fine, seed, table=t), 2.5, [22, 22 / 2 ** 0.5, 11, 5.5]) ** 2 for seed in range(8)], 0))
    last = 10 ** (t["slope"][-1] + t["level"][-1])
    assert z[0] == pytest.approx(0.7 * last, rel=0.15) and z[1] == pytest.approx(0.49 * last, rel=0.15) and z[2] == pytest.approx(0.49 * np.hypot(0.7, 0.49) * last, rel=0.15)
    rough = np.arange(-20000, 20001, 200.0)                                # and a grid that holds only the longest ones
    assert sh.draw(1.0, rough, rough, 1, table=t).std() == pytest.approx(np.sqrt((10 ** (2 * (t["slope"] + t["level"])))[:4].sum()), rel=0.15)


def test_a_number_gives_the_same_hills_again():
    a, b, c = (sh.draw(1.0, X[:60], X[:40], seed) for seed in (1, 1, 2))
    assert a.shape == (40, 60) and np.array_equal(a, b)
    assert abs(np.corrcoef(a.ravel(), c.ravel())[0, 1]) < 0.5


def test_hills_that_the_map_has_are_not_added_again():
    t = plain()
    size = 10 ** (t["slope"] + t["level"])
    has = np.where(np.arange(len(size)) < 3, 2 * size ** 2, 0.0)
    has[3] = 0.75 * size[3] ** 2
    got = np.sqrt(np.mean([heights(sh.draw(1.0, X, X, seed, has, t), 20.0, t["edges_m"]) ** 2 for seed in range(8)], 0))
    assert (got[:2] < 0.1 * size[:2]).all() and got[3] == pytest.approx(size[3] / 2, rel=0.15) and got[5:9] == pytest.approx(size[5:9], rel=0.1)


def test_rough_and_smooth_sides():
    z = sh.draw(lambda x, y: np.broadcast_to(np.where(x < 0, 0.2, 1.8), (len(y), len(x))), X, X, 3, table=plain())
    assert 4 < z[:, X > 200].std() / z[:, X < -200].std() < 15


def test_drawings_differ_like_the_places():
    t = dict(sh._table(), uneven=0.0, uneven_varies=0.0)
    level = np.log10([heights(sh.draw(1.2, X, X, seed, table=t), 20.0, [500, 250])[0] for seed in range(60)])
    want = t["slope"][4:6] * 1.2 + t["level"][4:6] + np.log10(t["scale"])
    assert np.median(level) == pytest.approx(0.5 * np.log10((10 ** (2 * want)).sum()), abs=0.12)
    assert 0.3 < level.std() < 0.6                                          # a factor of 2 to 4 either way
    assert (sh.draw(5.0, X, X, 1).std() < 150)                              # never higher than measured anywhere


def test_lower_hills_near_the_poles():
    t = plain()
    a, b, c = (sh.draw(1.0, X, X, 5, table=t, latitude=v) for v in (-30, -80, 80))
    assert np.array_equal(a, sh.draw(1.0, X, X, 5, table=t)) and np.array_equal(b, c)
    ratio = heights(b, 20.0, t["edges_m"])[2:10] / heights(a, 20.0, t["edges_m"])[2:10]
    assert ratio == pytest.approx(10 ** (5 * t["polar"][2:10]), rel=0.1) and (ratio < 0.65).all()


def test_relief_of_the_larger_hills():
    t = dict(sh._table(), edges_m=np.array([2000.0, 1400, 1000, 707]))
    g = np.arange(-16, 17) * 200.0
    wave = 10 * np.sqrt(2) * np.sin(2 * np.pi * g / 2500)[None] + 0.05 * g[:, None] + 300
    relief, has = sh._relief(np.broadcast_to(wave, (33, 33)).copy(), t)
    assert relief.shape == (3, 3) and relief == pytest.approx(1.0, abs=0.03)
    assert 5 < has[0] < 15 and has[1:] == pytest.approx(0, abs=0.05)          # a tenth of 100 m2 spills over into the next waves
    short = 3 * np.sqrt(2) * np.sin(2 * np.pi * g / 850)[None] * np.ones((33, 1))
    assert sh._relief(short, t)[1] == pytest.approx([0, 0, 9], abs=0.6)
    f = np.arange(-120, 121) * 20.0                                        # on a 20 m map the waves of 250 to 500 m tell the strength of the smaller ones
    relief, has = sh._relief((2 * np.sqrt(2) * np.sin(2 * np.pi * f / 350)[None] + np.sqrt(2) * np.sin(2 * np.pi * f / 100)[:, None]), sh._table("mars-20m"))
    assert relief.shape == (3, 3) and relief == pytest.approx(np.log10(2), abs=0.02)
    assert has[[1, 2, 5]] == pytest.approx([0, 4, 1], abs=1.2) and has[[3, 4, 6, 7, 8, 9]] == pytest.approx(0, abs=0.05)


@pytest.fixture
def mars(tmp_path, monkeypatch):
    """A global map of Mars with a point every 200 m and hills of 3 km."""
    x0, y0 = (float(v) for v in MapProjection(dict(keys=KEYS)).to_map(*HERE))
    x = np.arange(-100, 100) * 200.0
    z = 20 * np.sin(2 * np.pi * x / 3000)[None] * np.cos(2 * np.pi * x / 3000)[:, None] - 1500
    write_map(tmp_path / "global.tif", z, x0 - 100 * 200.0, y0 + 100 * 200.0, 200.0, KEYS)
    monkeypatch.setattr(pp, "HEIGHT_MAPS", {"mars-200m": pp.HeightMap("mars", 200.0, str(tmp_path / "global.tif"), "the whole of Mars", "nobody")})


def test_a_map_with_hills_works_as_source(mars):
    m = sh.add_small_hills("mars", *HERE, 4000, 7)
    assert m.x[0] <= -2000 and m.x[-1] >= 2000 and m.relief == pytest.approx(10, rel=0.1) and m.hills.std() > 1
    with_hills, without = (pp.fetch_heights("mars", *HERE, 3000, spacing=20, source=q) for q in (m, "mars-200m"))
    step = (len(m.x) - len(with_hills.x)) // 2
    d, h = np.asarray(with_hills.z) - np.asarray(without.z), m.hills[step:-step, step:-step]
    assert (d - d.mean()) == pytest.approx(h - h.mean(), abs=0.05 * h.std())
    assert "small hills" in with_hills.source
    lines = [surface.ground_lines("mars", *HERE, 433e6, length=1500, azimuths=3, source=q) for q in (m, "mars-200m")]
    assert lines[0].loss_db.shape[-1] > 100 and not np.allclose(lines[0].loss_db[..., :100], lines[1].loss_db[..., :100], atol=1)
    assert np.array_equal(sh.add_small_hills("mars", *HERE, 4000, 7, source="mars-200m").z, m.z)


def test_a_line_beyond_the_drawn_hills_gives_a_warning(mars):
    m = sh.add_small_hills("mars", *HERE, 4000, 7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = pp.fetch_profile("mars", HERE, azimuth=90.0, length=2000, source=m)[1]
        pp.skyline("mars", *HERE, azimuths=4, reach=6000, source=m)                             # the sky needs the far hills, there the public maps are right
    with pytest.warns(RuntimeWarning, match="drawn hills does not reach 4[89] % of these places"):
        beyond = pp.fetch_profile("mars", HERE, azimuth=90.0, length=4000, source=m)[1]
    assert np.array_equal(beyond[:len(inside)], inside) and np.isfinite(beyond).all()
    rough = [np.abs(np.diff(z, 2)).mean() for z in (beyond[:100], beyond[110:])]
    assert rough[0] > 5 * rough[1]
    with pytest.warns(RuntimeWarning, match="drawn hills"):
        surface.ground_lines("mars", *HERE, 433e6, length=3000, azimuths=1, source=m)


def test_small_hills_on_the_mean_of_20_m_maps(mars):
    x = np.arange(-2200, 2201, 20.0)
    z = 3 * np.sin(2 * np.pi * x / 400)[None] * np.cos(2 * np.pi * x / 400)[:, None] * 2 - 1500.0                                       # 283 m from crest to crest
    mean = pm.AverageMap("mars", *HERE, 20.0, x, x.copy(), z, np.ones(z.shape, int), (), 1.0, "nobody")
    m = sh.add_small_hills("mars", *HERE, 4000, 3, source=mean)
    assert m.relief == pytest.approx(3, rel=0.05)
    t, n = sh._table("mars-20m"), len(m.x)
    size = heights(m.hills, 20.0, t["edges_m"])
    line = t["scale"] * 10 ** (t["slope"] * np.log10(3) + t["level"])
    assert (size[3:8] < 4 * line[3:8]).all() and (size[3:8] > line[3:8] / 4).all()
    assert heights(m.hills, 20.0, [4000, 1000])[0] < 0.3 * m.hills.std()      # the larger hills are the map's own
    assert (m.z - m.hills)[n // 2, n // 2 - 50:n // 2 + 50] == pytest.approx(z[110, 60:160], abs=0.05)


def test_rough_ground_has_rougher_small_hills(mars):
    x = np.arange(-4200, 4201, 20.0)
    X, Y = np.meshgrid(x, x)
    z = np.where(X > 800, 12.0, 1.0) * np.sin(2 * np.pi * X / 350) * np.cos(2 * np.pi * Y / 500)                                        # rough in the east
    mean = pm.AverageMap("mars", *HERE, 20.0, x, x.copy(), z, np.ones(z.shape, int), (), 1.0, "nobody")
    east, north, aside = [], [], east_of_here(1500)
    for seed in range(4):
        h = sh.add_small_hills("mars", *HERE, 5000, seed, source=mean).hills
        east.append(h[:, x[:h.shape[1]] - x[0] > 3800].std() / h[:, x[:h.shape[1]] - x[0] < 1500].std())
        north.append(h[-60:].std() / h[:60].std())
        h = sh.add_small_hills("mars", *aside, 4000, seed, source=mean).hills                    # the same ground around a place that lies 1.5 km to the east
        assert h[:, -60:].std() > 2 * h[:, :25].std()
    assert np.median(east) > 3 and 0.5 < np.median(north) < 2
    with pytest.raises(ValueError, match="cover the whole square"):
        sh.add_small_hills("mars", *east_of_here(3000), 5000, 1, source=mean)
    with pytest.raises(ValueError, match="2.4 km wide"):
        sh.add_small_hills("mars", *HERE, 900, 1, source=pm.AverageMap("mars", *HERE, 20.0, x[151:270], x[151:270], z[151:270, 151:270], None, (), 1.0, "nobody"))


def test_only_where_the_size_is_known(mars):
    for more, words in ((dict(world="moon"), "Mars only"), (dict(source="moon-118m"), "finer maps have them"), (dict(source="my.tif"), "finer maps have them"), (dict(lat=99), "latitude"), (dict(spacing=0.1), "spacing"), (dict(size=0), "size")):
        with pytest.raises(ValueError, match=words):
            sh.add_small_hills(**{**dict(world="mars", lat=HERE[0], lon=HERE[1], size=4000, seed=1), **more})


def test_the_trial_at_measured_places():
    d = json.loads((Path(__file__).resolve().parents[1] / "docs" / "small-hills.json").read_text())
    assert len(d["places"]) == sh._table()["places"] == 225
    for kind, least in (("global", 0.7), ("mars-20m", 0.6)):
        t, trial = sh._table(kind), d["in_view"][kind]
        assert trial.pop("places") == t["places"] == len(t["relief"]) == len(t["apart"]) > 150
        for q in trial.values():
            assert abs(q["with small hills"] - q["1 m map"]) < 0.02 < 0.05 < q["map"] - q["1 m map"]
            assert q["error at one place, with small hills"] < q["error at one place, map"]
            assert q["places inside the range of 12 drawings"] > least
