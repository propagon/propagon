"""Loss over many lines of ground."""
import numpy as np
import pytest

import propagon as pg
from propagon import surface
from propagon.terrain import Terrain


def hills(n=3, length=1500.0):
    x = np.arange(0, length + 1, 5.0)
    return [(x, 25 * np.sin(x / 300 + k) ** 2) for k in range(n)]


def test_lines_over_given_ground():
    s = surface.ground_lines("mars", fc=[433e6], profiles=hills(), height=10, receiver=1.5)
    assert s.loss_db.shape == (3, 1, len(s.distance)) and s.visible.any() and not s.visible.all()
    seen, hidden = s.fit(433e6, "visible"), s.fit(433e6, "hidden")
    assert hidden["excess"] > seen["excess"] + 5 and s.fit(433e6)["exponent"] > 2
    c = s.coverage(433e6, 110)
    assert c[0] == 1 and c[-1] <= c[0] and (s.coverage(433e6, 400) == 1).all()
    with pytest.raises(ValueError, match="not computed"):
        s.excess(1e9)
    with pytest.raises(ValueError, match="visible"):
        s.fit(433e6, "seen")


def test_free_space_gives_exponent_two():
    r = np.arange(100, 4000, 10.0)
    s = surface.GroundLines(np.array([1e9]), r, np.zeros((4, 1, len(r))), np.ones((4, len(r)), bool), np.zeros((4, 3)))
    f = s.fit(1e9)
    assert f["exponent"] == pytest.approx(2, abs=1e-9) and f["at_1m"] == pytest.approx(32.45, abs=0.01) and f["spread"] < 1e-9
    assert np.abs(s.excess(1e9)).max() < 1e-9                                             # also at the two ends
    with pytest.raises(ValueError, match="hidden"):
        s.fit(1e9, "hidden")


def test_needs_a_place():
    with pytest.raises(ValueError, match="lat and lon"):
        surface.ground_lines("mars")


def test_echoes_of_flat_ground_match_a_fine_integral():
    x = np.arange(-2000, 2001, 50.0)
    e = surface.echoes(Terrain(x, x, np.zeros((81, 81))), (0, 0, 10), (500, 0, 1.5), 2.4e9, direct=False)
    k, p = surface.ground_echo(2.4e9)
    d, power, first, second = np.hypot(500, 8.5), 0.0, 0.0, 0.0
    r, a = np.geomspace(1e-2, 5000, 1500), (np.arange(360) + 0.5) * np.pi / 180
    mid, width = np.sqrt(r[1:] * r[:-1])[:, None], np.diff(r)[:, None]
    for h, other in ((10, 1.5), (1.5, 10)):                                             # rings around each antenna, each point counts for the nearer one
        px, py = mid * np.cos(a), mid * np.sin(a)
        ra, rb = np.hypot(mid, h), np.sqrt((px - 500) ** 2 + py ** 2 + other ** 2)
        inside = (np.hypot(px - 500, py) > mid) & (np.abs(px - (0 if h == 10 else 500)) < 1e9)
        w = k * (h / ra * other / rb) ** (p / 2) * mid * width * np.pi / 180 * d ** 2 / (4 * np.pi * ra ** 2 * rb ** 2) * inside
        t = (ra + rb - d) / surface.C
        power, first, second = power + w.sum(), first + (w * t).sum(), second + (w * t * t).sum()
    assert e.total_db == pytest.approx(10 * np.log10(power), abs=0.15)
    assert e.delay_spread(direct=False) == pytest.approx(np.sqrt(second / power - (first / power) ** 2), rel=0.05)
    assert e.direct_db == 0 and e.lead_db == pytest.approx(-e.total_db)


def test_echoes_of_hills_match_the_ray_tracer():
    x = np.arange(-1000, 1001, 25.0)
    X, Y = np.meshgrid(x, x)
    z = sum(a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * w * w)) for a, cx, cy, w in (
        (150, 300, 500, 160), (220, -600, -200, 200), (120, 500, -500, 140), (-60, 0, 0, 200), (90, -300, 700, 120)))
    hills, scene, s = Terrain(x, x, z - z[40, 40], material="metal"), pg.Scene(), 0.3
    hills.add_to(scene)
    rays = pg.RayTracer(scene, max_depth=0, reflection=False, diffraction=False, ground=False, scattering=True, scattering_coefficient=s, tile_size=40.0, max_tiles=100000)
    for rx in ((400, 100, 1.5), (-200, -600, 1.5), (-800, 300, 1.5)):
        e = surface.echoes(hills, (0, 0, 10), rx, 2.4e9, echo=(4 * s * s, 2.0), direct=False)     # the same Lambert law
        ends = [np.array([p[0], p[1], float(hills.height(p[0], p[1])) + p[2]]) for p in ((0, 0, 10), rx)]
        q = rays.trace(ends[0], ends[1][None], 2.4e9)
        m = (q.valid & (q.kind == 4))[0]
        g = (q.path_gain("V")[0] + q.path_gain("H")[0])[m] / 2 * (4 * np.pi * e.distance * 2.4e9 / surface.C) ** 2
        t = q.delay[0][m] - e.distance / surface.C
        assert e.total_db == pytest.approx(10 * np.log10(g.sum()), abs=0.4)
        assert e.delay_spread(direct=False) == pytest.approx(np.sqrt((g @ t ** 2) / g.sum() - (g @ t / g.sum()) ** 2), rel=0.04)


def test_strength_of_the_ground_gives_the_echo_of_the_whole_moon():
    for fc, rough in ((0.43e9, 0.1), (2.4e9, 0.1), (60e9, 1.0)):
        k, p = surface.ground_echo(fc)
        a = (np.arange(2000) + 0.5) * np.pi / 4000
        whole = np.sum(k * np.cos(a) ** p * 2 * np.sin(a)) * np.pi / 4000                       # over the half that faces the radar, over the disc
        assert whole == pytest.approx(0.07 * rough, rel=1e-4)
    assert surface.ground_echo(8.4e9)[0] > surface.ground_echo(2.4e9)[0]


def test_two_paths_by_hand():
    e = surface.Echoes(np.array([14.1e-6]), np.array([1.0]), np.zeros((1, 2)), 0.0, 1000.0)
    assert e.delay_spread() == pytest.approx(7.05e-6) and e.delay_spread(direct=False) == 0
    assert e.total_db == e.lead_db == 0 and e.loss_db == pytest.approx(-3.0103)
    fits = (1 - (14.1 - 4.7) / 66.7) ** 2                                                       # part of the late path that still helps
    assert e.ceiling_db() == pytest.approx(10 * np.log10((1 + fits) / (1 - fits)), abs=0.05)
    assert e.ceiling_db(guard=15e-6) > 100
    t, p = e.profile(1e-6)
    assert len(t) == 15 and p[0] == p[14] == 1 and p.sum() == 2
    line = e.tdl()
    assert np.allclose(line.delays_s, [0, 14.1e-6]) and np.allclose(line.powers, 0.5) and list(line.los) == [True, False]
    assert line.channel(fc=2.4e9, rng=1).coeff.shape == (1, 1, 1, 2)
    dark = surface.Echoes(np.zeros(0), np.zeros(0), np.zeros((0, 2)), 40.0, 1000.0)
    assert dark.total_db == -np.inf and dark.loss_db == pytest.approx(40) and dark.delay_spread() == 0 and dark.ceiling_db() > 100


def test_echoes_help_behind_a_hill():
    x = np.arange(-2000, 2001, 50.0)
    X, Y = np.meshgrid(x, x)
    z = 150 * np.exp(-((X - 400) / 120) ** 2 - (Y / 300) ** 2) + 400 / (1 + np.exp(-(np.abs(Y) - 1200) / 100))     # a hill in a valley
    e = surface.echoes(Terrain(x, x, z), (0, 0, 10), (800, 0, 1.5), 2.4e9)
    assert e.direct_db > 40 and e.total_db > -e.direct_db and e.loss_db < e.direct_db - 3 and e.lead_db < 0
    assert 1e-6 < e.delay_spread() < 20e-6 and e.ceiling_db() < 40
    assert np.abs(e.place[:, 1]).min() > 300                                                   # what helps are the sides of the valley
    with pytest.raises(ValueError, match="plain coordinates"):
        surface.echoes(Terrain(x, x, z, radius=1737e3), (0, 0, 10), (800, 0, 1.5), 2.4e9)
