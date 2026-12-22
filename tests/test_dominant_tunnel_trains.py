"""Dominant path, tunnels and high-speed train profiles."""
import itertools

import numpy as np
import pytest

from propagon.dominant import DominantPathModel
from propagon.scene import city_grid
from propagon.trains import hst_dps, hst_sfn, hst_single_tap
from propagon.tunnel import Tunnel


def test_dominant_path_matches_exhaustive_search():
    g = np.random.default_rng(0)
    for _ in range(12):
        a = g.uniform(-20, 20, (3, 2))
        m = DominantPathModel(np.stack([a, a + g.uniform(-15, 15, (3, 2))], 1), g.choice([2.0, 6, 15, np.inf], 3),
                              g.uniform(2, 20))
        P = np.vstack([m.corners, g.uniform(-25, 25, (2, 2))])
        n = len(m.corners)
        I, J = np.meshgrid(range(n + 2), range(n + 2), indexing="ij")
        X = m.crossing_loss(P[I.ravel()], P[J.ravel()]).reshape(n + 2, n + 2)
        best = np.inf
        for k in range(4):
            for mid in itertools.permutations(range(n), k):
                s = [n, *mid, n + 1]
                v = np.diff(P[s], axis=0)
                h = np.arctan2(v[:, 1], v[:, 0])
                best = min(best, sum(X[i, j] for i, j in zip(s, s[1:])) + m._turn(h[1:], h[:-1]).sum()
                           + 20 * np.log10(max(np.hypot(*v.T).sum(), 1)))
        r = m.predict(P[n], P[n + 1:], 1e9)
        assert r.loss[0] - 20 * np.log10(4 * np.pi * 1e9 / 299792458) == pytest.approx(best, abs=0.2)


def test_dominant_path_in_streets():
    s = city_grid(3, 3, seed=1)
    m = DominantPathModel.from_scene(s)
    r = m.predict((-40, -110), [[-40, 100], [100, -40], [0, 0]], 2e9)
    fs = 20 * np.log10(4 * np.pi * 210 * 2e9 / 299792458)
    assert r.loss[0] == pytest.approx(fs, abs=1e-6) and r.n_corners[0] == 0           # along the street
    assert r.n_corners[1] >= 1 and r.corner_loss[1] == pytest.approx(17.5, rel=0.4)
    assert np.isinf(r.loss[2]) and r.routes[2] is None                                # inside a block
    assert np.isnan(m.coverage((-40, -110), [0], [0], 2e9, scene=s)).all()


def test_tunnel_modes_and_rays_agree():
    f, x = 2.4e9, np.arange(4000, 7000, 7.0)
    rx = np.c_[x, 0 * x, 0 * x + 1.5]
    for pol in "hv":
        T = Tunnel(4.3, 3.0, 5.0)
        slope = np.polyfit(x, T.loss((0, 0, 1.5), rx, f, pol), 1)[0]
        assert slope == pytest.approx(T.mode_attenuation(f, 1, 1, pol), rel=0.02)
    lam = 299792458 / f
    known = 4.343 * lam ** 2 * (5 / (4.3 ** 3 * 2) + 1 / (3 ** 3 * 2))
    assert T.mode_attenuation(f, pol="h") == pytest.approx(known, rel=2e-3)
    assert Tunnel(4.3, 3, 5.0, roughness=0.05).mode_attenuation(f) > T.mode_attenuation(f)
    assert T.mode_attenuation(30e6) == np.inf
    # guided: far less loss than free space at a distance
    assert T.loss((0, 0, 1.5), [[1000, 0, 1.5]], 5e9, "h", coherent=False)[0] < 20 * np.log10(4 * np.pi * 1000 * 5e9 / 299792458)


def test_tunnel_rays():
    T = Tunnel(6, 5, "concrete", roughness=0.01)
    r = T.trace((0, 1, 4), [[100, -2, 1.5]], 3.5e9)
    k = np.nonzero(r.reflections.sum(1) == 0)[0][0]
    d = np.array([100, -3, -2.5])
    assert np.allclose(r.departure[0, k], d / np.linalg.norm(d)) and np.allclose(r.arrival[0, k], -r.departure[0, k])
    assert r.delay[0].argmin() == k and 0 < r.delay_spread()[0] < 50e-9
    assert r.doppler([30, 0, 0])[0, k] == pytest.approx(-30 / 299792458 * 3.5e9, rel=1e-2)
    assert abs(r.frequency_response([0.0])[0, 0]) == pytest.approx(10 ** (-r.loss()[0] / 20))
    with pytest.raises(ValueError):
        T.trace((0, 0, 9), [[10, 0, 1]], 1e9)


def test_train_profiles():
    v = 500 / 3.6
    s = hst_sfn(np.array([0, 350]) / v)
    # Figs. B.3.2-2 to B.3.2-5
    assert np.allclose(s.power_db[0], [-14.0, -0.4, -14.0, -19.9], atol=0.1) and np.allclose((10 ** (s.power_db / 10)).sum(1), 1)
    assert np.allclose(s.doppler[0], [-851, 0, 851, 865], atol=1)
    assert np.allclose(s.delay[0] * 1e6, [2.39, 0.5, 2.39, 4.70], atol=0.01)
    d = hst_dps(np.array([349, 351, 700]) / v, "HST-DPS-1667")
    assert d.head[:, 0].tolist() == [0, 1, 1] and np.allclose(d.doppler[:, 0], [-1532, 1532, 0], atol=1)
    # Fig. B.3.1-1: falls at 1.8 s, rises at 5.4 s
    x = hst_single_tap([0, 1.8, 3.6, 5.4, 7.2]).doppler[:, 0]
    assert np.allclose(x, [750, 0, -750, 0, 750], atol=0.1)
    c = hst_sfn(np.linspace(0, 1, 5000)).coefficients()
    assert np.allclose((np.abs(c) ** 2).sum(1), 1)
