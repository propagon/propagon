"""mmMAGIC D2.2: Table 4.2, spread-matched paths, sub-paths and building penetration."""
import numpy as np
import pytest

import propagon as pg
from propagon.clusters import _scaled_angles, generate_clusters
from propagon.metrics import circular_angle_spread
from propagon.scenarios import get_scenario
from propagon.scenarios.mmmagic import penetration_loss_db


def test_table_values():
    sc = get_scenario("mmMAGIC-UMi")
    l1 = np.log10(29.0)
    p = sc.params("LOS", 28.0, 50.0, 1.5, 10.0)
    assert p.mu["DS"] == pytest.approx(-0.11 * l1 - 7.45)
    assert p.mu["K"] == pytest.approx(4.6 * l1 - 3.6)
    assert (p.n_clusters, p.n_rays, p.r_tau, p.zeta) == (2, 20, 4.48, 6.67)
    assert p.corr_dist["DS"] == pytest.approx(-8.2 * l1 + 25.14)
    pl, sf = sc.pathloss(100.0, 100.0, 10.0, 1.5, 28.0, np.array([True, False]))
    assert pl == pytest.approx([38.4 + 32.9 + 20.8 * np.log10(28), 90 + 31 + 20 * np.log10(28)])
    assert tuple(sf) == (2.0, 7.82)
    ind = get_scenario("mmMAGIC-Indoor")
    assert ind.params("LOS", 2.0, 5.0, 1.5, 3.0).sigma["DS"] == 0.0        # 0.09 lg(3) - 0.08 < 0
    for f in (6.0, 60.0):          # NLOS never below LOS
        a, b = ind.pathloss(3.0, 3.0, 3.0, 1.5, f, np.array([True, False]))[0]
        assert b >= a
    with pytest.raises(ValueError):
        ind.params("O2I", 28.0, 5.0, 1.5, 3.0)


@pytest.mark.parametrize("name,state", [("mmMAGIC-UMi", "LOS"), ("mmMAGIC-UMi", "NLOS"),
                                        ("mmMAGIC-Indoor", "LOS"), ("mmMAGIC-Indoor", "NLOS")])
def test_paths_meet_the_drawn_spreads(name, state):
    p = get_scenario(name).params(state, 28.0, 50.0, 1.5, 10.0)
    ang = dict(aod=10.0, zod=95.0, aoa=-170.0, zoa=85.0)
    los = state == "LOS"
    asa = []
    for seed in range(60):
        lsp = dict(DS=30e-9, ASD=12.0, ASA=20.0, ZSD=2.0, ZSA=5.0, K=3.0 if los else -np.inf)
        cl = generate_clusters(p, lsp, los, ang, False, np.random.default_rng(seed))
        w = cl.powers / (cl.k_factor + 1)
        if los:                    # path 1 is the direct path alone
            assert cl.powers[0] == 0 and cl.delays[0] == 0
            w[0] = cl.k_factor / (cl.k_factor + 1)
        assert np.sqrt(w @ cl.delays ** 2 - (w @ cl.delays) ** 2) == pytest.approx(30e-9, rel=1e-6)
        asa.append(circular_angle_spread(_centres(cl.aoa), w))
    # a link with one dominant path cannot reach every spread
    assert np.mean(np.abs(np.array(asa) / 20 - 1) < 0.02) >= 0.8 and np.median(asa) == pytest.approx(20, rel=0.02)


def _centres(a):
    return np.rad2deg(np.angle(np.exp(1j * np.deg2rad(a)).mean(1)))


def test_unreachable_angle_spread_stops_at_the_limit():
    # one path 20 dB below the direct one: at most about 18 deg of spread
    pw = np.array([0.99, 0.01])
    a = _scaled_angles(60.0, [0.0, 0.4], [0.0, 0.2], 0.0, pw, True, False)
    assert circular_angle_spread(a, pw) < 20
    z = _scaled_angles(30.0, [0.0, 3.0], [0.0, 0.0], 95.0, np.array([0.5, 0.5]), True, True)
    assert np.all((z >= 0) & (z <= 180))


def test_subpaths():
    tx, rx = pg.Transmitter(position=[0, 0, 10]), pg.Receiver(position=[60, 10, 1.5])
    ch = pg.Simulation("mmMAGIC-UMi", fc=28e9, seed=1).run(tx, rx)
    cl = ch.clusters
    rel = cl.ray_delays - cl.delays[:, None]
    assert np.allclose(rel.min(1), 0) and np.allclose(cl.ray_weights.sum(1), 1)
    k = np.argsort(rel[1])
    assert np.all(np.diff(cl.ray_weights[1][k]) <= 1e-15)          # power falls with delay
    assert ch.n_paths >= cl.n_clusters * cl.n_rays
    # with many rays the weighted delay spread of a cluster is c_DS
    p = get_scenario("mmMAGIC-UMi").params("NLOS", 28.0, 50.0, 1.5, 10.0)
    p.n_rays = 4000
    c = generate_clusters(p, dict(DS=60e-9, ASD=8.0, ASA=30.0, ZSD=1.0, ZSA=5.0, K=-np.inf), False,
                          dict(aod=0.0, zod=90.0, aoa=0.0, zoa=90.0), False, np.random.default_rng(0))
    t, w = c.ray_delays[0], c.ray_weights[0]
    assert np.sqrt(w @ t ** 2 - (w @ t) ** 2) == pytest.approx(23.5e-9, rel=0.1)
    off = c.zoa[0] - c.zoa[0].mean()
    assert np.sqrt(np.mean(off ** 2)) == pytest.approx(p.c_zsa, rel=0.03)


def test_penetration_loss():
    rng = np.random.default_rng(0)

    def mean(fc, d_in=0.0, el=0.0, eff=False):
        return np.mean([penetration_loss_db(fc, d_in, rng, el, eff) for _ in range(20000)])
    # concrete is opaque at 60 GHz: glass with a 30 % (70 %) share, plus 5 dB
    assert mean(60.0) == pytest.approx(2 + 12 - 10 * np.log10(0.3) + 5, abs=0.25)
    assert mean(60.0, eff=True) == pytest.approx(20 + 21 - 10 * np.log10(0.7) + 5, abs=0.25)
    assert mean(28.0, 13.0) - mean(28.0) == pytest.approx(10.0, abs=0.4)      # 1 dB/m past 3 m
    assert mean(28.0, el=45.0) - mean(28.0) == pytest.approx(10.0, abs=0.4)
    ch = pg.Simulation("mmMAGIC-UMi", fc=28e9, seed=1).run(
        pg.Transmitter(position=[0, 0, 10]), pg.Receiver(position=[60, 10, 1.5], indoor=True))
    assert ch.state == "O2I" and np.isfinite(ch.coeff).all()
