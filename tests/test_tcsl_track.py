"""Macro, rural and factory sets of the measurement-based model, and moving users."""
import numpy as np
import pytest

import propagon as pg
from propagon import tcsl
from propagon.tcsl_track import MirrorPaths


def _walk(length=40.0, n=401, start=(80.0, 10.0, 1.5), heading=0.6):
    s = np.linspace(0, length, n)
    p = np.array(start) + s[:, None] * np.array([np.cos(heading), np.sin(heading), 0.0])
    return pg.Receiver(track=pg.Track(p, times=s / 1.5))


def test_path_loss_of_the_new_scenarios():
    fspl = 20 * np.log10(4 * np.pi * 28e9 / tcsl.C)
    pl, n, s = pg.ci_path_loss(100.0, 28e9, "UMa", los=False, shadow=False)
    assert (n, s) == (2.9, 7.0) and pl == pytest.approx(fspl + 58.0)
    assert pg.ci_path_loss(100.0, 2e9, "UMa", los=False, shadow=False)[1] == pytest.approx(2.8)
    # arXiv:1703.10300 eqs. (15)-(16) at the reference height and at 150 m
    assert pg.ci_path_loss(1e3, 73e9, "RMa", True, False, h_bs=35.0)[1] == pytest.approx(2.31)
    assert pg.ci_path_loss(1e3, 73e9, "RMa", False, False, h_bs=150.0)[1] == pytest.approx(3.07 * (1 - 0.049 * 115 / 35))
    with pytest.raises(ValueError):
        pg.ci_path_loss(1e3, 73e9, "RMa", h_bs=200.0)
    assert pg.ci_path_loss(10.0, 142e9, "InF", True, False)[1] == pytest.approx(1.7)


@pytest.mark.parametrize("sc,fc,lam", [("UMa", 28e9, None), ("UMa", 142e9, None), ("RMa", 28e9, 1.0),
                                       ("RMa", 142e9, 1.0), ("InF", 142e9, 1.8)])
def test_cluster_statistics(sc, fc, lam):
    m = pg.TCSLModel(sc, seed=1, apply_threshold=False)
    for los in (True, False):
        ch = [m.generate(100.0, fc, los) for _ in range(1500)]
        p = ch[0].params
        N = np.array([c.n_clusters for c in ch])
        if sc == "InF":
            assert N.mean() == pytest.approx(1 + p["lambda_c"], rel=0.06)
        else:
            assert N.mean() == pytest.approx((1 + p["N_max"]) / 2, rel=0.06)
        if sc == "RMa":
            assert max(c.delay.size for c in ch) == 2
        assert all(np.isclose(-10 * np.log10(c.power.sum()), c.pl_db) for c in ch[:20])


def test_loss_into_buildings():
    # arXiv:1908.09762 eq. (15)
    assert tcsl.o2i_loss_db(28e9, "low") == pytest.approx(10 * np.log10(5 + 0.03 * 28 ** 2))
    assert tcsl.o2i_loss_db(28e9, "high") == pytest.approx(10 * np.log10(10 + 5 * 28 ** 2))
    a, b = (np.mean([pg.TCSLModel("UMi", seed=k, building=x).generate(100.0, 28e9, False).pl_db for k in range(400)])
            for x in (None, "high"))
    assert b - a == pytest.approx(tcsl.o2i_loss_db(28e9, "high"), abs=1.7)


def test_squared_los_law():
    d = np.array([10.0, 50.0, 200.0])
    from propagon.scenarios import get_scenario
    m = pg.TCSLModel("UMi", los_model="squared")
    p = m.los_probability(d)
    assert p[0] == 1.0 and np.all(np.diff(p) < 0) and p[2] < get_scenario("UMi").los_probability(200.0, 1.5)
    with pytest.raises(ValueError):
        pg.TCSLModel("InH", los_model="squared")


def test_mirror_paths_are_exact():
    """One and two reflections on real walls, against the image method."""
    bs, p0 = np.array([0.0, 0.0, 10.0]), np.array([60.0, 5.0, 1.5])
    move = p0 + np.array([[0, 0, 0], [3.0, 2.0, 0], [-8.0, 5.0, 0.0]])
    unit = (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))
    one = (lambda p: p * [1, -1, 1] + [0, 60.0, 0])                  # wall y = 30
    two = (lambda p: one(p * [-1, 1, 1] + [200.0, 0, 0]))            # wall x = 100, then y = 30
    for image, inv, odd in ((one, one, True), (two, lambda b: one(b) * [-1, 1, 1] + [200.0, 0, 0], False)):
        # departure: towards the image of the user; arrival: from the image of the base station
        geo = MirrorPaths(bs, p0, unit(image(p0) - bs)[None], unit(inv(bs) - p0)[None],
                          np.array([np.linalg.norm(image(p0) - bs)]), np.array([odd]))
        L, dod, doa = geo.at(move)
        assert np.allclose(L[:, 0], np.linalg.norm(image(move) - bs, axis=1))
        assert np.allclose(dod[:, 0], unit(image(move) - bs))
        assert np.allclose(doa[:, 0], unit(inv(bs) - move))


def test_moving_user_power_and_continuity():
    m = pg.TCSLModel("UMi", seed=4)
    tx, rx = pg.Transmitter(position=(0, 0, 10.0)), _walk(n=4001)
    for los in (True, False):
        ch = m.channel(tx, rx, 28e9, los=los)
        assert len(ch.segments) == 3
        p = 10 * np.log10(np.sum(np.abs(ch.coeff[:, 0, 0]) ** 2, -1))
        assert np.allclose(p, -ch.loss_db, atol=1e-6)
        # single paths fade in and out; none of them jumps within 1 cm
        a = np.abs(ch.coeff[:, 0, 0]) * 10 ** (ch.loss_db / 20)[:, None]    # without the shadow map
        assert np.abs(np.diff(a, axis=0)).max() < 0.03 * a.max()
        on = (a[1:] > 0) & (a[:-1] > 0)
        assert np.abs(np.diff(ch.delays, axis=0))[on].max() * tcsl.C <= 0.0101
    ch = m.channel(tx, rx, 28e9, los=True)
    d = np.linalg.norm(rx.track.positions - tx.position, axis=1)
    assert np.allclose(ch.delays[:, 0] * tcsl.C, d)                  # the direct path stays direct
    assert np.allclose(np.angle(ch.coeff[:, 0, 0, 0] * np.exp(2j * np.pi * 28e9 * d / tcsl.C)), 0, atol=1e-3)


def test_shadowing_and_state_are_correlated_in_space():
    m = pg.TCSLModel("UMi", seed=7)
    tx = pg.Transmitter(position=(0, 0, 10.0))
    near = [m.channel(tx, pg.Receiver(position=(80.0 + x, 0, 1.5)), 28e9, los=False).loss_db[0] for x in (0.0, 0.2)]
    assert abs(near[0] - near[1]) < 3.0
    g = np.random.default_rng(0)
    dev = []
    for _ in range(300):
        a = np.r_[g.uniform(-2000, 2000, 2), 0]
        r = [m.channel(pg.Transmitter(position=(0, 0, 10.0)), pg.Receiver(position=a + [x, 0, 1.5]), 28e9, los=False) for x in (0, 13.0)]
        dev.append([c.loss_db[0] - pg.ci_path_loss(np.linalg.norm(c.rx_positions[0] - [0, 0, 10.0]), 28e9, "UMi", False, False)[0]
                    for c in r])
    dev = np.array(dev)
    assert np.corrcoef(dev.T)[0, 1] == pytest.approx(np.exp(-1), abs=0.17)      # 13 m is the correlation distance
    state = [m.channel(tx, pg.Receiver(position=(60.0 + x, 0, 1.5)), 28e9).state for x in (0.0, 0.5)]
    assert state[0] == state[1]


def test_statistics_match_the_drops():
    m, tx = pg.TCSLModel("UMa", seed=3), pg.Transmitter(position=(0, 0, 25.0))
    drop = np.median([m.generate(200.0, 28e9, False).delay_spread() for _ in range(800)])
    ds = []
    for k in range(120):
        ch = m.channel(tx, _walk(50.0, 11, start=(200.0, 0.0, 1.5), heading=1.4 + 0.002 * k), 28e9, los=False)
        P = np.abs(ch.coeff[:, 0, 0]) ** 2
        mu = (P * ch.delays).sum(1) / P.sum(1)
        ds += list(np.sqrt((P * ch.delays ** 2).sum(1) / P.sum(1) - mu ** 2))
    assert np.median(ds) == pytest.approx(drop, rel=0.2)


def test_arrays_and_errors():
    m = pg.TCSLModel("InF", seed=2)
    tx = pg.Transmitter(position=(0, 0, 8.0), array=pg.AntennaArray(rows=1, cols=4))
    ch = m.channel(tx, _walk(20.0, 21, start=(15.0, 5.0, 1.5)), 142e9, xpr_db=25.0)
    assert ch.coeff.shape[:3] == (21, 1, 4) and np.all(np.isfinite(ch.coeff)) and np.all(np.isfinite(ch.delays))
    assert ch.frequency_response(1e9, 16).shape == (21, 16, 1, 4)
    with pytest.raises(ValueError):
        m.channel(tx, _walk(), 142e9, segment_length=40.0)
