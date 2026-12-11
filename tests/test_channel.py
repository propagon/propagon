import numpy as np

import propagon as pg
from propagon.clusters import generate_clusters
from propagon.scenarios import get_scenario


def _link(seed=1, x=120.0, spacing=0.01, n=None, scen="UMa", fc=3.5e9, **kw):
    sim = pg.Simulation(scen, fc=fc, seed=seed, **kw)
    bs = pg.Transmitter([0, 0, 25], pg.AntennaArray(2, 2, "X", "3gpp"), (0, 10, 0))
    tr = pg.Track.linear([x, 30, 1.5], heading=90, distance=2.0, speed=10.0,
                         spacing=spacing, n_snapshots=n)
    ue = pg.Receiver(tr, pg.AntennaArray(1, 1, "X", "omni"))
    return sim.run(bs, ue)


def test_shapes_and_reproducibility():
    a, b = _link(seed=4), _link(seed=4)
    assert a.coeff.shape[:3] == (201, 2, 8)
    np.testing.assert_array_equal(a.coeff, b.coeff)
    c = _link(seed=5)
    assert c.coeff.shape != a.coeff.shape or not np.allclose(a.coeff, c.coeff)


def test_clusters_basic():
    sc = get_scenario("UMa")
    p = sc.params("NLOS", 3.5, 200.0, 1.5, 25.0)
    lsp = dict(DS=300e-9, ASD=15.0, ASA=50.0, ZSD=3.0, ZSA=10.0, K=-np.inf)
    la = dict(aod=0.0, zod=95.0, aoa=180.0, zoa=85.0)
    c = generate_clusters(p, lsp, False, la, False, np.random.default_rng(0))
    assert abs(c.powers.sum() - 1) < 1e-12
    assert c.delays[0] == 0 and np.all(np.diff(c.delays) >= 0)
    assert c.n_paths == c.n_clusters + 4  # two strongest clusters -> 3 sub-clusters each


def test_smooth_evolution_along_track():
    ch = _link(spacing=0.005)
    lam = pg.wavelength(ch.fc)
    h = ch.frequency_response(20e6, 16)[:, :, 0, 0]  # (T, F)
    # neighbouring snapshots (lambda/17 apart) are strongly correlated
    c = np.abs(np.sum(h[1:] * h[:-1].conj())) / np.sqrt(
        np.sum(np.abs(h[1:]) ** 2) * np.sum(np.abs(h[:-1]) ** 2))
    assert c > 0.9
    # delays drift by at most the distance travelled
    assert np.max(np.abs(np.diff(ch.delays, axis=0))) <= 0.005 / pg.SPEED_OF_LIGHT * 1.0001
    assert 0.005 < lam


def test_average_gain_matches_pathloss():
    sim = pg.Simulation("UMi", fc=3.5e9, seed=11)
    bs = pg.Transmitter([0, 0, 10], pg.AntennaArray(1, 1, "V", "omni"))
    rng = np.random.default_rng(2)
    err = []
    for _ in range(150):
        xy = rng.uniform(30, 300, 2) * rng.choice([-1, 1], 2)
        ue = pg.Receiver(position=[xy[0], xy[1], 1.5], array=pg.AntennaArray(1, 1, "V", "omni"))
        ch = sim.run(bs, ue)
        err.append(ch.received_power_db()[0] + ch.loss_db[0])
    # V-V omni link: mean power is ~0 dB relative to the path loss (XPR leaks a little)
    assert abs(10 * np.log10(np.mean(10 ** (np.array(err) / 10)))) < 1.5


def test_los_doppler_matches_speed():
    sim = pg.Simulation("RMa", fc=2e9, seed=0)
    bs = pg.Transmitter([0, 0, 35])
    speed = 30.0
    tr = pg.Track.linear([-50, 10, 1.5], heading=0, distance=1.0, speed=speed, spacing=0.01)
    ch = sim.run(bs, pg.Receiver(tr))
    assert ch.los
    ph = np.unwrap(np.angle(ch.coeff[:, 0, 0, 0]))
    fd = np.diff(ph) / np.diff(ch.times) / (2 * np.pi)
    v = bs.position - tr.positions[:-1]
    cosang = v[:, 0] / np.linalg.norm(v, axis=1)
    expected = speed / pg.wavelength(2e9) * cosang
    np.testing.assert_allclose(fd, expected, rtol=0.02)


def test_spherical_waves_reduce_to_plane_waves_far_away():
    a = _link(n=3, spherical_waves=False, x=300)
    b = _link(n=3, spherical_waves=True, x=300)
    pa = np.sum(np.abs(a.coeff) ** 2)
    pb = np.sum(np.abs(b.coeff) ** 2)
    assert abs(10 * np.log10(pa / pb)) < 0.5
