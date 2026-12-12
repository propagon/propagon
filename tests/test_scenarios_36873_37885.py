"""TR 36.873 3D-UMa/UMi and TR 37.885 V2X scenarios, vehicle antennas."""
import json
from importlib import resources

import numpy as np
import pytest

import propagon as pg
from propagon import arrayant
from propagon.layout import Track
from propagon.scenarios import UMa3D, UMi3D, V2XHighway, V2XUrban, get_scenario
from propagon.scenarios.tr37885 import blockage_loss


def test_registered_and_tables():
    for n in ("3D-UMa", "3D-UMi", "V2X-Urban", "V2X-Highway"):
        assert get_scenario(n).name == n
    p = UMa3D().params("LOS", 2.0, 100.0, 1.5, 25.0)
    assert p.mu["DS"] == -7.03 and p.sigma["DS"] == 0.66 and p.mu["K"] == 9.0
    assert p.extra["c_theta_table"][12] == pytest.approx(1.04)     # 36.873 Table 7.3-4
    p = UMi3D().params("NLOS", 2.0, 100.0, 1.5, 10.0)
    assert p.n_clusters == 19 and p.c_asd == 10.0
    assert p.zod_offset == pytest.approx(-10 ** (-0.55 * 2 + 1.6))
    p = V2XUrban().params("NLOSv", 5.9, 100.0, 1.6, 1.6)
    assert p.mu["DS"] == pytest.approx(-0.4 * np.log10(6.9) - 7)
    assert p.mu["K"] == 0.0 and p.sigma["K"] == 4.5 and p.extra["c_zsd"] == 7.0


def test_pathloss_36873():
    sc = UMa3D()
    d = np.array([50.0, 300.0, 1000.0])
    d3 = np.hypot(d, 23.5)
    pl, sf = sc.pathloss(d, d3, 25.0, 1.5, 2.0, False)
    # ITU-R M.2135 macro NLOS with W = h = 20 m, fc = 2 GHz (TR 36.873 Table 7.2-1)
    ref = (161.04 - 7.1 * np.log10(20) + 7.5 * np.log10(20) - (24.37 - 3.7 * (20 / 25) ** 2)
           * np.log10(25) + (43.42 - 3.1 * np.log10(25)) * (np.log10(d3) - 3)
           + 20 * np.log10(2.0) - (3.2 * np.log10(17.625) ** 2 - 4.97))
    assert np.allclose(pl, np.maximum(ref, sc.pathloss(d, d3, 25.0, 1.5, 2.0, True)[0]))
    assert np.all(sf == 6.0)
    pl, _ = UMi3D().pathloss(d, np.hypot(d, 8.5), 10.0, 1.5, 2.0, False)
    assert pl[2] == pytest.approx(36.7 * np.log10(np.hypot(1000, 8.5)) + 22.7 + 26 * np.log10(2))


def test_o2i_36873_and_runs():
    sim = pg.Simulation("3D-UMa", fc=2e9, seed=3)
    tx = pg.Transmitter(position=np.array([0.0, 0.0, 25.0]))
    rx = pg.Receiver(track=Track.linear(np.array([200.0, 50.0, 1.5]), 0, 1, 1), indoor=True,
                     d2d_in=10.0)
    ls = sim.large_scale(tx, rx)
    assert ls["state"] == "O2I"
    # O2I loss = basic path loss + 20 + 0.5 * 10 dB, SF with sigma 7 dB
    assert ls["loss_db"].ravel()[0] - ls["pathloss_db"].ravel()[0] + ls["lsp"]["SF"] == \
        pytest.approx(25.0)
    ch = sim.run(tx, pg.Receiver(track=Track.linear(np.array([150.0, 30.0, 1.5]), 0, 2, 10)))
    assert np.isfinite(ch.coeff).all()


def test_v2x_states_and_blockage():
    rng = np.random.default_rng(1)
    assert blockage_loss(100, 3.0, 3.0, 1.6, rng) == 0.0      # both antennas above the blocker
    x = [blockage_loss(1000, 1.6, 1.6, 3.0, rng) for _ in range(4000)]   # case 2
    m = 9 + max(0, 15 * np.log10(1000) - 41)
    assert np.mean(x) == pytest.approx(m, abs=0.3)
    sc = V2XHighway()
    assert float(sc.p_los(100)) == pytest.approx(min(1, 2.1013e-6 * 1e4 - 0.2 + 1.0193))
    assert float(V2XUrban().p_los(200)) == pytest.approx(1.05 * np.exp(-0.0114 * 200))
    sim = pg.Simulation("V2X-Urban", fc=5.9e9, seed=2)
    tx = pg.Transmitter(position=np.array([0.0, 0.0, 1.6]))
    subs = [sim.large_scale(tx, pg.Receiver(track=Track.linear(np.array([150.0 + k, 0, 1.6]),
                                                               0, 1, 1)))["substate"]
            for k in range(300)]
    frac = subs.count("LOS") / len(subs)
    assert frac == pytest.approx(1.05 * np.exp(-0.0114 * 300), abs=0.08)
    sim = pg.Simulation(V2XUrban(street="different"), fc=5.9e9, seed=2)
    ls = sim.large_scale(tx, pg.Receiver(track=Track.linear(np.array([80.0, 40, 1.6]), 0, 1, 1)))
    assert ls["state"] == "NLOS"
    # dual mobility: both vehicles move
    txm = pg.Transmitter(track=Track.linear(np.array([0.0, 0, 1.6]), 0, 2.0, 20))
    ch = pg.Simulation("V2X-Highway", fc=5.9e9, seed=1).run(
        txm, pg.Receiver(track=Track.linear(np.array([60.0, 3.5, 1.6]), np.pi, 2.0, 20)))
    assert ch.coeff.shape[0] == 21


def test_vehicle_antennas():
    with resources.files("propagon.data").joinpath("tr37885_tables.json").open() as fh:
        vp = json.load(fh)["vehicle_patterns"]
    for band, fc in (("6GHz", 5.9e9), ("30-63GHz", 30e9)):
        for loc in ("front-bumper", "front-rooftop", "rear-rooftop", "rear-bumper"):
            a = arrayant.generate("vehicular", option=2, location=loc, fc=fc)
            assert 3.0 < float(a.directivity_dbi()[0]) < 16.0, (band, loc)
            b = arrayant.generate("vehicular", option=2, location=loc, fc=fc, normalize=False)
            peak = np.max(np.abs(b.e_theta) ** 2 + np.abs(b.e_phi) ** 2)
            assert 10 * np.log10(peak) == pytest.approx(vp[band][loc]["max_gain_dbi"])
    f = arrayant.generate("vehicular", option=1, location="front", fc=5.9e9, vehicle_type=1)
    r = arrayant.generate("vehicular", option=1, location="rear", fc=5.9e9, vehicle_type=1)
    t = np.array([np.pi / 2, np.pi / 2])
    p = np.array([0.0, np.pi])
    gf = np.abs(f.field_local(t, p)[0][..., 0]) ** 2
    gr = np.abs(r.field_local(t, p)[0][..., 0]) ** 2
    assert 10 * np.log10(gf[0] / gf[1]) == pytest.approx(20.0, abs=0.1)   # A_m = 20 dB
    assert np.allclose(gf, gr[::-1])
    roof = arrayant.generate("vehicular", option=1, location="roof", fc=5.9e9, vehicle_type=2)
    g = np.abs(roof.field_local(t, p)[0][..., 0]) ** 2
    assert g[0] == pytest.approx(g[1])                                     # omni in azimuth
    x = arrayant.generate("vehicular", option=2, location="front-rooftop", fc=5.9e9, pol=3)
    assert x.n_ports == 2
