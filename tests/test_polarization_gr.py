"""v1.5: explicit ground reflection (TR 38.901 Sec. 7.6.8) and the geometric
(Jones-calculus) polarization model."""
import numpy as np
import pytest

import propagon as pg
from propagon.geometry import SPEED_OF_LIGHT as C


def _two_ray(d, fc=28e9, eps=5.0 - 0.1j, htx=25.0, hrx=1.5):
    tx = pg.Transmitter([0, 0, htx])
    rx = pg.Receiver(position=[d, 0, hrx])
    return pg.Simulation("TwoRayGR", fc=fc, seed=1, ground_reflection=eps).run(tx, rx), tx, rx


@pytest.mark.parametrize("d", [20.0, 80.0, 300.0])
def test_ground_path_matches_two_ray_formula(d):
    eps, htx, hrx, fc = 5.0 - 0.1j, 25.0, 1.5, 28e9
    ch, _, _ = _two_ray(d, fc, eps, htx, hrx)
    gi = ch.path_info["ground_reflection"]
    assert gi == 1 and ch.coeff.shape[-1] == 2
    d3 = np.hypot(d, htx - hrx)
    dgr = np.hypot(d, htx + hrx)
    assert np.isclose(ch.delays[0, gi] - ch.delays[0, 0], (dgr - d3) / C, rtol=1e-9, atol=1e-15)
    # vertical (theta) polarization over flat ground: parallel Fresnel coefficient
    cos_t = -(htx + hrx) / dgr
    root = np.sqrt(eps - (1 - cos_t ** 2))
    r_par = (eps * cos_t + root) / (eps * cos_t - root)
    k0 = 2 * np.pi * fc / C
    expect = r_par * d3 / dgr * np.exp(-1j * k0 * (dgr - d3))
    ratio = ch.coeff[0, 0, 0, gi] / ch.coeff[0, 0, 0, 0]
    # (small residual: gaseous absorption over the extra ground-path length)
    assert abs(ratio - expect) < 1e-4 * abs(expect)


def test_ground_reflection_switches_and_materials():
    tx = pg.Transmitter([0, 0, 10])
    rx = pg.Receiver(position=[60, 0, 1.5])
    off = pg.Simulation("TwoRayGR", fc=3.5e9, seed=1, ground_reflection=False).run(tx, rx)
    assert off.coeff.shape[-1] == 1 and "ground_reflection" not in off.path_info
    for g in ("wet-ground", "random"):
        ch = pg.Simulation("TwoRayGR", fc=3.5e9, seed=1, ground_reflection=g).run(tx, rx)
        assert ch.coeff.shape[-1] == 2
        assert np.real(ch.path_info["ground_permittivity"]) > 1
    # default 3GPP scenarios leave GR off; it can be added to a stochastic LOS link
    uma = pg.Simulation("UMa", fc=3.5e9, seed=2).run(tx, pg.Receiver(position=[40, 0, 1.5]))
    assert "ground_reflection" not in uma.path_info
    sim = pg.Simulation("UMa", fc=3.5e9, seed=2, ground_reflection="medium-dry-ground")
    ch = sim.run(tx, pg.Receiver(position=[40, 0, 1.5]))
    if ch.los:
        assert ch.path_info["ground_reflection"] == ch.coeff.shape[-1] - 1
        assert len(ch.path_info["power"]) == ch.coeff.shape[-1]


def test_two_ray_fading_has_nulls():
    d = np.linspace(5, 400, 400)
    g = []
    for x in d:
        ch, _, _ = _two_ray(x)
        g.append(abs(ch.coeff[0, 0, 0].sum()) ** 2)
    fs = (C / (4 * np.pi * 28e9 * np.hypot(d, 23.5))) ** 2
    rel = 10 * np.log10(np.array(g) / fs)
    assert rel.min() < -10 and rel.max() > 3


def test_geometric_jones_matrices_are_power_preserving():
    from propagon.clusters import generate_clusters  # noqa: F401  (import check)
    tx = pg.Transmitter([0, 0, 25])
    rx = pg.Receiver(position=[200, 50, 1.5])
    ch = pg.Simulation("UMa", fc=3.5e9, seed=4, polarization="geometric").run(tx, rx)
    J = ch.clusters.jones
    assert J is not None
    col1 = np.abs(J[..., 0]) ** 2 + np.abs(J[..., 2]) ** 2
    col2 = np.abs(J[..., 1]) ** 2 + np.abs(J[..., 3]) ** 2
    assert np.allclose(col1, 1) and np.allclose(col2, 1)
    with pytest.raises(ValueError):
        pg.Simulation("UMa", fc=3.5e9, polarization="circular")


def test_geometric_xpr_follows_table():
    vals = {}
    for pol in ("3gpp", "geometric"):
        x = []
        for s in range(60):
            ch = pg.Simulation("UMa", fc=3.5e9, seed=s, polarization=pol).run(
                pg.Transmitter([0, 0, 25]), pg.Receiver(position=[300, 80, 1.5]))
            x.append(10 * np.log10(np.median(ch.clusters.xpr)))
        vals[pol] = np.median(x)
    # both models draw the per-ray XPR around the scenario's mu_XPR
    assert abs(vals["geometric"] - vals["3gpp"]) < 2.0


def _ds(c):
    p, t = c.clusters.powers, c.clusters.delays
    return np.sqrt((p * t ** 2).sum() / p.sum() - ((p * t).sum() / p.sum()) ** 2)


def test_alternative_multifrequency_method():
    tx = pg.Transmitter([0, 0, 25])
    rx = pg.Receiver(position=[200, 50, 1.5])
    chs = pg.Simulation("UMa", fc=3.5e9, seed=3).run_multifrequency(
        tx, rx, [2e9, 6e9, 28e9], method="alternative")
    d0 = chs[0].clusters.delays
    for c in chs[1:]:   # cluster delays are frequency-independent (Sec. 7.6.5.1)
        assert np.allclose(c.clusters.delays, d0)
        assert c.clusters.delays.size == d0.size
    assert not np.allclose(chs[0].clusters.powers, chs[-1].clusters.powers)
    with pytest.raises(ValueError):
        pg.Simulation("UMa", fc=3.5e9).run_multifrequency(tx, rx, [2e9], method="x")


def test_alternative_method_reproduces_delay_spread():
    tx = pg.Transmitter([0, 0, 25])
    r = []
    for s in range(60):
        rx = pg.Receiver(position=[150 + 3 * s, 80, 1.5])
        chs = pg.Simulation("UMa", fc=3.5e9, seed=s).run_multifrequency(
            tx, rx, [2e9, 28e9], method="alternative")
        r.append([_ds(c) / c.lsp["DS"] for c in chs])
    med = np.median(r, axis=0)
    assert np.all(np.abs(med - 1) < 0.25)
    # single-frequency use: anchor_fc on the simulation itself
    ch = pg.Simulation("UMa", fc=28e9, seed=1, anchor_fc=2e9).run(tx, pg.Receiver(position=[90, 9, 1.5]))
    assert np.isfinite(ch.coeff).all()
