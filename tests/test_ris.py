"""Reconfigurable intelligent surfaces."""
import numpy as np

import propagon as pg
from propagon.ris import RIS, ris_power_far_field

FC = 28e9
LAM = pg.wavelength(FC)


def _geom():
    tx = np.array([[50 * np.cos(0.5), 50 * np.sin(0.5), 0.0]])
    rx = np.array([[80 * np.cos(-0.3), 80 * np.sin(-0.3), 0.0]])
    return tx, rx


def test_far_field_matches_closed_form():
    tx, rx = _geom()
    r = RIS([0, 0, 0], rows=8, cols=8, fc=FC).focus(tx[0], rx[0])
    g, _ = r.cascade(tx, rx, FC)
    ref = ris_power_far_field(r, 50, 80, np.cos(0.5), np.cos(0.3))
    np.testing.assert_allclose(np.abs(g.sum()) ** 2, ref, rtol=1e-4)


def test_power_grows_with_square_of_cells():
    tx, rx = _geom()
    p = []
    for n in (8, 16):
        r = RIS([0, 0, 0], rows=n, cols=n, fc=FC).focus(tx[0], rx[0])
        p.append(np.abs(r.cascade(tx, rx, FC)[0].sum()) ** 2)
    np.testing.assert_allclose(p[1] / p[0], 16.0, rtol=0.02)


def test_quantisation_loss():
    tx, rx = _geom()
    full = RIS([0, 0, 0], rows=32, cols=32, fc=FC).focus(tx[0], rx[0])
    p0 = np.abs(full.cascade(tx, rx, FC)[0].sum()) ** 2
    for bits, expect_db in ((1, -3.92), (2, -0.91)):
        r = RIS([0, 0, 0], rows=32, cols=32, fc=FC).focus(tx[0], rx[0], bits=bits)
        loss = 10 * np.log10(np.abs(r.cascade(tx, rx, FC)[0].sum()) ** 2 / p0)
        assert abs(loss - expect_db) < 0.6


def test_large_specular_surface_acts_like_a_mirror():
    """Near field: a large surface at uniform phase reflects like a mirror,
    P = A^2 (lambda / (4 pi (d1 + d2)))^2 (Tang et al., near-field broadcasting)."""
    ratios = []
    for n in (800, 1200):
        r = RIS([0, 0, 0], rows=n, cols=n, fc=FC, gain_db=10 * np.log10(np.pi)).specular()
        g, _ = r.cascade(np.array([[2.0, 0, 0]]), np.array([[3.0, 0, 0]]), FC)
        ratios.append(np.abs(g.sum()) ** 2 / (0.81 * (LAM / (4 * np.pi * 5.0)) ** 2))
    assert 0.75 < np.mean(ratios) < 1.25


def test_nothing_behind_the_surface():
    r = RIS([0, 0, 0], rows=4, cols=4, fc=FC)
    g, _ = r.cascade(np.array([[-10.0, 1, 0]]), np.array([[10.0, 0, 0]]), FC)
    assert np.all(g == 0)


def test_run_ris_appends_a_path_and_matches_cascade():
    ris = RIS([0, 0, 10], rows=16, cols=16, fc=FC, orientation=(180, 0, 0))
    tx = pg.Transmitter([-60, 40, 10], pg.AntennaArray(1, 1, "V", "omni"))
    rx = pg.Receiver(pg.Track.static([-50, -30, 10]), pg.AntennaArray(1, 1, "V", "omni"))
    ris.focus(tx.position, rx.track.positions[0])
    sim = pg.Simulation("UMi", fc=FC, seed=1, atmosphere=None)
    only = sim.run_ris(tx, rx, ris, include_direct=False)
    g, _ = ris.cascade(tx.positions(1), rx.track.positions, FC)
    np.testing.assert_allclose(only.coeff[0, 0, 0, 0], g.sum(), rtol=1e-9)
    both = sim.run_ris(tx, rx, ris)
    direct = sim.run(tx, rx)
    assert both.coeff.shape[-1] == direct.coeff.shape[-1] + 1
    assert both.path_info["ris_paths"] == [direct.coeff.shape[-1]]


def test_focus_beats_mirror_off_specular():
    tx = np.array([[50 * np.cos(0.5), 50 * np.sin(0.5), 0.0]])
    rx = np.array([[80 * np.cos(-1.0), 80 * np.sin(-1.0), 0.0]])  # 29 deg off specular
    a = RIS([0, 0, 0], rows=16, cols=16, fc=FC).focus(tx[0], rx[0])
    b = RIS([0, 0, 0], rows=16, cols=16, fc=FC).specular()
    pa = np.abs(a.cascade(tx, rx, FC)[0].sum())
    pb = np.abs(b.cascade(tx, rx, FC)[0].sum())
    assert pa > 10 * pb
