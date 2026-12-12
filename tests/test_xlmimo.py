"""Near field and spatial non-stationarity on large arrays."""
import numpy as np

import propagon as pg
from propagon.xlmimo import Visibility, rayleigh_distance

FC = 28e9
LAM = pg.wavelength(FC)


def _link(arr, ue_pos, **kw):
    sim = pg.Simulation("UMi", fc=FC, seed=5, atmosphere=None, **kw)
    bs = pg.Transmitter([0, 0, 10], arr)
    ue = pg.Receiver(pg.Track.static(ue_pos), pg.AntennaArray(1, 1, "V", "omni"))
    return sim.run(bs, ue)


def test_rayleigh_distance():
    arr = pg.AntennaArray(1, 256, "V", "omni", fc=FC)
    np.testing.assert_allclose(rayleigh_distance(arr), 2 * (255 * LAM / 2) ** 2 / LAM)


def test_spherical_equals_plane_for_small_array():
    arr = pg.AntennaArray(2, 2, "V", "omni", fc=FC)
    a = _link(arr, [120, 30, 1.5])
    b = _link(arr, [120, 30, 1.5], spherical_waves=True)
    ha, hb = a.coeff[0, 0].ravel(), b.coeff[0, 0].ravel()
    assert abs(np.vdot(ha, hb)) / (np.linalg.norm(ha) * np.linalg.norm(hb)) > 0.999


def test_near_field_los_phase_is_spherical():
    arr = pg.AntennaArray(1, 256, "V", "omni", fc=FC)      # 1.37 m, Rayleigh distance 348 m
    ue = np.array([12.0, 2.0, 10.0])                        # same height, deep near field
    ch = _link(arr, ue, spherical_waves=True)
    if not ch.los:
        return
    h = ch.coeff[0, 0, :, 0]
    el = arr.positions_gcs((0, 0, 0)) + np.array([0, 0, 10.0])
    d = np.linalg.norm(el - ue, axis=1)
    ref = np.exp(-1j * 2 * np.pi * d / LAM)
    corr = abs(np.vdot(ref, h)) / (np.linalg.norm(ref) * np.linalg.norm(h))
    assert corr > 0.999
    plane = _link(arr, ue).coeff[0, 0, :, 0]
    corr_p = abs(np.vdot(ref, plane)) / (np.linalg.norm(ref) * np.linalg.norm(plane))
    assert corr_p < 0.5                                     # plane waves are wrong here


def test_visibility_fraction_and_correlation():
    arr = pg.AntennaArray(1, 512, "V", "omni", fc=FC)       # 2.7 m aperture
    v = Visibility(fraction=0.4, corr_length=0.3, transition=0.0)
    m = v.mask(arr, 400, np.random.default_rng(1))
    assert abs(m.mean() - 0.4) < 0.05
    # neighbouring elements nearly always agree, far ones less often
    near = np.mean(m[:, :-1] == m[:, 1:])
    far = np.mean(m[:, :256] == m[:, 256:])
    assert near > 0.97 and far < near


def test_visibility_one_changes_nothing():
    arr = pg.AntennaArray(1, 64, "V", "omni", fc=FC)
    a = _link(arr, [60, -20, 1.5])
    b = _link(arr, [60, -20, 1.5], visibility=Visibility(fraction=1.0))
    np.testing.assert_allclose(a.coeff, b.coeff)


def test_visibility_creates_power_variation_across_array():
    arr = pg.AntennaArray(1, 512, "V", "omni", fc=FC)
    for seed in range(6):
        sim = pg.Simulation("UMi", fc=FC, seed=seed, atmosphere=None,
                            visibility=Visibility(0.5, 0.3))
        ch = sim.run(pg.Transmitter([0, 0, 10], arr),
                     pg.Receiver(pg.Track.static([80, 60, 1.5]), pg.AntennaArray(1, 1, "V", "omni")))
        if not ch.los:
            break
    p = np.sum(np.abs(ch.coeff[0, 0]) ** 2, axis=-1)
    assert 10 * np.log10(p.max() / p.min()) > 3.0
