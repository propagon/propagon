import numpy as np

import propagon as pg
from propagon.geometry import unit_vector


def test_3gpp_element_boresight_gain():
    a = pg.AntennaArray(1, 1, "V", "3gpp", fc=3.5e9)
    g = pg.array_gain_db(a, 90.0, 0.0)
    assert abs(g - 8.0) < 1e-6
    # 30 dB front-to-back limit
    assert abs(pg.array_gain_db(a, 90.0, 180.0) - (8.0 - 30.0)) < 1e-6


def test_electrical_tilt_points_beam():
    a = pg.AntennaArray(10, 1, "V", "omni", fc=6e9, electrical_tilt=102.0)
    th = np.linspace(60, 140, 801)
    g = pg.array_gain_db(a, th, 0.0)
    assert abs(th[np.argmax(g)] - 102.0) < 0.5
    assert abs(g.max() - 10.0) < 0.1  # 10 elements -> 10 dB array gain


def test_polarization_rotation():
    a = pg.AntennaArray(1, 1, "X", "omni", fc=3e9)
    d = unit_vector(np.pi / 2, 0.0)
    ft, fp = a.field_gcs(d, (0, 0, 0))
    np.testing.assert_allclose(np.abs(ft), [np.cos(np.pi / 4)] * 2, atol=1e-12)
    np.testing.assert_allclose(np.abs(fp), [np.sin(np.pi / 4)] * 2, atol=1e-12)
    # a V element rotated by 90 deg slant becomes H
    ft, fp = pg.AntennaArray(1, 1, "V", "omni", fc=3e9).field_gcs(d, (0, 0, 90))
    assert abs(ft[0]) < 1e-12 and abs(abs(fp[0]) - 1) < 1e-12


def test_bearing_rotates_pattern():
    a = pg.AntennaArray(1, 1, "V", "3gpp", fc=3e9)
    assert abs(pg.array_gain_db(a, 90.0, 120.0, (120, 0, 0)) - 8.0) < 1e-6


def test_gain_broadcasts_scalar_and_vector_angles():
    a = pg.AntennaArray(1, 1, "V", "3gpp", fc=3e9)
    assert pg.array_gain_db(a, 90.0, np.linspace(-90, 90, 7)).shape == (7,)
