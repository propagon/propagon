"""Gaseous absorption (ITU-R P.676-12 Annex 1) and sub-THz behaviour."""
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon.absorption import specific_attenuation

# Independent reference: ITU-Rpy 0.4.0 (P.676-12, gamma_exact) with 1013.25 hPa dry
# pressure, 7.5 g/m^3 and 288.15 K, i.e. total pressure 1013.25 hPa + e.
REF = {3.5: 7.80954355e-03, 22.235: 1.92270671e-01, 60.0: 1.47783166e+01,
       118.75: 1.94892829, 140.0: 9.23189399e-01, 183.31: 2.80204666e+01,
       300.0: 5.24708862}


def test_matches_reference_implementation():
    e = 7.5 * 288.15 / 216.7
    f = np.array(list(REF))
    g = specific_attenuation(f, pressure_hpa=1013.25 + e, humidity_gm3=7.5, temperature_k=288.15)
    np.testing.assert_allclose(g, list(REF.values()), rtol=1e-6)


def test_dry_air_has_no_water_lines():
    o, w = specific_attenuation(183.31, humidity_gm3=0.0, split=True)
    assert w == 0 and o < 0.1


def test_more_humidity_more_loss_in_d_band():
    assert specific_attenuation(140, humidity_gm3=20) > 2 * specific_attenuation(140, humidity_gm3=7.5)


def test_absorption_scales_paths_by_length():
    tr = pg.Track.static([80, 0, 1.5])
    ue = pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni"))
    bs = pg.Transmitter([0, 0, 10], pg.AntennaArray(1, 1, "V", "omni"))
    a = pg.Simulation("UMi", fc=60e9, seed=3).run(bs, ue)
    b = pg.Simulation("UMi", fc=60e9, seed=3, atmosphere=None).run(bs, ue)
    ratio_db = 20 * np.log10(np.abs(a.coeff[0, 0, 0]) / np.abs(b.coeff[0, 0, 0]))
    length = a.delays[0] * pg.SPEED_OF_LIGHT
    np.testing.assert_allclose(-ratio_db, specific_attenuation(60.0) * length / 1e3, rtol=1e-9)


def test_above_100ghz_warns_and_runs():
    with pytest.warns(pg.ExtrapolationWarning):
        sim = pg.Simulation("InH", fc=140e9, seed=1)
    tr = pg.Track.static([10, 3, 1.0])
    ch = sim.run(pg.Transmitter([0, 0, 3]), pg.Receiver(tr))
    assert np.all(np.isfinite(ch.coeff))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pg.Simulation("InH", fc=100e9)  # no warning at the edge of the range
    with pytest.raises(ValueError):
        pg.Simulation("InH", fc=2e12)
