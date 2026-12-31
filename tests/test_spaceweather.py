"""The Sun as a source of noise, the solar wind and the ionospheres of Mars and the Moon."""
import math

import numpy as np
import pytest

from propagon import deepspace as ds
from propagon import spaceweather as sw


def test_noise_of_the_sun():
    assert sw.solar_flux(2.8e9) == pytest.approx(69) and sw.solar_flux(2.8e9, 2 * ds.AU) == pytest.approx(69 / 4)
    flux, g = 1e6, 10 ** 0.3                                                             # a point source in a small antenna: S lambda^2 G / 8 pi k
    exact = flux * 1e-22 * (299792458 / 2.4e9) ** 2 * g / (8 * math.pi * 1.380649e-23)
    assert sw.sun_noise(2.4e9, 3.0, 0, flux=flux) == pytest.approx(exact, rel=0.01)
    t = [sw.sun_noise(8.42e9, 68.3, a, diameter=34) for a in (0, 0.5, 1, 2, 5)]
    assert 12000 < t[0] < 16000 and all(np.diff(t) < 0) and t[-1] < 5
    assert sw.disc_noise(8.42e9, 68.3, 0, 225, 0.26, 34) == pytest.approx(225, rel=0.1)     # a beam full of the Moon
    assert sw.burst_flux(100) == pytest.approx(3.2e6) and sw.burst_flux(10) < 0.1 * 3.2e6


def test_scintillation_follows_the_dsn_curves():
    assert sw.scintillation(8.42e9, 1.2) == 1 and sw.scintillation(32e9, 0.6) == 1
    assert sw.scintillation(8.42e9, 2.3) == pytest.approx(0.26, abs=0.02)
    assert 0.13 < sw.scintillation(32e9, 2.0) / sw.scintillation(8.42e9, 2.0) < 0.18 or sw.scintillation(32e9, 2.0) < 0.06
    a = np.linspace(0.5, 20, 300)
    for f in (2.3e9, 8.42e9, 15e9, 32e9):
        m = sw.scintillation(f, a)
        assert (np.diff(m) <= 0.0).all() and m[0] == 1 and m.min() >= 0


def test_fading_and_its_margin():
    assert sw.fade_margin(0) == 0 and sw.fade_margin(1) == pytest.approx(-10 * math.log10(-math.log(0.99)), abs=0.05)
    h = sw.conjunction_fading(8.42e9, 1.8, 2000, 50, seed=3)
    p = np.abs(h) ** 2
    m = sw.scintillation(8.42e9, 1.8)
    assert p.mean() == pytest.approx(1, abs=0.06) and p.std() / p.mean() == pytest.approx(m, rel=0.1)
    assert -10 * math.log10(np.quantile(p, 0.01)) == pytest.approx(sw.fade_margin(m), abs=1.2)
    assert sw.spectral_broadening(8.42e9, 1.0) == pytest.approx(2) and sw.spectral_broadening(32e9, 0.6) == pytest.approx(2)


def test_solar_wind_on_the_way():
    near, far = (sw.corona_electrons(ds.view("mars", t)) for t in ("2026-01-20", "2027-02-19"))
    assert near > 30 * far and 1e19 < near < 1e21
    assert isinstance(near, float) and sw.corona_electrons(ds.view("mars", ["2026-01-20", "2027-02-19"])) == pytest.approx([near, far])


def test_day_and_night_on_mars():
    noon, night = sw.mars_ionosphere(0), sw.mars_ionosphere(150)
    assert 0.8e16 < noon.electrons < 1.1e16 and 1e15 < night.electrons * 5 < 2e15            # MARSIS and MAVEN: 1e16 and 3e14
    assert 3.5e6 < noon.critical_frequency < 4.5e6 and 0.4e6 < night.critical_frequency < 0.9e6
    assert noon.delay(400e6) * 3e8 == pytest.approx(40.3 * noon.electrons / 400e6 ** 2, rel=0.01)
    top = noon.height[np.argmax(noon.density)]
    assert 118e3 < top < 128e3
    assert sw.mars_ionosphere(70).electrons < noon.electrons
    with pytest.raises(ValueError):
        sw.mars_ionosphere(10, time="noon")


def test_a_storm_stops_short_waves_and_not_uhf():
    s = sw.mars_ionosphere(150, storm=1)
    assert 2 * s.loss_db(5e6) > 13 and s.loss_db(400e6) < 0.05                              # the radars were blind, the relays worked
    assert s.loss_db(10e6) / s.loss_db(40e6) == pytest.approx(16, rel=0.2)
    lost = s.collisions * s.density / (s.collisions ** 2 + (2 * math.pi * 4e6) ** 2)
    assert 65e3 < s.height[np.argmax(lost)] < 76e3                                          # published: 70 km


def test_short_waves_over_the_horizon():
    i = sw.mars_ionosphere(30)
    assert i.reach(20e6)["longest"] is None and i.hop(20e6, 10) is None
    assert i.reach(3e6)["shortest"] < 20e3 and 300e3 < i.reach(8e6)["shortest"] < 800e3
    one = i.hop(8e6, 5)
    r = 3389.5e3                                                                             # not far from a mirror at its top
    flat = 2 * r * (math.acos(r * math.cos(math.radians(5)) / (r + one["top"])) - math.radians(5))
    assert flat < one["distance"] < 1.3 * flat and one["path"] > 0.9 * one["distance"] and one["loss_db"] > 0
    assert math.isinf(i.loss_db(3e6)) and math.isinf(i.loss_db(5e6, 10)) and i.loss_db(5e6) < 100


def test_moon_has_almost_none():
    assert sw.moon_ionosphere().critical_frequency < 0.2e6 and sw.moon_ionosphere().loss_db(400e6) == 0
    assert abs(sw.moon_ionosphere(6e8).critical_frequency - 220e3) < 5e3                       # the most, ITU-R P.2170-0


def test_noise_beside_the_sun_against_a_measured_dish():
    # upper envelope measured at the 34 m dish DSS-13 with a quiet Sun: DSN handbook 810-005, module 105, eqs. 10 and 11
    for fc, gain, near, far in ((8.42e9, 68.3, (5000, 6.6), (100, 1.4)), (32e9, 79.0, (1400, 5.1), (86, 1.4))):
        for a in (0.35, 0.5, 0.75, 1, 1.5, 2, 3):
            q, s = near if a <= 0.75 else far
            assert 0.35 < sw.sun_noise(fc, gain, a, diameter=34) / (q * np.exp(-s * a)) < 2.6
