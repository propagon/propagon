"""Input that cannot be meant is refused with a message that says what is wrong, instead of a number that nobody notices."""
import warnings

import numpy as np
import pytest

from propagon import _limits, deepspace, laser, lunanet, orbit, planets, spaceweather, surface
from propagon.itu import p2170

DAY = "2027-01-01"
LATITUDE, HZ, ELEVATION = "latitude in degrees is", "must be given in Hz", "elevation in degrees is"
WRONG = {
    "sky": (lambda: deepspace.sky("mars", 120, 0, DAY), LATITUDE),
    "height of the Sun": (lambda: deepspace.sun_height("moon", 120, 0, DAY), LATITUDE),
    "contact": (lambda: deepspace.contact(deepspace.mars_orbiters(), 100, 0, days=1), LATITUDE),
    "navigation": (lambda: deepspace.navigation(95, 0, DAY), LATITUDE),
    "stationary": (lambda: deepspace.stationary_view("mars", 100, 0), LATITUDE),
    "way": (lambda: planets.travel("mars", (99, 0), 0, 1000), LATITUDE),
    "map": (lambda: planets.fetch_heights("mars", 120, 10, 1000), LATITUDE),
    "map without a number": (lambda: planets.fetch_heights("mars", float("nan"), 10, 1000), LATITUDE),
    "line": (lambda: planets.fetch_profile("mars", (10, 10), (100, 10)), LATITUDE),
    "skyline": (lambda: planets.skyline("mars", 100, 10), LATITUDE),
    "field": (lambda: planets.mars_field([0, 99], 0), LATITUDE),
    "turned wave": (lambda: spaceweather.mars_rotation(4e8, 100, 0), LATITUDE),
    "position on the Moon": (lambda: lunanet.position(100, 0), LATITUDE),
    "ground at the pole": (lambda: planets.ground_temperature(8.4e9, latitude=100), LATITUDE),
    "view from the ground": (lambda: deepspace.mars_orbiters().ue_perspective(100, 0), LATITUDE),
    "longitude": (lambda: planets.fetch_heights("mars", 10, 500, 1000), "longitude in degrees is 500"),
    "size": (lambda: planets.fetch_heights("mars", 10, 10, 0), "size in m is 0"),
    "negative size": (lambda: planets.fetch_heights("mars", 10, 10, (1000, -5)), "size in m is -5"),
    "no length": (lambda: planets.fetch_profile("mars", (10, 10), azimuth=90, length=0), "length in m is 0"),
    "Earth": (lambda: planets.fetch_heights("earth", 10, 50, 1000), "for the Earth use"),
    "map of the other world": (lambda: planets.fetch_heights("moon", 10, 50, 1000, source="mars-200m"), "map of the planet Mars"),
    "band in GHz": (lambda: deepspace.allowed(8.4), "8.4 GHz is 8.4e9"),
    "dish in GHz": (lambda: deepspace.dish_gain(34, 8.4), HZ),
    "link in GHz": (lambda: deepspace.Link(fc=8.4), HZ),
    "link up in GHz": (lambda: deepspace.Uplink(fc=7.2), HZ),
    "weather in GHz": (lambda: deepspace.weather_loss_db(32), HZ),
    "landing in MHz": (lambda: deepspace.landing().silence(401.6), "401.6 MHz is 401.6e6"),
    "Sun in GHz": (lambda: spaceweather.solar_flux(8.4), HZ),
    "Moon in GHz": (lambda: spaceweather.moon_noise(8.4, 50), HZ),
    "flicker in GHz": (lambda: spaceweather.scintillation(8.4, 5), HZ),
    "one of several": (lambda: spaceweather.scintillation([8.4e9, 32], 5), "32 GHz is 32e9"),
    "air in GHz": (lambda: planets.mars_zenith_loss_db(8.4), HZ),
    "ground in GHz": (lambda: planets.moon_brightness(2.0), HZ),
    "shield in Hz": (lambda: planets.shielding_db(1.0, 500e3), HZ),
    "lines in MHz": (lambda: surface.ground_lines("mars", -4.59, 137.44, 433), "433 MHz is 433e6"),
    "relay below the ground": (lambda: deepspace.RelayLink().budget(-10), ELEVATION),
    "air below the ground": (lambda: planets.mars_zenith_loss_db(8.4e9, 0), ELEVATION),
    "telescope": (lambda: laser.field_of_view(1.0, 0.1, 120), ELEVATION),
    "behind the Sun": (lambda: spaceweather.scintillation(8.4e9, -5), "angle from the Sun"),
    "night": (lambda: spaceweather.mars_ionosphere(200), "Sun from straight up"),
    "distance in AU": (lambda: spaceweather.solar_flux(8.4e9, 1.5), "distance from the Sun in m"),
    "always without a signal": (lambda: spaceweather.fade_margin(0.5, 1.0), "share of the time"),
    "index": (lambda: spaceweather.fade_margin(3.0), "scintillation index is 3"),
    "dish": (lambda: deepspace.dish_gain(-34, 8.4e9), "diameter in m is -34"),
    "soil": (lambda: planets.martian_soil(0.5), "permittivity is 0.5"),
    "density in kg/m3": (lambda: planets.rock("moon", 3000), "density in g/cm3 is 3000"),
    "dust": (lambda: planets.mars_dust(-1), "optical depth is -1"),
    "pressure in Pa": (lambda: planets.mars_air(610), "pressure in hPa is 610"),
    "orbit in km": (lambda: orbit.Constellation.walker_delta(550, 53, 2, 2), "lowest height of an orbit in m is 550"),
    "orbit in the ground": (lambda: orbit.orbit_period(altitude_m=-9e6, body=planets.MARS), "size of the orbit"),
    "end before the start": (lambda: deepspace.conjunctions("2030-01-01", "2027-01-01"), "end must lie after"),
    "spacecraft": (lambda: deepspace.landing("Viking 9"), "unknown spacecraft 'Viking 9'"),
    "antenna on the ground": (lambda: p2170(np.arange(0, 1000, 50.0), np.zeros(20), 1e9, 0, 1.5), "0.5 m to 3 km"),
    "P.2170 in GHz": (lambda: p2170(np.arange(0, 1000, 50.0), np.zeros(20), 1.0, 10, 1.5), "20 MHz"),
}


@pytest.mark.parametrize("name", WRONG)
def test_wrong_input_is_named(name):
    call, words = WRONG[name]
    with pytest.raises(ValueError, match=words):
        call()


def test_good_input_passes():
    _limits.place(90, -180)
    _limits.place([-90, 0, 90], [0, 359.9, 360])
    _limits.frequency([1e5, 433e6, 1.93e14])
    _limits.frequency(3e4, 1e4)
    _limits.between("the hour", None, 0, 24)
    _limits.above("the size", None)
    with pytest.raises(ValueError, match="at least 2"):
        _limits.between("the order", 1, 2)


def test_years_without_known_orbits_are_named():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deepspace.view("mars", "1800-01-02")
        deepspace.view("mars", "2050-12-30")
    with pytest.warns(RuntimeWarning, match="1800 to 2050"):
        deepspace.view("mars", "2100-01-01")
