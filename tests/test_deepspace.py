"""Positions, links and relays between the Earth, the Moon and Mars."""
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from propagon import deepspace as ds


REFERENCE = [
    ('mars', (215734000000.0, -246006000000.0, -113936300000.0), 0.05),
    ('moon', (-323198900.0, 154620700.0, 47926950.0), 0.02),
    ('sun', (59734830000.0, -123377000000.0, -53481720000.0), 0.01),
]


def days(start, n, step=1.0):
    return [datetime.fromisoformat(start).replace(tzinfo=timezone.utc) + timedelta(days=step * i) for i in range(n)]


def test_positions_against_jpl_de421():
    # DE421 (JPL), 2028-01-15 00:00 UTC, against the Earth, metres
    for body, true, angle in REFERENCE:
        p = ds.position(body, "2028-01-15", "earth")
        assert ds._angle(p, np.array(true)) < angle
        assert np.linalg.norm(p) == pytest.approx(np.linalg.norm(true), rel=5e-4)


def test_light_time_and_known_conjunctions():
    v = ds.view("mars", days("2020-01-01", 2400, 5))
    assert 3.0 < v.light_time.min() / 60 < 3.6 and 22.0 < v.light_time.max() / 60 < 22.4
    found = ds.conjunctions("2021-01-01", "2026-06-01")
    assert [str(c["closest"].date()) for c in found] == ["2021-10-08", "2023-11-18", "2026-01-09"]
    assert found[1]["angle"] < 0.2 and 14 < found[1]["days"] < 17


def test_seasons_of_mars():
    for day, season in (("2022-12-26", 0), ("2025-05-29", 90), ("2024-11-12", 0)):         # known equinoxes and solstice
        assert abs((ds.mars_season(day) - season + 180) % 360 - 180) < 1


def test_earth_over_the_moon():
    t = days("2027-01-01", 1500, 0.25)
    near, pole, far = (ds.sky("moon", lat, lon, t) for lat, lon in ((0, 0), (-90, 0), (0, 180)))
    assert near["elevation"].min() > 79 and not far["visible"].any()                       # one face looks at the Earth
    assert 6.4 < pole["elevation"].max() < 7.2 and 0.4 < pole["visible"].mean() < 0.6       # two weeks of every month
    assert abs(pole["sun_elevation"]).max() < 1.7
    hidden = ds.sky("moon", -90, 0, t, skyline=([0, 180], [30, 30]))
    assert not hidden["visible"].any()


def test_one_time_gives_numbers():
    s = ds.sky("mars", 18.44, 77.45, "2028-01-15T12:00")
    assert np.ndim(s["elevation"]) == 0 and ds.sun_height("mars", 18.44, 77.45, "2028-01-15T12:00") == pytest.approx(s["sun_elevation"])
    assert ds.station_sky("Goldstone", "2028-01-15")["distance"] == pytest.approx(ds.view("mars", "2028-01-15").distance, rel=1e-3)
    with pytest.raises(ValueError, match="unknown body"):
        ds.position("pluto", "2028-01-15")


def test_stationary_satellites_of_mars_hold_their_place():
    c = ds.mars_orbiters("stationary")
    lat, lon, _ = c.ground_track(["2027-01-01", "2027-01-11"])
    assert abs(lat).max() < 1e-6 and abs(lon[:, 1] - lon[:, 0]).max() < 0.2
    assert len(ds.mars_orbiters().ground_track(["2027-01-01"])[0]) == 3
    with pytest.raises(ValueError, match="separately"):
        ds.mars_orbiters(("stationary", "Mars Odyssey"))


def test_two_frequencies_remove_the_plasma():
    from propagon.spaceweather import plasma_delay
    a, b = 1.0 + plasma_delay(8.4e9, 1e19), 1.0 + plasma_delay(32e9, 1e19)
    assert a - 1 > 1e-8 and ds.noise_free_delay(a, 8.4e9, b, 32e9) == pytest.approx(1.0, abs=1e-13)


def test_link_from_mars():
    far = ds.Link().budget("2026-02-01")                                                   # 2.4 au, 5 degrees from the Sun
    assert 0.6e6 < far["data_rate"] < 2.4e6                                                # the orbiter MRO sends about 0.6 Mbit/s
    near = ds.Link().budget("2027-02-19")
    assert near["data_rate"] > 8 * far["data_rate"] and near["fade_margin_db"] == 0
    assert ds.Link(max_rate=6e6).budget("2027-02-19")["data_rate"] == 6e6
    many = ds.Link().budget(["2026-02-01", "2027-02-19"])
    assert many["data_rate"] == pytest.approx([far["data_rate"], near["data_rate"]])
    assert ds.Link(burst_sfu=1e6).budget("2026-02-01")["noise_k"] > 20 * far["noise_k"]
    assert ds.Link("moon", 8.42e9).budget("2027-01-01")["moon_noise_k"] > 150
    with pytest.raises(ValueError, match="no receiver"):
        ds.Link(station="70 m", fc=32e9).budget("2027-01-01")


def test_remedies_near_the_sun():
    rows = {r["name"]: r for r in ds.remedies(ds.Link(), "2026-01-09")}
    first = rows["as it is"]
    assert first["scintillation"] == 1 and first["sun_angle"] < 1
    assert rows["Ka-band"]["data_rate"] > 20 * first["data_rate"]
    relay = next(r for n, r in rows.items() if n.startswith("relay"))
    assert relay["sun_angle"] > 20 and relay["scintillation"] < 0.05


def test_relay_goes_around_the_sun():
    a, b = ds.relay_view("2026-01-09", 60)
    assert a.distance == pytest.approx(ds.AU, rel=0.02) and min(a.sun_angle, b.sun_angle) > 25
    assert math.isclose(a.sun_angle, 60, abs_tol=1.5)


def test_places_and_their_hills():
    mars, moon = ds.places("mars"), ds.places("moon")
    assert len(mars) == len(moon) == 12 and set(ds.places()) == set(mars) | set(moon)
    t = days("2027-01-01", 120, 0.5)
    seen = {k: ds.sky("moon", p["lat"], p["lon"], t, skyline=p["skyline"])["visible"].mean() for k, p in moon.items()}
    assert seen["apollo11"] == 1 and seen["change4"] == 0 and seen["malapert"] > seen["southridge"] > 0.2
