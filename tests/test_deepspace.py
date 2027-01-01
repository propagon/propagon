"""Positions, links and relays between the Earth, the Moon and Mars."""
import dataclasses
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from propagon import deepspace as ds
from propagon.orbit import OMEGA_EARTH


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
    assert ds.mars_orbiters().names == ["Mars Reconnaissance Orbiter", "Trace Gas Orbiter"]
    # the orbit of Mars Reconnaissance Orbiter is frozen: 255 km over the south pole and 320 km over the north pole, also two months later
    mro, t = ds.mars_orbiters("Mars Reconnaissance Orbiter"), np.arange(60 * 88775, 62 * 88775, 20.0)
    lat, _, height = (v[0] for v in mro.ground_track(t))
    assert height[lat < -87].max() < 256e3 and height[lat > 87].min() > 319e3
    south, north = (ds.contact(mro, q, 0, min_elevation=10, days=12)["minutes"] for q in (-70, 70))
    assert 1.3 < north / south < 1.55                                                 # it is seen longer from the north, where it flies higher
    both = (mro + ds.mars_orbiters("Trace Gas Orbiter")).subset([0])
    assert both.frozen.all() and np.allclose(both.eci(t[:3]), mro.eci(t[:3]))
    free = ds.mars_orbiters("Mars Reconnaissance Orbiter")
    free.frozen[:] = False
    assert np.degrees(free.j2_rates()[1][0]) * 88775 == pytest.approx(-5.85, abs=0.02) and mro.j2_rates()[1][0] == 0
    round_, held = ds.mars_orbiters("Trace Gas Orbiter"), ds.mars_orbiters("Trace Gas Orbiter")
    held.frozen[:] = False
    assert np.allclose(round_.eci(t[:50]), held.eci(t[:50]), atol=1.0)                 # on a circle there is no lowest point to hold
    assert len(ds.mars_orbiters(("Mars Reconnaissance Orbiter", "Mars Odyssey", "Trace Gas Orbiter")).ground_track(["2027-01-01"])[0]) == 3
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
    assert ds.Link("moon").budget("2027-01-01")["body_noise_k"] > 150 and 0.2 < near["body_noise_k"] < 0.5      # the Moon fills the beam, Mars does not
    with pytest.raises(ValueError, match="no receiver"):
        ds.Link(station="70 m", fc=32e9).budget("2027-01-01")


def test_remedies_near_the_sun():
    rows = {r["name"]: r for r in ds.remedies(ds.Link(), "2026-01-09")}
    first = rows["as it is"]
    assert first["scintillation"] == 1 and first["sun_angle"] < 1 and 8e3 < first["data_rate"] < 25e3
    gain = {n: r["data_rate"] / first["data_rate"] for n, r in rows.items()}
    assert gain["Ka-band"] > 8 and gain["bits mixed over 10 seconds"] > 8 and 2 < gain["bits mixed within each block"] < 10 and 1.5 < gain["four 34 m antennas"] < gain["70 m antenna"] < 6
    assert 10 < gain["lost blocks sent again"] < gain["bits mixed over 10 seconds"] and "lose 50 %" in rows["lost blocks sent again"]["note"]
    calm = {r["name"]: r["data_rate"] for r in ds.remedies(ds.Link(), "2027-02-19")}                          # far from the Sun these change nothing
    assert calm["lost blocks sent again"] == calm["as it is"] == pytest.approx(calm["bits mixed over 10 seconds"]) == pytest.approx(calm["bits mixed within each block"])
    assert [sum("mixed" in r["name"] for r in ds.remedies(ds.Link(interleaver=q), "2026-01-09")) for q in (None, "block", 10.0)] == [2, 1, 0]
    relay = next(r for n, r in rows.items() if n.startswith("relay"))
    assert relay["sun_angle"] > 20 and relay["scintillation"] < 0.05


def test_rate_and_reserve_near_the_sun_fit_each_other():
    from propagon import spaceweather as sw
    ways = (dict(block_bits=0), {}, dict(ideal_receiver=True), dict(interleaver="block"), dict(interleaver=10.0))
    slow, usual, ideal, block, long = (ds.Link(**k).budget("2026-01-09") for k in ways)
    assert slow["fade_margin_db"] == pytest.approx(sw.fade_margin(1.0)) and slow["data_rate"] < usual["data_rate"] < ideal["data_rate"] < 0.6 * block["data_rate"] < 0.2 * long["data_rate"]
    width = sw.spectral_broadening(8.42e9, usual["sun_angle"])
    for b, more in ((usual, {}), (ideal, dict(ideal=True)), (block, dict(mixed=True))):
        assert b["fade_margin_db"] == pytest.approx(sw.fade_margin(1.0, 0.01, 8920 / b["data_rate"] * width, **more), abs=0.02)
    assert long["fade_margin_db"] == pytest.approx(sw.fade_margin(1.0, 0.01, 10 * width, mixed=True), abs=0.02)
    with pytest.raises(ValueError):
        ds.Link(interleaver="rows").budget("2026-01-09")
    for share in (0.03, 0.1, 0.3, 0.5):                                                                      # a block that may be lost more often needs no less than a slow fade
        b = ds.Link(outage=share).budget("2026-01-09")
        assert b["fade_margin_db"] == pytest.approx(sw.fade_margin(1.0, share, 8920 / b["data_rate"] * width), abs=0.02) and b["fade_margin_db"] > sw.fade_margin(1.0, share) - 0.2
    weak = ds.Link(power_w=0.5).budget("2026-01-09")                                                         # 200 times less power, but a block lasts through more fades
    assert weak["data_rate"] > 1.5 * usual["data_rate"] / 200
    fast = ds.Link(fc=32e9, tx_gain_dbi=58, power_w=35)                                                      # a block of 16 ms: the fades last longer
    assert fast.budget("2026-01-09")["fade_margin_db"] == pytest.approx(dataclasses.replace(fast, block_bits=0).budget("2026-01-09")["fade_margin_db"], abs=0.6)
    assert ds.Uplink(rx_gain_dbi=20).budget("2026-01-09")["fade_margin_db"] == pytest.approx(sw.fade_margin(1.0))


def test_where_real_receivers_lost_the_phase():
    # NEAR in 1997, 8.4 GHz: all frames at 2.3 degrees, half at 1.3, almost none at 1.1 (JPL IPN 42-147C). JPL's research poster R21271p: losses begin at 2.3 degrees at 8.4 GHz and at
    # about 1 degree at 32 GHz, at the same index
    b = ds.Link().budget(days("2025-12-10", 240, 0.25))
    near, far = b["sun_angle"][~b["proven"]], b["sun_angle"][b["proven"]]
    assert 2.2 < near.max() < far.min() < 2.35
    b = ds.Link(fc=32e9).budget(days("2025-12-20", 45))
    assert 0.9 < b["sun_angle"][~b["proven"]].max() < 1.1
    assert ds.Link().budget("2027-02-19")["proven"] is True


def test_no_link_through_the_sun_itself():
    rows = {r["name"]: r["data_rate"] for r in ds.remedies(ds.Link(), "2038-11-01")}
    assert [n for n, r in rows.items() if r > 0] == [n for n in rows if n.startswith("relay")]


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


def test_noise_of_the_ground_stations():
    # DSN handbook 810-005, module 104 rev. Q Table 9 and module 101 rev. I Table 4: straight up, average clear weather
    for station, fc, low, high in (("34 m", 8.42e9, 17.9, 23.6), ("34 m", 32e9, 26.9, 38.9), ("70 m", 8.42e9, 16.6, 17.5)):
        assert low < ds.Link(station=station, fc=fc, elevation=90).antenna()[1] < high
        assert ds.Link(station=station, fc=fc, elevation=10).antenna()[1] > high


def test_the_rate_fits_into_the_band():
    from propagon.deepspace import BANDS

    def dish(fc):                                                                                            # a lander on the Moon
        return dict(fc=fc, power_w=5.0, tx_gain_dbi=ds.dish_gain(0.5, fc))
    for fc, hz in ((8.475e9, 10e6), (26.25e9, 1.5e9)):                                                       # 10 MHz for one mission (SFCG 5-1R7), and the whole band
        free, now, own = (ds.Link("moon", bandwidth=w, **dish(fc)).budget("2026-01-09") for w in (math.inf, None, 2e6))
        ratio = free["data_rate"] / hz
        assert now["data_rate"] == pytest.approx(hz * math.log2(1 + math.log(2) * ratio)) and now["pr_n0_db"] == free["pr_n0_db"]
        assert now["data_rate"] < hz * math.log2(1 + 10 ** (now["pr_n0_db"] / 10) / hz) and own["data_rate"] <= 12e6     # below Shannon's limit, and 6 bit/s for each Hz
    assert ds.Link("moon", **dish(8.475e9)).budget("2026-01-09")["data_rate"] < 45e6 < 150e6 < ds.Link("moon", bandwidth=math.inf, **dish(8.475e9)).budget("2026-01-09")["data_rate"]
    assert ds.Link("moon").budget("2027-03-01")["data_rate"] == pytest.approx(60e6)                          # however strong the signal is
    low, wide = (ds.Link(bandwidth=w).budget("2026-01-09")["data_rate"] for w in (None, math.inf))
    assert low == pytest.approx(wide, rel=1e-3) and low < wide                                               # no difference for a weak link
    for body in ("mars", "moon"):                                                                            # the way up has bands of its own, and other frequencies have none
        a, b = BANDS[body]["from the earth"][1]
        assert ds.Uplink(body, rx_gain_dbi=60).budget("2027-02-19")["data_rate"] <= 6e6 * (b - a) < ds.Uplink(body, rx_gain_dbi=60, bandwidth=math.inf).budget("2027-02-19")["data_rate"]
    assert ds.Link("moon", 10e9, 100, 50).budget("2027-02-19")["data_rate"] == ds.Link("moon", 10e9, 100, 50, bandwidth=math.inf).budget("2027-02-19")["data_rate"]
    rows = {r["name"]: r["data_rate"] for r in ds.remedies(ds.Link("moon", power_w=5, tx_gain_dbi=30, bandwidth=5e6), "2027-01-08")}
    assert rows["as it is"] < rows["70 m antenna"] <= 30e6 < rows["Ka-band"]                                 # another band, another width


def test_the_ground_station_at_26_ghz():
    # DSN handbook 810-005, module 104 rev. Q, Tables 3 to 5 and 9: 77.2 dBi, 40.9 to 48.4 K straight up at Goldstone, 127.7 dBm up at 22.85 GHz and 133.6 at 34.45
    gain, kelvin, _ = ds.Link("moon", fc=26.25e9, site="goldstone").antenna(90)
    assert gain == pytest.approx(77.2, abs=0.01) and 40.9 < kelvin < 48.4
    assert ds.Uplink("moon", fc=22.85e9).eirp_dbm() == pytest.approx(127.7) and ds.Uplink(fc=34.45e9).eirp_dbm() == pytest.approx(133.6)
    # above -85 dBm the receiver works with less gain and more noise: 156 K in place of 33 at 26 GHz, 20 K more at 8.4 GHz
    for fc, more in ((26.25e9, 123), (8.475e9, 20)):
        low, high = (ds.Link("moon", fc=fc, power_w=10 ** (p / 10), tx_gain_dbi=0).budget("2027-03-01") for p in (43 + 20 * math.log10(fc / 26.25e9), 53))
        assert low["received_dbm"] < -85 < high["received_dbm"] and high["noise_k"] - low["noise_k"] == pytest.approx(more)
    assert ds.Link().budget("2027-02-19")["noise_k"] < 40                                 # from Mars every signal is weak


def test_contact_with_relays():
    from propagon.orbit import Constellation
    from propagon.planets import MARS
    c = Constellation.custom(altitude_m=400e3, inclination=93.0, body="mars")
    free = ds.contact(c, 18.44, 77.45, days=60)
    overhead = 2 * math.acos(3389.5 / 3789.5) / (2 * math.pi) * float(np.ravel(c.orbit_period())[0]) / 60    # from horizon to horizon through the zenith
    assert 45 < free["minutes"] < 65 and 3 < free["passes"] < 5 and free["longest_gap"] > 300
    assert overhead - 1 < free["longest_pass"] < overhead + 1
    hidden = ds.contact(c, 18.44, 77.45, skyline=([0, 90, 180, 270], [20.0] * 4), days=60)
    assert hidden["minutes"] == pytest.approx(ds.contact(c, 18.44, 77.45, min_elevation=20, days=60)["minutes"]) and hidden["minutes"] < free["minutes"] / 2
    still = ds.contact(ds.mars_orbiters("stationary", longitudes=(77.45,)), 0, 77.45, days=2)
    assert still["minutes"] == pytest.approx(MARS.day / 60, rel=1e-3) and still["longest_gap"] == 0


def test_stationary_satellites():
    v = ds.stationary_view("mars", 0, 30)
    assert v["best_elevation"] == pytest.approx(90) and v["height"] + 3389.5e3 == pytest.approx(20428e3, rel=1e-4)
    assert v["longitudes"] == pytest.approx(2 * math.degrees(math.acos(3389.5e3 / (v["height"] + 3389.5e3))), abs=0.5)
    assert ds.stationary_view("mars", 85, 30)["longitudes"] == 0
    assert ds.stationary_view("mars", 0, 30, ([0, 180], [45, 45]))["longitudes"] < 100
    with pytest.raises(ValueError, match="Moon"):
        ds.stationary_view("moon", 0, 0)


def test_relay_link_by_hand():
    b = ds.RelayLink(height=400e3, fc=400e6, power_w=10, noise_k=500, bandwidth=1e6, gap_db=0).budget(90)
    free = 32.4478 + 20 * math.log10(400) + 20 * math.log10(400)
    snr = 10 - free + 228.599 - 10 * math.log10(500e6)
    assert b["free_space_db"] == pytest.approx(free, abs=0.01) and b["snr_db"] == pytest.approx(snr, abs=0.02)
    assert b["data_rate"] == pytest.approx(1e6 * math.log2(1 + 10 ** (snr / 10)), rel=0.01) and b["delay"] == pytest.approx(400e3 / 299792458)
    assert ds.RelayLink(height="stationary").budget(30)["doppler"] == 0 and 3900 < ds.RelayLink().budget()["doppler"] < 4100


def seen(body, when, km):
    return dataclasses.replace(ds.view(body, when), distance=km * 1e3)


def test_links_against_the_tables_of_jpl():
    # MarCO at Mars in November 2018 (DESCANSO article 18, Tables 5-3 and 5-4): 160.1 million km, 21 degrees, 90 % weather
    at = seen("mars", "2018-11-26T19:50", 160.1e6)
    for station, level, snr in (((68.3, 18.3, 34), -145.5, 38.2), ((74.3, 11.5, 70), -139.5, 45.2)):
        b = ds.Link(fc=8.414e9, power_w=10 ** 0.66, tx_gain_dbi=29.2, station=station, losses_db=4.41, elevation=21, weather=0.9).budget(None, at)
        assert b["received_dbm"] == pytest.approx(level, abs=0.1) and b["pr_n0_db"] == pytest.approx(snr, abs=0.3)
    up = ds.Uplink(fc=7.161e9, rx_gain_dbi=8.9, noise_k=480.9, losses_db=3.41, elevation=21, weather=0.9).budget(None, at)
    assert up["received_dbm"] == pytest.approx(-129.0, abs=0.4) and up["pr_n0_db"] == pytest.approx(42.8, abs=0.4)
    # Mars Global Surveyor in April 1997 (DESCANSO article 1, Table 5-4): 67.1 million km, 9.23 degrees
    b = ds.Link("a spacecraft", 8.417e9, 10 ** 1.423, 7.1, (68.1, 25.4, 34), 2.78, elevation=9.23).budget(None, seen("mars", "1997-04-10T15:00", 67.119e6))
    assert b["received_dbm"] == pytest.approx(-151.1, abs=0.1) and b["pr_n0_db"] == pytest.approx(31.1, abs=0.4) and b["body_noise_k"] == 0


def test_the_way_up():
    far, near = (ds.Uplink().budget(t) for t in ("2026-02-01", "2027-02-19"))
    assert near["pr_n0_db"] - far["pr_n0_db"] == pytest.approx(20 * math.log10(far["distance"] / near["distance"]), abs=0.2)
    # Curiosity in its report (DESCANSO article 14, Fig. 4-10): with its 20.2 dBi antenna never below 500 bit/s from a 34 m station
    rover = ds.Uplink(rx_gain_dbi=20.2, losses_db=1.2 + 2.9, bits_db=9.6, elevation=20, weather=0.95).budget("2013-04-01")
    assert 500 < rover["data_rate"] < 4000
    assert ds.Uplink(station=100.0).eirp_dbm() == 100 and ds.Uplink("moon").fc == 7.21e9
    assert 100 < ds.Uplink("moon", rx_gain_dbi=60, noise_k=300).budget("2027-01-01")["body_noise_k"] < 164                # a dish that sees only the warm Earth
    with pytest.raises(ValueError, match="no transmitter"):
        ds.Uplink(station="70 m", fc=34.4e9).budget("2027-01-01")
    calm, blind = (ds.Uplink().budget(t) for t in ("2026-03-15", "2026-01-09"))
    assert blind["scintillation"] == 1 and blind["data_rate"] < calm["data_rate"] / 100


def test_bands_for_space_research():
    assert ds.allowed(8.42e9) and not ds.allowed(8.42e9, "moon") and ds.allowed(8.475e9, "moon") and not ds.allowed(8.475e9)
    assert ds.allowed(ds.Link("moon").fc, "moon") and ds.allowed(ds.Link().fc)
    for world in ("mars", "moon"):
        assert ds.allowed(ds.Uplink(world).fc, world, "from the earth")
        assert all(a < b for rows in ds.BANDS[world].values() for a, b in rows)
    assert ds.allowed(401.6e6, "mars", "ground to orbit") and not ds.allowed(2.4e9, "moon", "to the earth")
    # nothing below 2 GHz in the shielded zone behind the Moon
    assert ds.allowed(400e6, "moon", "on the ground") and not ds.allowed(400e6, "moon", "on the ground", shielded=True)
    assert ds.allowed(2.45e9, "moon", "on the ground", shielded=True)
    with pytest.raises(ValueError, match="unknown way"):
        ds.allowed(1e9, "moon", "sideways")


def test_stations_that_turn_with_the_earth():
    t = days("2027-02-19", 48, 0.5 / 24)
    one, best = (ds.Link(site=q).budget(t) for q in ("goldstone", "any"))
    assert 0.3 < (one["data_rate"] == 0).mean() < 0.7 and (best["data_rate"] > 0).all()
    assert one["elevation"].max() == pytest.approx(ds.station_sky("goldstone", t)["elevation"].max())
    k = int(np.argmax(one["elevation"]))
    fixed = ds.Link(elevation=float(one["elevation"][k])).budget(t[k])
    assert one["pr_n0_db"][k] == pytest.approx(fixed["pr_n0_db"], abs=0.15)
    assert len(ds.STATIONS) == 11 and all(-90 < q[0] < 90 and -180 < q[1] < 180 and q[2] < 2000 for q in ds.STATIONS.values())


def test_weather_as_measured_at_the_stations():
    # DSN handbook 810-005, module 105 rev. E, Tables 13 to 21: total loss straight up over the year, median, 90, 95 and 99 %
    for site, ghz, *all_db in (("goldstone", 8.4, 0.040, 0.045, 0.048, 0.070), ("madrid", 8.4, 0.045, 0.058, 0.075, 0.132), ("canberra", 8.4, 0.047, 0.057, 0.069, 0.132),
                               ("goldstone", 32, 0.171, 0.239, 0.281, 0.602), ("madrid", 32, 0.221, 0.407, 0.657, 1.478), ("canberra", 32, 0.238, 0.384, 0.555, 1.471),
                               ("goldstone", 26, 0.150, 0.232, 0.284, 0.623), ("madrid", 26, 0.186, 0.385, 0.616, 1.132), ("canberra", 26, 0.212, 0.387, 0.548, 1.213)):
        ours = float(ds._clear_air_db(ghz * 1e9, 90, site)) + np.array([ds.weather_loss_db(ghz * 1e9, p, site) for p in (0.5, 0.9, 0.95, 0.99)])
        assert ours == pytest.approx(np.array(all_db), abs=0.06 if ghz == 26 else 0.012)                     # 26 GHz was not measured but derived from 31.4 GHz
    assert ds.weather_loss_db(32e9, 0.5) == 0 and ds.weather_loss_db(2.3e9, 0.99) < 0.01
    fair, bad = (ds.Link(fc=32e9, weather=w, site="madrid").budget("2027-02-19T22:00") for w in (0.5, 0.99))
    assert fair["pr_n0_db"] - bad["pr_n0_db"] > 3
    with pytest.raises(ValueError, match="share"):
        ds.weather_loss_db(32e9, 0.999)


def test_weather_at_the_other_stations():
    from propagon.absorption import slant_path_loss_db
    assert set(ds._WEATHER) == set(ds._VAPOUR) == set(ds.STATIONS)
    rows = {q: [ds.weather_loss_db(32e9, p, q) for p in (0.5, 0.9, 0.95, 0.99)] for q in ds.STATIONS}
    assert all(np.all(np.diff(r) > 0) for r in rows.values())
    assert rows["cebreros"] == rows["madrid"]                                                   # 10 km apart
    assert all(0.8 < ds.weather_loss_db(26e9, p, q) / ds.weather_loss_db(32e9, p, q) < 1.3 for p in (0.9, 0.95, 0.99) for q in ("usuda", "kashi", "canberra"))
    assert rows["usuda"][3] > 4 * rows["malargue"][3] and rows["kashi"][3] < 0.4 < rows["goldstone"][3]      # rain in Japan, deserts elsewhere
    assert ds.weather_loss_db(32e9, 0.9, "any") == ds.weather_loss_db(32e9, 0.9, (0, 0, 0)) == pytest.approx(np.mean([rows[q][1] for q in ds._NASA]))
    # the vapour belongs to the ground of the station: one with the usual air of the Earth, 1 km high, and one with more vapour than another at the same height
    assert float(ds._clear_air_db(32e9, 90, (0, 0, 1000))) == pytest.approx(1.05 * slant_path_loss_db(32, 90, 7.5, 1.0))
    assert float(ds._clear_air_db(32e9, 90, "byalalu")) > float(ds._clear_air_db(32e9, 90, "madrid")) + 0.08
    column = 2.0 * ds._VAPOUR["goldstone"]                                                      # kg/m2 over the station with a scale height of 2 km
    dry = slant_path_loss_db(26, 90, 0.0, 0.97)
    assert float(ds._clear_air_db(26e9, 90, "goldstone")) / 1.05 - dry == pytest.approx(0.0122 * column, rel=0.1)


def test_the_moon_in_the_beam_follows_its_day():
    t = days("2027-01-01", 60, 0.5)
    hour = ds.local_time("moon", 0.0, t)
    v = ds.view("moon", t)
    assert abs(((hour[np.argmax(v.sun_angle)] - 12) + 12) % 24 - 12) < 0.6 and abs((hour[np.argmin(v.sun_angle)] + 12) % 24 - 12) < 0.6    # full and new Moon
    middle, pole = (ds.Link("moon", place=q, bandwidth=math.inf).budget(t) for q in (None, (-89.5, 0)))
    assert 0.25 < (pole["body_noise_k"] / middle["body_noise_k"]).mean() < 0.4
    assert (pole["data_rate"] / middle["data_rate"]).mean() > 2.2                                             # where the power sets the limit, a base at the pole gets twice the rate
    jezero = ds.local_time("mars", 77.45, days("2027-01-01", 40, 0.05))
    top = ds.sun_height("mars", 18.44, 77.45, days("2027-01-01", 40, 0.05))
    assert abs(jezero[int(np.argmax(top))] - 12) < 1.4


def test_remedies_for_the_moon():
    rows = {r["name"]: r for r in ds.remedies(ds.Link("moon", power_w=5, tx_gain_dbi=30), "2027-01-08")}
    assert set(rows) == {"as it is", "70 m antenna", "four 34 m antennas", "Ka-band"} and rows["Ka-band"]["data_rate"] > rows["as it is"]["data_rate"]


def test_codes_and_receivers_in_space():
    plain, coded = (ds.Link(bits_db=q, power_w=3.0).budget("2027-02-19")["data_rate"] for q in (0.9, "turbo 1/6"))
    assert plain == coded and ds.CODES["Reed-Solomon"] > ds.CODES["turbo 1/2"]
    # NASA's decoders take 6 million coded bits per second at the rate 1/6: 1 Mbit/s of data, however strong the signal
    strong = dict(station="70 m", power_w=1000.0)
    assert ds.Link(bits_db=0.9, **strong).budget("2027-02-19")["data_rate"] > 1.7e6 and ds.Link(bits_db="turbo 1/6", **strong).budget("2027-02-19")["data_rate"] == 1e6
    assert ds.Link(bits_db="turbo 1/2", **strong).budget("2027-02-19")["data_rate"] == 1.6e6 < ds.Link(bits_db="Reed-Solomon", **strong).budget("2027-02-19")["data_rate"]
    assert ds.Link(bits_db="turbo 1/6", station=(74.0, 20.0, 70.0), power_w=1000.0).budget("2027-02-19")["data_rate"] > 1.7e6     # a station of one's own
    b = ds.Link(station=(40.0, 300.0, 5.0), elevation=None).budget("2027-02-19")
    assert b["air_db"] == 0 and math.isnan(b["elevation"]) and b["noise_k"] < 303.5


def test_relay_radio_of_the_mars_orbiters():
    link = ds.RelayLink(power_w=8.5, tx_gain_dbi=3.0, losses_db=0.5, radio=ds.ELECTRA)
    b = link.budget(np.array([10.0, 30.0, 90.0]))
    assert (np.diff(b["data_rate"]) >= 0).all() and set(b["data_rate"]) <= set(ds.ELECTRA) and b["data_rate"][-1] == 1024e3
    assert b["received_dbm"][2] == pytest.approx(39.29 + 3 - 0.5 - (32.45 + 20 * math.log10(400 * 401.6)), abs=0.02)
    assert ds.RelayLink(power_w=1e-6, radio=ds.ELECTRA).budget(30)["data_rate"] == 0
    levels = [ds.ELECTRA[q] for q in sorted(ds.ELECTRA)]
    assert all(np.diff(levels) > 0) and levels[0] == -130.8 and levels[-2] == pytest.approx(-99.6)
    # Curiosity and MRO: JPL expected 100 to 1150 Mbit in the two passes of a day, 30 to 600 Mbit each (DESCANSO article 14, 4.2.1.2)
    gale = ds.places("mars")["gale"]
    day = link.per_day(ds.mars_orbiters("Mars Reconnaissance Orbiter"), gale["lat"], gale["lon"], skyline=gale["skyline"], days=17)
    assert 1.7 < day["passes"] < 2.5 and 1e8 < day["volume"] < 1.15e9 and 3e7 < day["per_pass"] < day["best_pass"] < 6e8


def test_data_of_a_day_by_hand():
    # a stationary satellite is in view all day: the rate at that distance times the length of the day
    from propagon.planets import MARS
    still = ds.mars_orbiters("stationary", longitudes=(77.45,))
    link = ds.RelayLink(height="stationary", rx_gain_dbi=25)
    day = link.per_day(still, 0, 77.45, days=2, step=60)
    assert day["volume"] == pytest.approx(link.budget(90)["data_rate"] * MARS.day, rel=2e-3) and day["passes"] == 0.5
    two = link.per_day(ds.mars_orbiters("stationary", longitudes=(77.45, 90.0)), 0, 77.45, days=2, step=60)
    assert two["volume"] == pytest.approx(day["volume"], rel=1e-9)                                    # one link at a time, the better one



def test_clocks_against_the_ephemeris_and_gps():
    # rates in microseconds a day from JPL's ephemeris DE440, computed apart from the package
    for day, mars, moon in (("2020-08-03", 347.24, 29.972), ("2025-06-20", 544.19, 64.645), ("2026-12-31", 599.71, 55.415), ("2040-03-05", 586.30, 49.103)):
        assert ds.clock_rate("mars", day) == pytest.approx(mars, abs=0.25)
        assert ds.clock_rate("moon", day) == pytest.approx(moon, abs=0.02)
    # the clocks of GPS satellites are built slower by 4.4647e-10 to make up for this
    gps = 26561.75e3 - ds._world("earth").radius
    assert ds.clock_rate("earth", "2026-01-01", orbit=gps) == pytest.approx(4.4647e-10 * 86400e6, abs=0.01)


def test_clocks_in_orbit_around_mars():
    # Turyshev, arXiv:2606.13726: against the ground of Mars, heights over its equator
    up = 3396.19e3 - ds._world("mars").radius
    for low, high, gain in ((300e3, 300e3, -4.56), (1000e3, 1000e3, -1.90), (300e3, 17000e3, 7.02), (17031.5e3, 17031.5e3, 9.13)):
        assert ds.clock_rate("mars", "2027-01-01", against="mars", orbit=(low + up, high + up)) == pytest.approx(gain, abs=0.03)
    assert ds.clock_rate("mars", "2027-01-01", against="mars") == 0


def test_clocks_over_many_years():
    # over long times the mean is that of round orbits: 1.5 G M / (a c^2) for each planet, and what their ground adds
    t = days("2000-01-01", 1590, 18.0)                                               # 78 years, 41.7 of Mars
    sun = 1.5 * 1.32712440041e20 / (ds.AU * ds.C ** 2) * 86400e6
    by_hand = sun * (1 - 1 / 1.52371) + (6.969290134e-10 - 1.40781e-10) * 86400e6
    assert by_hand == pytest.approx(487.7, abs=0.1)
    assert np.mean(ds.clock_rate("mars", t)) == pytest.approx(by_hand, abs=0.6)
    assert ds.clock_gain("moon", "2026-01-01", "2045-01-01") / 6940 == pytest.approx(56.05, abs=0.05)     # Ashby and Patla: 56.05
    assert ds.clock_gain("mars", "2026-01-01", "2026-01-11") == pytest.approx(10 * ds.clock_rate("mars", "2026-01-06"), rel=2e-3)
    assert ds.clock_gain("mars", "2026-01-11", "2026-01-01") == pytest.approx(-ds.clock_gain("mars", "2026-01-01", "2026-01-11"))
    with pytest.raises(ValueError):
        ds.clock_rate("venus", "2026-01-01")


def test_navigation_satellites_keep_their_ground_track():
    c = ds.navigation_satellites()
    assert c.n_sat == 56 and len(ds.navigation_satellites("GPS").names) == 32 and ds.navigation_satellites("Galileo").n_sat == 24
    for system, days, miss in (("GPS", 366, 200e3), ("Galileo", 10, 10e3)):                             # two turns a day, and 17 in ten days
        fleet = ds.navigation_satellites(system)
        for k in range(0, fleet.n_sat, 5):
            one = fleet.subset(k)
            day = 2 * np.pi / (OMEGA_EARTH - one.j2_rates()[0][0])                                  # the Earth turns once below the plane of the orbit
            assert np.linalg.norm(one.ecef([days * day]) - one.ecef([0.0])) < miss, fleet.names[k]
    with pytest.raises(ValueError):
        ds.navigation_satellites("GLONASS")


def test_navigation_satellites_on_the_moon():
    lander = (18.5623, 61.8103)                                  # Blue Ghost in Mare Crisium, with the receiver LuGRE
    when = "2025-03-03T06:52:02"
    q = ds.navigation(*lander, when, gain_dbi=(15.35, 14.9, 15.35, 14.9), loss_db=(5.2, -0.6, 4.1, 3.3))
    best = np.nanmax(np.where(np.isnan(q["cn0"]), -np.inf, q["cn0"]), 0)
    heard = [n for n, b in zip(q["names"], best) if b >= 24]
    assert q["satellites"] == len(heard) >= 4
    for name in ("GPS 18 III", "GPS 25 IIF", "Galileo A5", "Galileo B2"):                  # these it followed at that second
        assert name in heard
    assert np.isfinite(q["dilution_along"]) and q["dilution_along"] > 30 * q["dilution_across"]      # all stand near the Earth: the distance is known badly
    # the angle and the level by hand, for one satellite
    k, fleet = q["names"].index("GPS 25 IIF"), ds.navigation_satellites()
    d = ds._days(when)[0]
    sat = ds._equinox(d)[0].T @ fleet.eci((d - ds._days("2025-03-04")[0]) * 86400 - 1.3)[k, 0]
    here = ds._place("moon", d)[0] - ds._place("earth", d)[0] + ds._axes("moon", d)[0].T @ (ds._local("moon", *lander)[2] * 1737.4e3)
    r, a, b = np.linalg.norm(here - sat), np.linalg.norm(sat), np.linalg.norm(here)
    off = np.degrees(np.arccos((r ** 2 + a ** 2 - b ** 2) / (2 * r * a)))
    assert 13.9 < off < 23
    edge = np.degrees(np.arcsin(6371e3 * np.cos(np.radians(5)) / a))
    level = 25.9 - 0.2091 * ((off - 14.12) ** 2 - (edge - 14.12) ** 2) + 15.35 - 5.2 - 20 * np.log10(4 * np.pi * r * 1575.42e6 / 299792458) - 10 * np.log10(290 * 1.380649e-23)
    assert abs(q["cn0"][0, k] - level) < 0.02


def test_navigation_over_days_and_places():
    t = np.arange(np.datetime64("2027-03-01"), np.datetime64("2027-03-15"), np.timedelta64(30, "m"))
    q = ds.navigation(0, 0, t)
    assert q["cn0"].shape == (4, 56, len(t)) and q["share"][0] > 0.8 and q["share"][3] < 0.2 and np.all(np.diff(q["share"]) <= 0)
    assert np.isinf(q["dilution_along"][q["satellites"] < 4]).all() and np.isfinite(q["dilution_along"][q["satellites"] >= 4]).all()
    assert ds.navigation(0, 180, t)["satellites"].max() == 0                                       # the far side
    assert ds.navigation(0, 0, t, skyline=([0, 180], [89.9, 89.9]))["satellites"].max() == 0
    assert ds.navigation(0, 0, t, gain_dbi=20)["satellites"].mean() > q["satellites"].mean() > ds.navigation(0, 0, t, signals=("L1",))["satellites"].mean()
    high = ds.navigation(0, 0, t, lowest=1e6)
    assert high["satellites"].mean() < q["satellites"].mean()
    # names of two-line element sets
    assert ds._sends("GPS BIIF-1  (PRN 25)") == ("L1", "L5") and ds._sends("GPS BIIR-2  (PRN 13)") == ("L1",) and ds._sends("GSAT0210 (GALILEO 13)") == ("E1", "E5a")
    assert ds._sends("STARLINK-1007") == ()


def test_landing_on_mars():
    path = ds.landing("Pathfinder")                                  # JPL's reconstruction: 7.4 km/s at 50 s and 56 km, 7.0 km/s at 60 s and 48 km, 15.9 g at 78 s, parachute at 170 s
    i = np.searchsorted(path.time, 60)
    assert path.speed[i] == pytest.approx(7000, rel=0.03) and path.height[i] == pytest.approx(48e3, abs=2e3)
    assert path.braking.max() == pytest.approx(15.9, rel=0.12) and path.time[path.braking.argmax()] == pytest.approx(78, abs=6) and path.time[-1] == pytest.approx(170, abs=5)
    # the formula by hand: speed in km/s and density in g/cm3 give electrons per cm3
    assert path.electrons("back")[i] == pytest.approx(1.83e15 * (path.density[i] * 1e-3) ** 0.95 * (path.speed[i] * 1e-3) ** 10.37)
    assert path.electrons()[i] ** 2 == pytest.approx(path.electrons("front")[i] * path.electrons("back")[i])
    # measured by JPL: seconds after the entry
    for name, fc, start, end in (("Pathfinder", 8.43e9, 49, 80), ("Phoenix", 401.6e6, 60, 110), ("Curiosity", 401.6e6, 30, 95), ("Perseverance", 401.6e6, 48, 110)):
        q = ds.landing(name).silence(fc)
        back, side = q["back"] or q["side"], q["side"]
        assert side[0] - 1 <= start <= back[0] + 5 and back[1] - 1 <= end <= side[1] + 8, name
    for name, lasted in (("Schiaparelli", 57), ("InSight", 52)):
        start, end = ds.landing(name).silence(401.6e6)["back"]
        assert end - start == pytest.approx(lasted, abs=7)
    for name in ("Opportunity", "Curiosity"):                         # they sent tones at 8.4 GHz all the way down
        assert ds.landing(name).silence(8.43e9) == {"back": None, "side": None}


def test_landing_with_other_numbers():
    base, thin, thick = (ds.landing(air=a) for a in (1.0, 0.5, 2.0))
    assert thin.silence(401.6e6)["back"][0] > base.silence(401.6e6)["back"][0] > thick.silence(401.6e6)["back"][0]
    assert ds.landing(ballistic=400).silence(401.6e6)["back"][1] > base.silence(401.6e6)["back"][1]                # a heavy one stays fast for longer
    assert ds.landing(speed=7000).critical_frequency("back") > 3 * base.critical_frequency("back")
    fc = base.critical_frequency("side")
    assert base.silence(1.01 * fc)["side"] is None and base.silence(0.99 * fc)["side"] is not None
    with pytest.raises(ValueError):
        ds.landing(angle=8)
    with pytest.raises(ValueError, match="unknown spacecraft"):
        ds.landing("Beagle 2")
