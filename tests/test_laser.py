"""Laser links from Mars, the Moon and spacecraft: photon counting, light of the sky, the terminal of NASA's spacecraft Psyche."""
import dataclasses
import math

import numpy as np
import pytest

from propagon import deepspace as ds
from propagon import laser as ls


def far(au, sun_angle=90.0, phase=30.0):
    r = au * ds.AU
    return ds.View(distance=r, light_time=r / ds.C, speed=0.0, sun_angle=sun_angle, far_sun_angle=phase, sun_distance=ds.AU, receiver_to_sun=ds.AU, far_to_sun=1.524 * ds.AU)


def test_capacity_of_the_photon_channel():
    assert ls.ppm_capacity(16, 0.0, 0.1) == 0
    assert ls.ppm_capacity(16, 1.3, 0.0) == pytest.approx(4 * (1 - math.exp(-1.3)))            # without noise only the flashes without a photon are lost
    assert ls.ppm_capacity(64, 40.0, 0.01) == pytest.approx(6, abs=1e-3)
    # JPL's IPN Progress Report 42-154L, table 9: signal and noise photons per slot, 4.75 dB away from the limit, bits per slot
    for m, signal, noise, bits in ((256, 0.03, 0.9, 0.01103), (64, 0.08, 0.2, 0.0444), (64, 0.13, 0.05, 0.07905)):
        assert ls.ppm_capacity(m, m * signal / 10 ** 0.475, noise) / m == pytest.approx(bits, rel=0.005)
    g, ks, kb = np.random.default_rng(1), 2.0, 0.3
    x = np.exp((g.poisson(kb, (100000, 31)) - g.poisson(ks + kb, (100000, 1))) * math.log1p(ks / kb)).sum(1)
    assert ls.ppm_capacity(32, ks, kb) == pytest.approx(5 - np.log2(1 + x).mean(), abs=0.02)


def test_photons_needed():
    for m, code, noise in ((4, 1 / 2, 0.02), (16, 2 / 3, 1e-4), (128, 1 / 3, 0.6), (256, 1 / 2, 300.0)):
        assert ls.ppm_capacity(m, float(ls.photons_needed(m, code, noise)), noise) == pytest.approx(code * math.log2(m), rel=0.006)
    need = ls.photons_needed(64, 1 / 2, np.array([0.0, 1e-3, 1.0, 1e4, 1e6]))
    assert need[0] == pytest.approx(math.log(2), rel=0.01) and (np.diff(need) > 0).all()
    assert need[4] / need[3] == pytest.approx(10, rel=1e-6)                                     # like the root of the noise
    for wrong in ((10, 1 / 2), (16, 0.9)):
        with pytest.raises(ValueError):
            ls.photons_needed(*wrong, 0.1)


def test_rates_of_psyche():
    """What NASA's Hale telescope received in 2023 and 2024 (Wollman et al. 2024), with the losses that JPL planned in 2016: 1 to 2.5 dB are missing, and none at the small telescope."""
    left = []
    for au, telescope, m, slot, code in ((0.37, "hale", 16, 0.5e-9, 2 / 3), (1.5, "hale", 16, 4e-9, 1 / 2), (2.68, "hale", 16, 8e-9, 1 / 3), (0.13, "octl", 32, 1e-9, 1 / 2)):
        link = ls.LaserLink("a spacecraft", power_w=2.0, telescope=telescope, elevation=45, margin_db=0.0)
        b = link.budget(None, far(au))
        assert b["world_noise"] == 0 and b["data_rate"] > 0
        left.append(10 * math.log10(b["signal"] * 1.25 * m * slot / float(ls.photons_needed(m, code, b["noise"] * slot))) - 1.0)
    assert all(-2.5 < x < -1 for x in left[:3]) and 1 < left[3] < 3.5
    better = dataclasses.replace(link, telescope="hale", send_db=2.0, pointing_db=0.3, orders=(16, 32))
    for au, rate in ((0.37, 266e6), (1.5, 25e6), (2.68, 8.3e6)):
        assert rate <= better.budget(None, far(au))["data_rate"] < 1.3 * rate


def test_formats():
    f = ls.LaserLink().formats()
    assert f == sorted(f) and f[-1][0] == pytest.approx(266.7e6, rel=1e-3) and f[0][0] == pytest.approx(57e3, rel=0.01)     # NASA: 57 kbit/s to 267 Mbit/s
    assert any(r == pytest.approx(25e6) and (m, q) == (16, 1) and s == pytest.approx(4e-9) for r, m, s, c, q in f)


def test_design_of_2010():
    """JPL's design of a laser link from Mars at 0.42 au to a telescope of 11.8 m: 1.22e8 photons a second (IPN Progress Report 42-183A, table 8)."""
    link = ls.LaserLink("mars", telescope=(32.7, -109.89, 3200.0, 11.8, 0.0), send_db=5.47, pointing_db=0.0, receive_db=10.98, efficiency=1 / 0.913, air=0.97, elevation=30, saturation=math.inf)
    b = link.budget(None, far(0.42, 150))
    assert b["signal"] / 10 ** 0.4 == pytest.approx(1.22e8, rel=0.07)
    assert b["world_noise"] > 100 * b["sky_noise"]                                              # Mars shines into the telescope, the night sky hardly
    assert ls.ppm_capacity(16, 1.22e8 * 8e-9, 1.21e7 * 0.5e-9) / 8e-9 == pytest.approx(2.96e8, rel=0.03)


def test_light_of_the_sky():
    assert ls.sky_light(5, 50, 45) == pytest.approx(19, rel=0.1)                                # JPL's usual day at 1550 nm
    assert ls.sky_light(5, 20, 45, haze=0.08) == pytest.approx(85, rel=0.1)                     # and the worst
    assert ls.sky_light(90, 60, -30) == pytest.approx(7e-5, rel=1e-3)
    a = ls.sky_light(np.array([5, 10, 20, 40, 60]), 60, np.array([30, 0, -2.5, -5, -90]))
    assert (np.diff(a) < 0).all()
    field = ls.field_of_view(5.08, 0.11)
    assert 5e-6 < field < 10e-6 and ls.field_of_view(5.08, 0.055) > 1.8 * field and ls.field_of_view(5.08, 0.11, 30) > field
    assert ls.world_light("mars", 1.524 * ds.AU) == pytest.approx(8.9)
    assert ls.world_light("moon", ds.AU, 90) < 0.12 * ls.world_light("moon", ds.AU, 0) and ls.world_light("venus", ds.AU) == 0


def test_aim_ahead():
    """JPL's design allows for 400 millionths of a radian from Mars."""
    days = np.datetime64("2026-12-31") + np.arange(0, 790, 5)
    a = ls.point_ahead("mars", days.astype(str))
    assert 350e-6 < a.max() < 400e-6 and a[np.argmin(ds.view("mars", days.astype(str)).distance)] < 60e-6
    assert ls.point_ahead("moon", "2027-01-05") == pytest.approx(2 * 1.02e3 / ds.C, rel=0.1)


def test_a_day_at_mars():
    link = ls.LaserLink("mars")
    times = [f"2027-02-19T{h:02d}:30" for h in range(24)]
    b = link.budget(times)
    up = ds.station_sky(ls.TELESCOPES["hale"][:3], times, "mars")["elevation"]
    assert ((b["data_rate"] > 0) == (up > 20)).all() and b["data_rate"].shape == (24,)
    one = link.budget(times[8])
    assert isinstance(one["data_rate"], float) and one["data_rate"] == b["data_rate"][8]
    assert one["spot"] == pytest.approx(1.03 * 1550e-9 / 0.22 * one["distance"]) and one["spot"] < 1.3e7           # smaller than the Earth
    on = b["data_rate"] > 0
    assert b["photons_per_bit"][on] == pytest.approx(b["signal"][on] / b["data_rate"][on]) and np.isinf(b["photons_per_bit"][~on]).all()
    assert b["noise"] == pytest.approx(b["sky_noise"] + b["world_noise"] + b["dark_noise"])
    d = link.day("2027-02-19")
    assert d["dark_hours"] == d["hours"] > 9 and d["expected"] == pytest.approx(0.67 * d["volume"]) and d["volume"] == pytest.approx(b["data_rate"].sum() * 3600, rel=0.15)
    # in summer 2027 Mars is up by day and in the evening: the bright sky costs data
    q = link.budget([f"2027-09-15T{h:02d}:00" for h in range(24)])
    day, night = (q["elevation"] > 30) & (q["sun_elevation"] > 10), q["sun_elevation"] < -12
    assert q["sky_noise"][day].min() > 1000 * q["sky_noise"][night].max()
    assert dataclasses.replace(link, telescope=5.0).budget("2027-02-19T20:00")["sky_noise"] == 0                    # in space there is no sky and no horizon


def test_near_the_sun_and_dust():
    near = ds.conjunctions("2027-06-01", "2028-12-31", limit=12)[0]
    link = ls.LaserLink("mars", telescope=5.0)
    assert link.budget(near["closest"])["data_rate"] == 0 and near["days"] > 60
    clear, storm = (ls.LaserLink("mars", place=(18.44, 77.45), dust=d).day("2027-02-19") for d in (0.5, 10.8))
    assert clear["volume"] > 0 and storm["volume"] == 0
    with pytest.raises(ValueError, match="dust"):
        ls.LaserLink("mars", dust=1.0).budget("2027-02-19")
    with pytest.raises(ValueError, match="elevation"):
        ls.LaserLink("a spacecraft").budget(None, far(1))


def test_from_the_moon():
    """NASA's LLCD of 2013 (0.5 W, four telescopes of 40 cm) sent 622 Mbit/s, Orion on Artemis II in 2026 sent 260 Mbit/s."""
    site = (32.5, -106.6, 1470.0)
    llcd = ls.LaserLink("moon", power_w=0.5, aperture=0.108, telescope=(*site, 0.8, 0.0), orders=(16,), slots_ns=(0.2,), guard=0.0, elevation=45, margin_db=0.0)
    assert llcd.budget("2013-10-20")["data_rate"] >= 622e6
    orion = ls.LaserLink("moon", power_w=1.0, aperture=0.10, telescope=(*site, 0.4, 0.0), elevation=45)
    assert orion.budget("2026-04-08")["data_rate"] >= 260e6
