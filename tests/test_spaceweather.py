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
    assert 10000 < t[0] < 13000 and all(np.diff(t) < 0) and t[-1] < 5
    assert sw.disc_noise(8.42e9, 68.3, 0, 1.0, 180, 34) == pytest.approx(1, abs=0.02)       # the whole sky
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


def test_lost_blocks_near_the_sun_as_in_jpls_simulation():
    # JPL's research poster R21271p (2021), chart (b): the turbo code of rate 1/6, 8920 bits, index 0.96, 1000 and 8000 bit/s; share of lost blocks in % against Eb/N0 in dB.
    # Its spectrum (1.1 Hz) has the same rms width as a bell curve that holds half of its power within 1.05 Hz. Without fading the code needs -0.26 dB
    apart = []
    for rate, rows in ((1000, {7.5: 22, 10: 6}), (8000, {5: 49.5, 7.5: 31, 10: 18.5, 15: 4.5})):
        assert (np.diff([sw.fade_margin(0.96, s, 1.05 * 8920 / rate) for s in np.geomspace(0.0005, 0.5, 80)]) < 0).all()
        apart += [sw.fade_margin(0.96, lost / 100, 1.05 * 8920 / rate) - 0.26 - db for db, lost in rows.items()]
    assert np.max(np.abs(apart)) < 1.3 and -0.8 < np.mean(apart) < 0.1                                      # JPL needs about half a dB more for the same share
    # the rule of older versions, that the mean power of a block decides, would lose 1 % at 8000 bit/s and 6.5 dB, where JPL loses a third of the blocks
    assert sw.fade_margin(0.96, 0.01, 1.05 * 8920 / 8000) > 18


def test_reserve_for_a_block_that_lasts_as_long_as_several_fades():
    slow = {m: sw.fade_margin(m) for m in (0.05, 0.3, 0.6, 1.0)}
    for m, s in slow.items():
        assert sw.fade_margin(m, 0.01, 1e-4) == pytest.approx(s, rel=0.01)                                  # fades that last longer than a block
        assert sw.fade_margin(m, 0.001, 1.0) > sw.fade_margin(m, 0.01, 1.0) > sw.fade_margin(m, 0.1, 1.0) > sw.fade_margin(m, 0.3, 1.0)
    assert slow[1.0] < sw.fade_margin(1.0, 0.01, 0.2) < slow[1.0] + 6                                       # a null inside the block is worse than a weak block
    long = [sw.fade_margin(1.0, 0.01, s) for s in (1, 3, 10, 30, 100)]
    assert (np.diff(long) < 0).all() and long[1] > 12 and 3 < long[-1] < 7
    for span in (1.0, 10.0, 100.0):                                                                         # the other three ways are better, and none beats the mean power
        plain, ideal, mixed, both = (sw.fade_margin(0.9, 0.01, span, mixed=a, ideal=b) for a, b in ((False, False), (False, True), (True, False), (True, True)))
        assert plain > ideal > both > 0 and plain > mixed > both
    # the interleaver of CCSDS 131.0-B-6 spreads a fade over the whole block, and the one block in a hundred that fades most gains most
    assert all(8 < sw.fade_margin(1.0, 0.01, s) - sw.fade_margin(1.0, 0.01, s, mixed=True) < 11.5 for s in (0.7, 1.5, 3.0))
    # weak fading: the mean power of the block decides. Blocks of 0.8 s cut out of a record with a width of 2 Hz
    h = sw.conjunction_fading(8.42e9, 1.0, 24000, 20, seed=5, m=0.2)
    mean = (np.abs(h[:len(h) // 16 * 16]) ** 2).reshape(-1, 16).mean(1)
    assert -10 * math.log10(np.quantile(mean, 0.01)) == pytest.approx(sw.fade_margin(0.2, 0.01, 1.6), abs=0.25)
    assert sw.fade_margin(0.0, span=1.0) == 0 and sw.fade_margin(0.002) < 0.03


def test_solar_wind_on_the_way():
    near, far = (sw.corona_electrons(ds.view("mars", t)) for t in ("2026-01-20", "2027-02-19"))
    assert near > 30 * far and 1e19 < near < 1e21
    assert isinstance(near, float) and sw.corona_electrons(ds.view("mars", ["2026-01-20", "2027-02-19"])) == pytest.approx([near, far])


def test_day_and_night_on_mars():
    noon, night = sw.mars_ionosphere(0), sw.mars_ionosphere(150)
    assert 0.75e16 < noon.electrons < 1.1e16 and 1e15 < night.electrons * 5 < 2e15            # MARSIS and MAVEN: 1e16 and 3e14
    assert 3.5e6 < noon.critical_frequency < 4.5e6 and 0.4e6 < night.critical_frequency < 0.9e6
    assert noon.delay(400e6) * 3e8 == pytest.approx(40.3 * noon.electrons / 400e6 ** 2, rel=0.01)
    top = noon.height[np.argmax(noon.density)]
    assert 118e3 < top < 128e3
    assert sw.mars_ionosphere(70).electrons < noon.electrons
    with pytest.raises(ValueError):
        sw.mars_ionosphere(10, time="noon")


def test_the_two_layers_together_have_the_measured_peaks():
    for (time, season), layers in sw._LAYERS.items():
        q = sw.mars_ionosphere(0, time, season)
        for peak, height, _, _ in layers:
            assert np.interp(height * 1e3, q.height, q.density) == pytest.approx(peak, rel=0.01)      # adding both layers as they are gave 12 to 23 % more
    assert sw.mars_ionosphere(0).critical_frequency == pytest.approx(3.95e6, abs=0.02e6)
    busy = sw.mars_ionosphere(0, activity=200)
    assert np.interp(122.8e3, busy.height, busy.density) == pytest.approx(1.93e11 * (200 / 75) ** 0.26, rel=0.01)


def test_a_storm_stops_short_waves_and_weakens_uhf():
    s, high = sw.mars_ionosphere(150, storm=1), sw.mars_ionosphere(150, storm=1, deep=None)
    assert 2 * s.loss_db(5e6) > 2 * high.loss_db(5e6) > 13                                   # the radars at 3 to 5 MHz were blind
    assert s.loss_db(20e6) == pytest.approx(9.5, abs=0.05) and high.loss_db(20e6) == pytest.approx(2.9, abs=0.1)     # SHARAD measured 9.5
    assert high.loss_db(10e6) / high.loss_db(40e6) == pytest.approx(16, rel=0.2)
    assert high.loss_db(401.6e6) < 0.01 < s.loss_db(401.6e6) < 0.5 < s.loss_db(401.6e6, 10) < 2
    up = [sw.mars_ionosphere(150, storm=1, deep=q).loss_db(401.6e6) for q in ((50, 60), (40, 50), (20, 35))]
    assert up == pytest.approx([0.032, 0.090, 1.63], rel=0.05)                              # a second calculation, for our paper on Mars
    assert sw.mars_ionosphere(150, storm=0.5).loss_db(20e6) == pytest.approx(4.75, rel=0.01)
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
    ratio = []
    for fc, gain, near, far in ((8.42e9, 68.3, (5000, 6.6), (100, 1.4)), (32e9, 79.0, (1400, 5.1), (86, 1.4))):
        for a in (0.35, 0.5, 0.75, 1, 1.5, 2, 3):
            q, s = near if a <= 0.75 else far
            ratio.append(sw.sun_noise(fc, gain, a, diameter=34) / (q * np.exp(-s * a)))
    assert 0.7 < min(ratio) and max(ratio) < 2 and np.sqrt(np.mean((10 * np.log10(ratio)) ** 2)) < 1.4


def test_noise_of_the_moon_in_a_measured_dish():
    # 34 m dish DSS-13, 33 days in 2004 and 2005 (IPN Progress Report 42-166C): middle of the disc 135.9, 189.1 and 165.7 K, limb over middle 0.39 to 0.45
    phase = np.arange(0, 360, 10.0)                                                       # 0 new Moon, 180 full Moon
    through = {2.295e9: 0.99, 8.42e9: 0.985, 32e9: 0.94}                                  # clear air at 30 to 50 degrees
    for fc, gain, kelvin, tight, limb in ((2.295e9, 56.8, 135.9, 0.09, 0.445), (8.42e9, 68.3, 189.1, 0.03, 0.395), (32e9, 79.0, 165.7, 0.05, 0.394)):
        t = sw.moon_noise(fc, gain, phase / 15, diameter=34)
        assert t.mean() * through[fc] == pytest.approx(kelvin, rel=tight)
        edge = np.mean([sw.moon_noise(fc, gain, phase / 15, (0, q), diameter=34).mean() for q in (-90, 90)])
        assert edge / t.mean() == pytest.approx(limb, rel=0.15)
    fit = 189.1 - 0.31796 * phase + 3.77896e-3 * phase ** 2 - 1.30776e-5 * phase ** 3 + 1.37099e-8 * phase ** 4      # eq. for 8.4 GHz in that report
    assert np.sqrt(np.mean((sw.moon_noise(8.42e9, 68.3, phase / 15, diameter=34) * 0.985 - fit) ** 2)) < 6


def test_moon_noise_elsewhere_and_in_small_antennas():
    middle, pole = (sw.moon_noise(8.475e9, 68.3, 12, q, diameter=34) for q in (None, (-89.5, 0)))
    assert 0.25 < pole / middle < 0.4                                                     # half of the beam looks past the Moon, and it is cold there
    assert sw.moon_noise(8.475e9, 68.3, 12, (-20, 180), diameter=34) < middle              # behind the limb: at the edge
    small = sw.moon_noise(8.475e9, 35.0, [0, 12], distance=[3.6e8, 4.05e8])                # a beam much wider than the Moon: gain x solid angle / 4 pi
    sky = 10 ** 3.5 * math.pi * (1737.4e3 / np.array([3.6e8, 4.05e8])) ** 2 / (4 * math.pi)
    assert small.shape == (2,) and small / sky == pytest.approx([217, 217], rel=0.04)      # the whole disc, measured at 9.4 GHz (Krotikov and Pelyushenko 1987)


def test_the_sun_with_spots():
    # Yearly means in the maximum of cycle 22 at 1, 2, 3.75 and 9.4 GHz (Shimojo et al. 2017), F10.7 = 213 that year
    got = [sw.solar_flux(f * 1e9, activity=213) for f in (1, 2, 3.75, 9.4)]
    assert got == pytest.approx([142.2, 189.9, 206.2, 357.2], rel=0.08)
    assert sw.solar_flux(2.8e9, activity=200) == pytest.approx(200) and sw.solar_flux(2.8e9, activity=50) == pytest.approx(69)
    assert sw.solar_flux(8.42e9, 2 * ds.AU, 150) == pytest.approx(sw.solar_flux(8.42e9, activity=150) / 4)
    noon, busy = sw.mars_ionosphere(0), sw.mars_ionosphere(0, activity=200)
    assert (200 / 75) ** 0.26 < busy.density.max() / noon.density.max() < 1.05 * (200 / 75) ** 0.26              # the lower layer grows faster and adds a little
    assert sw.mars_ionosphere(150).density.max() == sw.mars_ionosphere(150, activity=200).density.max()       # the night does not change
    near = dict(tx_gain_dbi=46.7, station="34 m")
    quiet, active = (ds.Link(activity=a, **near).budget("2025-12-25")["sun_noise_k"] for a in (69, 200))
    assert active / quiet == pytest.approx(sw.solar_flux(8.42e9, activity=200) / sw.solar_flux(8.42e9), rel=1e-6)


def test_scintillation_below_the_measured_bands():
    # Radio telescopes find the peak at 40 solar radii at 327 MHz; Galileo's 2.3 GHz were lost from 2.9 degrees before to 5.8 degrees after a conjunction
    edge = [max(a for a in np.arange(0.3, 20, 0.01) if sw.scintillation(f, a) > 0.999) for f in (327e6, 2.295e9, 7.18e9, 8.42e9, 32e9)]
    assert edge[0] == pytest.approx(math.degrees(math.asin(40 * sw.SUN_RADIUS / sw.AU)), abs=0.4) and 2.9 < edge[1] < 5.8
    assert all(np.diff(edge) < 0) and edge[3] == pytest.approx(1.35, abs=0.1)
    f = np.geomspace(3e8, 3.2e10, 200)
    for a in (1.0, 3.0, 8.0):
        assert (np.diff(sw.scintillation(f, a)) <= 1e-9).all()



def test_magnetic_rock_turns_a_linear_wave(monkeypatch):
    day = sw.mars_ionosphere(0)
    turn = sw.mars_rotation(20e6, -54, 175, 10, 0, day)
    assert 100 < abs(turn) < 135                                                         # the strongest rock of Mars, low over the horizon
    assert sw.mars_rotation(400e6, -54, 175, 10, 0, day) == pytest.approx(turn / 400)
    assert abs(sw.mars_rotation(20e6, 60, -40, ionosphere=day)) < 1                      # the smooth north
    # in a field that is the same everywhere the turn is that of the electrons on the way times the part of the field along it
    from propagon import planets
    whole = np.array([3e-7, -5e-7, 8e-7])

    def axes(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        zero = np.zeros_like(la)
        return (np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1), np.stack([-np.sin(lo), np.cos(lo), zero], -1),
                -np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1))
    monkeypatch.setattr(planets, "mars_field", lambda lat, lon, height: np.stack([a @ whole for a in axes(np.asarray(lat), np.asarray(lon))], -1))
    for lat, lon, el, az in ((10, 20, 90, 0), (-54, 175, 10, 0), (30, -170, 25, 250), (80, 60, 40, 135)):
        n, e, d = axes(np.array(float(lat)), np.array(float(lon)))
        way = math.cos(math.radians(el)) * (math.cos(math.radians(az)) * n + math.sin(math.radians(az)) * e) - math.sin(math.radians(el)) * d
        assert sw.mars_rotation(20e6, lat, lon, el, az, day) == pytest.approx(sw.faraday_rotation(20e6, day.slant_electrons(el), way @ whole), rel=2e-3)


def test_flicker_against_waves_through_random_screens():
    h = np.arange(0.0, 300e3 + 1, 250.0)
    layer = sw.Ionosphere(h, np.where(np.abs(h - 88e3) < 15e3, 1.5e11, 0.0), np.zeros(len(h)), 1e13)
    # simulated apart from the package with screens of 2048 x 2048 points: Fresnel diffraction behind a random phase
    for fc, spread, slope, wave in ((400e6, 0.1, 2.0, 0.0249), (400e6, 0.5, 2.0, 0.1245), (100e6, 0.1, 2.0, 0.1988), (50e6, 0.05, 2.0, 0.2800),
                                    (400e6, 0.1, 1.5, 0.0425), (100e6, 0.1, 1.5, 0.2848), (400e6, 0.5, 3.0, 0.0347), (50e6, 0.1, 3.0, 0.2582)):
        assert layer.flicker(fc, 90, spread, 20e3, slope, satellite=1e12) == pytest.approx(wave, rel=0.035)
    assert layer.flicker(400e6, 90, 0.2) == pytest.approx(2 * layer.flicker(400e6, 90, 0.1))
    assert layer.flicker(200e6) / layer.flicker(400e6) == pytest.approx(2 ** 1.5, rel=0.03)    # the power 1.5 of a slope of 2
    day = sw.mars_ionosphere(0)
    assert 0.06 < day.flicker(401e6) < 0.1 and 0.2 < day.flicker(401e6, 10) < 0.3 and day.flicker(20e6) == 1.0
    assert day.flicker(8.4e9, 10) < 0.005 and sw.mars_ionosphere(150).flicker(401e6) < 0.01
    with pytest.raises(ValueError):
        day.flicker(401e6, slope=5.0)
