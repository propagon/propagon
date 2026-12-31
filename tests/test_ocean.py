"""Communication under water and over the sea: sound, light, radio, waves, ships and places."""
import math

import numpy as np
import pytest

from propagon import ocean
from propagon.ocean import motion, radio


# water -----------------------------------------------------------------------------------------------------------------------------

def test_sea_water_against_the_check_values_of_unesco():
    # Fofonoff and Millard (1983): 9,712.653 m at 30 degrees latitude is 10,000 decibar, where water of 40 C and 40 g/kg carries sound at 1,731.995 m/s
    assert float(ocean.pressure(9712.653, 30)) == pytest.approx(1000, abs=0.01)
    assert float(ocean.sound_speed(40, 40, 9712.653, 30)) == pytest.approx(1731.995, abs=0.01)
    assert float(ocean.density(5, 35)) == pytest.approx(1027.675, abs=0.01)
    assert float(ocean.conductivity(15, 35)) == pytest.approx(4.2914, abs=0.005)            # standard sea water
    assert 0.8 < float(ocean.absorption(10e3)) < 1.3 and 25 < float(ocean.absorption(100e3)) < 45


def test_column_of_water_is_smooth_and_goes_on_with_the_pressure():
    w = ocean.WaterColumn([5, 30, 60, 100], [18, 17, 11, 9], 36.0)
    z = np.linspace(0, 300, 6001)
    c = w.sound_speed(z)
    assert np.abs(np.diff(c, 2)).max() < 1e-3                                               # no corner, also not where the measurement starts and ends
    assert (c[-1] - c[-1001]) / (z[-1] - z[-1001]) == pytest.approx(0.0163, abs=2e-4)
    assert w.at(3)[0] == 18 and w.at(200)[0] == 9
    m = ocean.munk()
    assert float(z[0]) == 0 and abs(m.depth[np.argmin(m.speed)] - 1300) <= 50
    with pytest.raises(ValueError):
        ocean.WaterColumn([0, 10, 10], [1, 2, 3])


# sound -----------------------------------------------------------------------------------------------------------------------------

def _images(zs, zr, depth, far, speed, count=6):
    out = []
    for m in range(count):
        for z, tops, bottoms in ((2 * depth * m + zs - zr, m, m), (2 * depth * m + zs + zr, m + 1, m),
                                 (2 * depth * (m + 1) - zs - zr, m, m + 1), (2 * depth * (m + 1) - zs + zr, m + 1, m + 1)):
            out.append((math.hypot(far, z) / speed, 1 / math.hypot(far, z), tops, bottoms))
    return sorted(out)


def test_paths_are_the_mirror_images_where_the_speed_is_constant():
    p = ocean.Sea(1500.0, 100, bottom="coarse sand").paths(20, 60, 500)
    for i, (delay, strength, tops, bottoms) in enumerate(_images(20, 60, 100, 500, 1500)[:12]):
        assert p.delay[i] == pytest.approx(delay, abs=1e-9) and p.spreading[i] == pytest.approx(strength, rel=1e-6)
        assert (p.tops[i], p.bottoms[i]) == (tops, bottoms)
    assert p.loss_db(1e3) == pytest.approx(-10 * math.log10((np.abs(p.gains(1e3, waves=False)) ** 2).sum()))
    assert abs(p.response(1e3)) == pytest.approx(10 ** (-p.loss_db(1e3, coherent=True, waves=True) / 20))


@pytest.mark.parametrize("depth, source, receiver, distance", [(3000, 100, 5, 3000), (3000, 100, 5, 8000), (3000, 100, 2995, 5000), (1000, 900, 1, 3000)])
def test_no_path_is_missed_close_to_the_surface_and_to_the_ground(depth, source, receiver, distance):
    p = ocean.Sea(1500.0, depth, "rock").paths(source, receiver, distance, most=100, weakest=100)
    want = [i for i in _images(source, receiver, depth, distance, 1500, 3) if i[3] <= 2]
    assert len(want) == 10
    for delay, _, tops, bottoms in want:
        assert ((np.abs(p.delay - delay) < 1e-7) & (p.tops == tops) & (p.bottoms == bottoms)).sum() == 1


@pytest.mark.parametrize("place, source, receiver, distance", [("gotland", 60, 90, 4000.0), ("cartagena", 40, 30, 3000.0)])
def test_strength_of_a_path_is_the_spreading_of_its_neighbours_over_a_real_seabed(place, source, receiver, distance):
    sea = ocean.place(place).sound()
    p = sea.paths(source, receiver, distance)
    launch, e = np.radians(p.launch), 2e-5
    up, down = (sea._trace(float(source), launch + s * e, distance, most=30) for s in (-1, 1))
    width = np.abs(down["y"][1] - up["y"][1]) / (2 * e) * np.cos(np.radians(p.arrival))
    true = np.sqrt(sea.sound_speed(receiver) * np.cos(launch) / (sea.sound_speed(source) * distance * width))
    assert len(p) >= 10 and np.median(np.abs(p.spreading / np.minimum(true, 1) - 1)) < 0.01


def test_rays_do_not_get_stuck_at_the_corners_of_the_seabed():
    sea = ocean.place("gibraltar").sound()
    count, step = [0], sea._step

    def counted(*a):
        count[0] += 1
        return step(*a)
    sea._step = counted
    assert len(sea.paths(100, 200, 5000)) > 5
    assert count[0] < 60000


def test_rays_hop_along_the_ground_when_the_water_bends_them_down():
    # speed of sound c = c0 - 0.4 z: a ray is a circle, and from one touch of the ground to the next it goes 2 R sin(angle at the ground)
    sea = ocean.Sea(ocean.WaterColumn([0, 100], [20, 20], speed=[1520.0, 1480.0]), 100.0, "rock")
    hop = 2 * 1480.04 / 0.4 * np.sqrt(1 - (1480 / 1480.04) ** 2)
    end = sea._trace(99.9, np.array([0.0]), 5000.0, most=400)
    assert end["done"][0] and end["bottoms"][0] == int((5000 - hop / 2) // hop) + 1 == 92


def test_seabed_reflects_like_theory():
    b = ocean.Seabed(2.0, 1.2, 0.0)
    assert complex(ocean.bottom_reflection(math.pi / 2, b)) == pytest.approx((2 * 1.2 - 1) / (2 * 1.2 + 1), abs=1e-9)
    assert abs(ocean.bottom_reflection(math.acos(1 / 1.2) * 0.9, b)) == pytest.approx(1, abs=1e-9)       # flatter than the critical angle
    # ground with shear waves: the conditions at the boundary solved as a system of equations
    solid, w = ocean.Seabed(2.5, 3.0, 0.1, shear=1800.0, shear_attenuation=0.2), 2 * np.pi * 1000
    for g in (0.1, 0.5, 1.3):
        kx, kz = w / 1500 * np.cos(g), w / 1500 * np.sin(g)
        kp, ks = w / 4500 * (1 + 0.1j / 54.575), w / 1800 * (1 + 0.2j / 54.575)
        pz, sz = (q if q.imag >= 0 else -q for q in (np.sqrt(kp ** 2 - kx ** 2), np.sqrt(ks ** 2 - kx ** 2)))
        mu = 2.5 * w ** 2 / ks ** 2
        stress = (2.5 * w ** 2 / kp ** 2 - 2 * mu) * kp ** 2 + 2 * mu * pz ** 2
        a = np.array([[1j * kz, 1j * pz, -1j * kx], [w ** 2, -stress, 2 * mu * kx * sz], [0, 2 * kx * pz, sz ** 2 - kx ** 2]])
        assert complex(ocean.bottom_reflection(g, solid)) == pytest.approx(np.conj(np.linalg.solve(a, [1j * kz, -w ** 2, 0])[0]), abs=1e-6)
    rough = ocean.Seabed(2.0, 1.2, 0.5, roughness=0.1)
    assert abs(ocean.bottom_reflection(0.3, rough, 10e3)) < abs(ocean.bottom_reflection(0.3, rough, 100.0))
    with pytest.raises(ValueError):
        ocean.bottom_reflection(0.3, rough)
    with pytest.raises(ValueError):
        ocean.Sea(bottom="cheese")


def _pekeris(f, depth, c1, c2, rho, attenuation, zs, zr, far):
    """Loss from the exact modes of water with one speed over a liquid ground that swallows some sound."""
    k1, k2 = 2 * np.pi * f / c1, 2 * np.pi * f / c2 * (1 - 1j * attenuation / 54.575)

    def fn(k):
        g, b = np.sqrt(k1 ** 2 - k ** 2 + 0j), np.sqrt(k ** 2 - k2 ** 2 + 0j)
        return np.sin(g * depth) * b / rho + g * np.cos(g * depth)
    k = np.linspace(k1 * 0.999999, k2.real * 1.000001, 40001)
    v = fn(k).real
    k = k[np.nonzero(v[1:] * v[:-1] < 0)[0]] + 0j
    for _ in range(30):                                                                      # Newton's steps to the complex wave number
        h = 1e-7 * k1
        k = k - fn(k) / ((fn(k + h) - fn(k - h)) / (2 * h))
    g, b = np.sqrt(k1 ** 2 - k ** 2), np.sqrt(k ** 2 - k2 ** 2)
    norm = depth / 2 - np.sin(2 * g * depth) / (4 * g) + np.sin(g * depth) ** 2 / (2 * b * rho)
    modes = np.sin(g * zs) * np.sin(g * zr) / norm * np.sqrt(2 * np.pi / k)
    return -20 * np.log10(np.abs(np.exp(-1j * np.outer(far, k)) @ modes) / np.sqrt(far))


def test_low_frequency_solver_and_rays_against_exact_modes():
    sea = ocean.Sea(1500.0, 100, ocean.Seabed(1.5, 1.1, 0.5))
    far = np.arange(1000.0, 5001, 10)
    true = _pekeris(100.0, 100, 1500, 1650, 1.5, 0.5, 30, 60, far)
    mine = ocean.LowFrequency(sea, 100.0, 30.0).loss_db(far, [60.0])[0]
    assert np.median(np.abs(mine - true)) < 0.3
    true = _pekeris(500.0, 100, 1500, 1650, 1.5, 0.5, 30, 60, np.arange(2000.0, 2100, 5))
    rays = [sea.paths(30, 60, d).loss_db(500.0, coherent=True) for d in np.arange(2000.0, 2100, 5)]
    assert np.median(np.abs(np.array(rays) - true)) < 1.5
    far = np.arange(500.0, 3001, 250)
    around = _pekeris(500.0, 100, 1500, 1650, 1.5, 0.5, 30, 60, (far[:, None] + np.linspace(-200, 200, 101)).ravel()).reshape(len(far), -1)
    levels = sea.loss_map(30, far, [60.0], 500.0)[0] + 10 * np.log10(np.mean(10 ** (-around / 10), 1))
    assert math.sqrt(np.mean(levels ** 2)) < 1.3


def test_moving_surface_weakens_the_reflection_by_the_known_law():
    sea = ocean.Sea(1500.0, 40, wind=5)
    p = sea.paths(20, 15, 500, most=4)
    one = int(np.nonzero(p.tops == 1)[0][0])
    k, s, g = 2 * np.pi * 2000 / 1500, sea.wave_height / 4, p.top_angles[one, 0]
    law = math.exp(-2 * (k * s * math.sin(g)) ** 2)
    seen = np.mean([motion._factors(p, np.array([2000.0]), np.arange(0, 60, 1.0), motion._waves(sea, seed), 0)[:, one, 0].mean() for seed in range(3)])
    assert abs(seen) == pytest.approx(law, abs=0.05)
    assert abs(p.gains(2000.0)[0, one]) == pytest.approx(abs(p.gains(2000.0, waves=False)[0, one]) * law, rel=1e-3)


def test_moving_surface_between_few_moments_and_far_away():
    p = ocean.place("gibraltar").sound(wind=5).paths(100, 5, 3000, most=16)
    waves, f, t = motion._waves(p.sea, 1), np.array([11520.0]), np.arange(0, 1, 1 / 100)
    many, few = motion._factors(p, f, t, waves, 0.0), motion._factors(p, f, t[::20], waves, 0.0)      # with many moments, the waves are found between fewer
    assert np.abs(many[::20] - few).max() < 0.05 and np.abs(many).max() > 1
    first, weight = motion._sinc(np.linspace(8, 12, 33))
    got = (weight * np.exp(0.5j * np.pi * (first[:, None] + np.arange(weight.shape[1])))).sum(1)
    assert np.abs(got - np.exp(0.5j * np.pi * np.linspace(8, 12, 33))).max() < 1e-3
    p = ocean.Sea(1500.0, 100, wind=1).paths(20, 30, 1000, most=10)                                                    # to a long wave a calm sea is flat
    with np.errstate(divide="raise", invalid="raise"):
        assert (motion._factors(p, np.array([20.0]), np.arange(0, 20, 0.5), motion._waves(p.sea, 1), 0.0) == 1).all()
    with pytest.raises(ValueError, match="real samples"):
        p.play(np.ones(100, complex), 8000.0)


def test_waves_have_the_height_of_the_wind():
    assert ocean.significant_height(10) == pytest.approx(0.21 * 10.26 ** 2 / 9.80665, rel=0.02)       # Pierson and Moskowitz
    assert ocean.significant_height(10, 20e3) < 0.5 * ocean.significant_height(10)
    assert ocean.significant_height(10, 1e3) == pytest.approx(1.6e-3 * math.sqrt(1e3 / 9.80665) * 10, rel=0.03)         # growth law of JONSWAP
    assert ocean.significant_height(10, 108e3) == pytest.approx(ocean.significant_height(10, 1e6), rel=0.01)           # no longer way makes it higher
    assert ocean.significant_height(10, 1e6) == ocean.significant_height(10)
    w = ocean.Waves(8, seed=1)
    z = w.elevation(np.arange(0, 600, 1.7), np.arange(0, 2000, 170.0))
    assert 4 * z.std() == pytest.approx(ocean.significant_height(8), rel=0.1)
    assert ocean.wind_of_height(ocean.significant_height(7)) == pytest.approx(7, rel=1e-3)


def test_played_sound_shifts_with_the_motion_and_has_the_strength_of_the_paths():
    sea = ocean.Sea(1500.0, 50)
    p = sea.paths(20, 30, 300)
    rate, f = 48000.0, 9000.0
    t = np.arange(int(0.5 * rate)) / rate
    y = p.play(np.sin(2 * np.pi * f * t), rate)
    part = slice(int(0.3 * rate), int(0.4 * rate))
    seen = 2 * np.mean(y[part] * np.exp(-2j * np.pi * f * np.arange(len(y))[part] / rate))
    assert abs(seen) == pytest.approx(abs(p.response(f, waves=False)), rel=0.03)
    one = p._pick(np.array([0]))
    y = one.play(np.sin(2 * np.pi * f * t), rate, source_velocity=(3.0, 0.0))
    spec = np.abs(np.fft.rfft(y[:int(0.4 * rate)] * np.hanning(int(0.4 * rate)), 2 ** 19))
    assert np.argmax(spec) * rate / 2 ** 19 == pytest.approx(f * (1 + 3 / 1500 * math.cos(math.radians(one.launch[0]))), abs=0.3)


def test_noise_level_and_the_data_rate_of_sound():
    assert ocean.source_level(1.0) == pytest.approx(170.9, abs=0.1)
    x = ocean.noise_samples(2 ** 16, 48000.0, wind=5, ships=0.5, seed=2)
    spec, f = np.abs(np.fft.rfft(x)) ** 2 * 2 / (48000 * 2 ** 16), np.fft.rfftfreq(2 ** 16, 1 / 48000)
    for a in (1e3, 10e3):
        band = (f > a * 0.9) & (f < a * 1.1)
        assert 10 * np.log10(spec[band].mean()) == pytest.approx(float(ocean.noise_db(a)), abs=0.7)

    class Deep:                                                                              # Thorp and a spreading of 1.5, as in arXiv:0801.0426
        class sea:
            wind = 0

        def loss_db(self, f, coherent=False):
            return 15 * np.log10(10e3) + 10 * ocean.thorp(f)
    level = 72.043 + 2.4656 * 10 * math.log10(10)                                            # their fit of the power for 1 kbit/s over 10 km, dB, W/kHz read as W/Hz
    got = ocean.SoundLink(Deep(), 10 ** ((level + 30 - 170.8) / 10), wind=0).capacity((10, 200e3), 800)
    assert got["rate"] == pytest.approx(1000, rel=0.2) and got["low"] < got["best"] < got["high"]


def test_a_message_arrives_through_a_moving_sea_and_the_noise():
    sea = ocean.Sea(1500.0, 40, wind=5)
    p, modem, text = sea.paths(20, 15, 500, most=12), ocean.HoppingModem(), b"All well."
    y = p.play(modem.send(text), modem.rate, source_velocity=(1.0, 0.0))
    noise = ocean.noise_samples(len(y), modem.rate, 5, 0.5, seed=3)
    for power, right in ((1e-2, True), (1e-7, False)):
        heard = y * 10 ** (ocean.source_level(power) / 20) * math.sqrt(2) + noise
        assert (modem.receive(heard, len(text), stretch=1 / 1500) == text) is right
    assert ocean.SoundLink(p, 1e-2).snr_db(11520, 4160) > 15


def test_late_echoes_help_the_message():
    text = b"All well."
    x = ocean.HoppingModem().send(text)
    y = np.zeros(len(x) + 25000)
    for late, a in ((0, 1.0), (3900, -0.9), (19500, 1.1), (24100, 0.8)):                      # up to half a second later, and as strong as the first
        y[late:late + len(x)] += a * x
    right = {0.5: 0, 0.0: 0}
    for seed in range(6):
        heard = y + np.random.default_rng(seed).normal(0, 7, len(y))
        for late in right:
            right[late] += ocean.HoppingModem(late=late).receive(heard, len(text)) == text
    assert right[0.5] == 6 and right[0.0] <= 2                                                # the strongest alone is too weak


# light -----------------------------------------------------------------------------------------------------------------------------

def test_scattering_adds_up_and_light_without_it_follows_beer():
    a = np.concatenate([[0], np.geomspace(1e-7, np.pi, 100001)])
    p = 2 * np.pi * np.sin(a) * ocean.phase_function(a)
    share = (p[1:] + p[:-1]) / 2 * np.diff(a)
    assert share.sum() == pytest.approx(1, abs=2e-3) and share[a[1:] > np.pi / 2].sum() == pytest.approx(0.0183, abs=2e-4)
    assert ocean.LightLink(ocean.Water(0.1, 0.0), (20,), photons=100).gain() == pytest.approx(math.exp(-2))
    with pytest.raises(ValueError):
        ocean.LightLink("milk")


def test_far_light_is_found_where_no_photon_hits_the_small_receiver():
    # the mean of 12 runs with 400,000 photons, counted without any smoothing: 50.1 and 64.7 dB on the axis, 52.2 and 65.5 dB 1 m beside it
    link = ocean.LightLink("harbour", (8, 12), divergence=5, photons=30000)
    for offset, true in ((0.0, (50.1, 64.7)), (1.0, (52.2, 65.5))):
        for d, t in zip((8, 12), true):
            assert link.loss_db(d, offset=offset) == pytest.approx(t, abs=3) and 0.01 < link.error(d, offset=offset) < 0.6


def test_light_in_harbour_water_against_published_photon_runs():
    # Li, Leeson and Li, Applied Optics 57, 4815 (2018): receiver of 40 cm, 5.47 and 10.93 m; power for 20, 40 and 180 degrees of view
    link = ocean.LightLink(ocean.Water(0.366, 1.829), (5.47, 10.93), photons=60000, seed=1)
    for d, theirs in ((5.47, (1.42, 1.63)), (10.93, (2.09, 3.71))):
        g = [link.gain(d, aperture=0.4, field_of_view=v) for v in (20, 40, 180)]
        assert g[1] / g[0] == pytest.approx(theirs[0], rel=0.15) and g[2] / g[0] == pytest.approx(theirs[1], rel=0.2)
    assert link.loss_db(10.93, aperture=0.4) < 4.343 * 2.195 * 10.93 - 40                     # far more light than without the scattered part
    assert link.error(5.47, aperture=0.4) < 0.05
    t, h = link.impulse_response(5.47, aperture=0.4)
    assert h.sum() == pytest.approx(link.gain(5.47, aperture=0.4), rel=0.01)
    assert 1e8 < link.bandwidth(10.93, aperture=0.4, field_of_view=20) < 1e11


def test_errors_of_a_light_link_grow_with_distance_and_daylight():
    link = ocean.LightLink("clear ocean", (60, 120, 150), divergence=1, photons=30000)
    e = [link.errors(1e7, 1.0, d)["bit_error_rate"] for d in (60, 120, 150)]
    assert e[0] < 1e-9 and e[0] <= e[1] <= e[2] and e[2] > 1e-3
    assert link.errors(1e7, 1.0, 60, depth=5)["bit_error_rate"] > 100 * link.errors(1e7, 1.0, 60, depth=200)["bit_error_rate"]
    assert float(ocean.daylight(100)) < 1e-4 * float(ocean.daylight(0))
    calm, windy = ocean.surface_transmission(0, 0), ocean.surface_transmission(0, 10)
    assert calm["share"] == pytest.approx(1 - (0.34 / 2.34) ** 2, abs=1e-6) and calm["spread"][0] < 1e-6 < 3 < windy["spread"][0] < 10
    assert ocean.surface_transmission(60, 0)["share"] == 0                                    # total reflection


# radio in the water ----------------------------------------------------------------------------------------------------------------

def test_layers_of_the_same_medium_change_nothing_and_ends_can_be_swapped():
    w = 2 * np.pi * 1e6
    eps, edge = [80 - 1j * 4.5 / (w * radio.EPS0)] * 4, [0.0, -2.0, -5.0]
    for zs, zr in ((-1.0, -3.0), (-3.0, 1.0), (-6.0, 0.5)):
        s, r = (int(np.sum(np.array(edge) >= z)) for z in (zs, zr))
        got, true = radio._dyad(w, eps, edge, zs, zr, s, r, 1.3), radio._straight(w, eps[0], np.array([1.3, 0, zr - zs]))
        assert np.abs(got - true)[3:, 3:].max() < 1e-6 * np.abs(true[3:, 3:]).max()
    sea, rng = ocean.RadioSea(depth=10, conductivity=4.5, permittivity=81), np.random.default_rng(1)
    for f in (1e3, 1e6):
        for a, b in (((0, 0, 3.0), (4, 2, -1.0)), ((0, 0, 9.0), (5, 1, 12.0))):               # water to air, water to seabed
            p, q = rng.normal(size=3), rng.normal(size=3)
            there, back = sea.field(f, a, b, magnetic=p)[1], sea.field(f, b, a, magnetic=q)[1]
            assert q @ there == pytest.approx(p @ back, rel=1e-6)


def test_coil_on_a_conductor_against_its_closed_form():
    # Ward and Hohmann (1988), equation 4.56
    sea = ocean.RadioSea(None, conductivity=4.0, permittivity=1.0)
    for f, r in ((1e3, 5.0), (1e4, 30.0)):
        k = np.sqrt(-1j * 2 * np.pi * f * radio.MU0 * 4.0)
        k = k if k.imag < 0 else -k
        q = k * r
        true = (9 - (9 + 9j * q - 4 * q ** 2 - 1j * q ** 3) * np.exp(-1j * q)) / (2 * np.pi * k ** 2 * r ** 5)
        assert sea.field(f, (0, 0, -1e-4), (r, 0, -1e-4), magnetic=(0, 0, 1))[1][2] == pytest.approx(true, rel=1e-3)


# Loops on the seabed off Gran Canaria, arXiv:1604.03694, figures 8 and 9, read from the pictures: distance in m, kHz, measured and simulated dB
LOOPS = [(2, 50, -68.9, -67.7), (2, 100, -67.6, -66.3), (2, 300, -78.6, -76.1), (3, 50, -78.0, -79.3), (3, 100, -78.4, -80.4), (3, 300, -94.3, -96.8),
         (4, 50, -87.9, -89.2), (4, 100, -91.0, -93.0), (4, 200, -102.2, -104.8), (5, 50, -97.5, -98.3), (5, 100, -102.4, -104.8), (5, 200, -115.6, -118.7)]


def test_loops_against_measurements_on_the_seabed():
    sea, loop = ocean.RadioSea(depth=4, conductivity=4.5, permittivity=81, seabed=(1.0, 3.5)), ocean.Loop(radius=0.22, turns=10)
    mine = np.array([sea.transfer_db(f * 1e3, loop, loop, (0, 0, 3.97), (d, 0, 3.97)) for d, f, _, _ in LOOPS])
    measured, simulated = np.array(LOOPS)[:, 2], np.array(LOOPS)[:, 3]
    assert math.sqrt(np.mean((mine - simulated) ** 2)) < 0.8 and math.sqrt(np.mean((mine - measured) ** 2)) < 3


def test_electrodes_against_ohms_law():
    sea, wire = ocean.RadioSea(None, conductivity=4.0, permittivity=80.0, air=False), ocean.Electrodes(1.0, plate=0.05)
    ohm = 1 / (2 * np.pi * 4.0 * 0.05)                                                       # of two small balls in the water
    volt = 1.0 / (4 * np.pi * 4.0 * 5.0 ** 3)                                                # 1 A over 1 m, 5 m to the side, received over 1 m
    assert float(wire.impedance(10.0, 4.0).real) == pytest.approx(ohm)
    assert sea.transfer_db(10.0, wire, wire, (0, 0, 50), (0, 5, 50)) == pytest.approx(20 * math.log10(2 * volt * 50 / (50 + ohm) ** 2), abs=0.01)


def test_very_low_frequencies_reach_a_submarine():
    assert float(ocean.long_wave(20e3, 50e3)) * 50 == pytest.approx(0.3, rel=0.03)              # 1 kW from a short mast: 300 mV/m times the km
    # LWPC by day over the sea at 18.2 kHz, arXiv:1503.05789, figure 2.21: dB over 1 uV/m, the power fitted
    far, theirs = np.array([450, 850, 1250, 1650]) * 1e3, np.array([83.2, 78.4, 79.1, 71.3])
    mine = 20 * np.log10(ocean.long_wave(18.2e3, far, 500e3) * 1e6)
    assert np.abs(mine - theirs).max() < 1.5
    assert float(ocean.skin_depth(20e3, 4.0)) == pytest.approx(503.3 * math.sqrt(1 / (4.0 * 20e3)), rel=1e-3)
    drop = ocean.below_surface(20e3, np.array([0.0, 10.0]), conductivity=4.0)
    assert drop[0] - drop[1] == pytest.approx(8.686 * 10 / float(ocean.skin_depth(20e3, 4.0)), rel=1e-3)
    heard = ocean.listen_below(2e-3, 20e3, np.array([0.0, 5.0, 12.0, 20.0]))
    assert heard[0] == pytest.approx(heard[1], abs=0.1) and heard[1] > heard[2] > heard[3] and heard[3] < 0 < heard[1]


def test_waves_for_deep_submarines_against_measurements_of_the_us_navy():
    # Bannister, IEEE J. Oceanic Eng. 9, 179 (1984), figures 1, 3 and 6, read by eye: loss in dB per 1,000 km by day and by night, and the mean field of the
    # station in Wisconsin over the nights of a month in dB over 1 A/m
    far = np.array([4e6, 8e6])
    for night, seen in ((False, (1.03, 1.46, 3.24)), (True, (0.80, 0.95, 1.70))):
        for f, measured in zip((45, 75, 156), seen):
            level = 20 * np.log10(ocean.deep_wave(f, far, night=night) * np.sqrt(np.sin(far / 6.371e6)))
            assert (level[0] - level[1]) / 4 == pytest.approx(measured, rel=0.1)
    field = 20 * np.log10(ocean.deep_wave(76, np.array([1.6e6, 4.5e6, 11.5e6]), night=True) / 376.73)
    assert np.abs(field - np.array([-145.6, -153.2, -160.0])).max() < 2
    heard = ocean.listen_below(ocean.deep_wave(76, 5e6), 76, np.array([0, 140, 250.0]), bandwidth=1, length=300)
    assert heard[0] - 1 < heard[1] <= heard[0] < -10 and heard[2] < heard[0] - 20
    assert ocean.deep_wave(76, 5e6, current=600.0) == pytest.approx(2 * ocean.deep_wave(76, 5e6))
    with pytest.raises(ValueError, match="40 to 300 Hz"):
        ocean.deep_wave(1000, 5e6)


def test_noise_of_storms_as_drawn_by_the_itu():
    # Recommendation ITU-R P.372-16, figures 1 and 2, read by eye at the grid lines
    for f, loud, quiet in ((100, 216, 206), (1e3, 184, 152), (1e4, 173, 149), (1e5, 141, 74)):
        assert float(ocean.storm_noise(f, 0.5)) == pytest.approx(loud, abs=1.5) and float(ocean.storm_noise(f, 99.5)) == pytest.approx(quiet, abs=1.5)
    assert float(ocean.storm_noise(2e4)) == pytest.approx((ocean.storm_noise(2e4, 0.5) + ocean.storm_noise(2e4, 99.5)) / 2)
    with pytest.raises(ValueError):
        ocean.storm_noise(1e6)


# radio over the sea ----------------------------------------------------------------------------------------------------------------

def test_wave_solver_against_two_rays_and_the_itu_behind_the_horizon():
    from propagon.itu.path_profile import spherical_earth_loss
    flat = ocean.SeaRadio(1.5e9, 25, wind=0, wave_height=0, air=ocean.Air(gradient=-1e6 / 6.371e6 * 1e3 + 1e-6))
    d, h = np.array([5e3, 12e3]), np.array([4.0, 10.0])
    assert np.abs(20 * np.log10(np.abs(flat.factor(d, h)) / np.abs(flat._two_rays(d[:, None], h[None])))).max() < 0.8
    sea = ocean.SeaRadio(1e9, 25, wind=0, wave_height=0)
    d = np.array([40e3, 50e3, 70e3])
    itu = [spherical_earth_loss(x / 1e3, 25, 10, 1.0, sea.air.radius / 1e3, 1.0, "V") for x in d]
    assert np.abs(-20 * np.log10(np.abs(sea.factor(d, 10.0)[:, 0])) - itu).max() < 1.5
    assert 20e3 < sea.horizon < 21e3


def test_damp_air_carries_radio_past_the_horizon():
    assert 5 < ocean.duct_height(28, 75, 29, 8) < 30 and ocean.duct_height(20, 98, 12, 4) < 2      # trade wind; warm damp air over cold water
    plain, duct = ocean.SeaRadio(10e9, 10), ocean.SeaRadio(10e9, 10, air=15.0)
    assert plain.loss_db(60e3, 8.0) - duct.loss_db(60e3, 8.0) > 20
    assert float(ocean.refractivity(15, 0, 1013.25)) == pytest.approx(77.6 * 1013.25 / 288.15)


def test_a_ship_swings_with_waves_longer_than_itself():
    w, t = ocean.Waves(8, seed=2), np.arange(0, 120, 0.5)
    buoy = ocean.ship_motion(w, t, length=0.5, beam=0.5)
    assert np.abs(buoy["heave"] - w.elevation(t, [0.0])[:, 0]).max() < 0.1
    boat, tanker = ocean.ship_motion(w, t, 12, 4, 45), ocean.ship_motion(w, t, 300, 50, 45)
    assert boat["heave"].std() > 5 * tanker["heave"].std() and boat["pitch"].std() > 1 > tanker["pitch"].std()
    level = ocean.SeaRadio(5.8e9, 25, wind=8).on_ship(8e3, 5.0, t[:60], 25, 7, beamwidth=20)
    assert level.shape == (60,) and 0.05 < level.std() < 10


# places ----------------------------------------------------------------------------------------------------------------------------

def test_places_have_water_and_depth():
    rows = ocean.places()
    assert len(rows) == 28 and len({r["id"] for r in rows}) == 28
    for r in rows:
        p = ocean.place(r["id"])
        assert p.depths.min() > 0 and 10e3 < p.length < 200e3 and p.water.depth[0] == 0 and 1400 < p.water.speed.min() < p.water.speed.max() < 1700
        assert p.seabed in ocean.SEABEDS and p.light in ocean.WATERS and "World Ocean Database" in p.water.source
    assert ocean.place("Mariana Trench").depths.max() > 10800
    with pytest.raises(ValueError):
        ocean.place("atlantis")


def test_ways_to_send_a_message_at_a_place():
    p = ocean.place("cartagena")
    w = p.ways(source=40, receiver=20, distance=[5.0, 1000.0], photons=8000)
    assert w["light"][0] > w["sound"][0] > w["magnetic"][0] > 1e3 and w["light"][1] == 0 and w["sound"][1] > 1e5 and (w["radio"] == 0).all()
    deck = p.ways(source=-15, receiver=-10, distance=2000.0)
    assert deck["radio"][0] > 1e8 and deck["sound"][0] == 0
    with pytest.raises(ValueError):
        p.ways(source=90, receiver=20, distance=100.0)
    mine = ocean.SeaPlace("Bay", [30.0, 40, 60], 5000.0, ocean.WaterColumn([0, 60], [18, 12]), "silt", "harbour")
    back = mine.sound(5000.0, backwards=True)
    assert float(back.depth(0)) == 60 and float(back.depth(5000)) == 30 and float(mine.depth(2500)) == 40
    assert mine.radio(0.0).seabed[0] < mine.radio(0.0).conductivity
