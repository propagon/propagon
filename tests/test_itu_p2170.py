"""ITU-R P.2170-0, links on the ground of the Moon."""
import importlib
import math

import numpy as np
import pytest

from propagon.itu import p2170, p2170_area

earth = importlib.import_module("propagon.longley_rice")
MOON = 1737400.0


def flat(d, n=801):
    return np.linspace(0, d, n), np.zeros(n)


@pytest.mark.parametrize("fc", [150e6, 2.1e9])
@pytest.mark.parametrize("dh", [0.0, 30.0, 300.0])
def test_diffraction_against_the_model_for_the_earth(fc, dh):
    # the same formulas in NTIA's program, on a world as large as the Moon and without its term for clutter
    h, f, zg = [10.0, 2.0], fc / 1e6, complex(0.5)
    dl = [earth._smooth_horizon(v, dh, MOON) for v in h]
    ends = [earth._smooth_angle(v, x, dh, MOON) for v, x in zip(h, dl)]
    dsl, tl = sum(math.sqrt(2 * v * MOON) for v in h), -max(sum(ends), -sum(dl) / MOON)
    clutter = min(15.0, 5 * math.log10(1 + 1e-5 * h[0] * h[1] * f * earth._sigma_h(earth._rough(dsl, dh))))
    x = (MOON ** 2 / f) ** (1 / 3)
    d3 = max(dsl, sum(dl) + 5 * x)
    a3, a4 = (earth._diffraction(v, dl, h, zg, MOON, dh, h, False, tl, dsl, f) - clutter for v in (d3, d3 + 10 * x))
    assert p2170_area(60e3, fc, *h, roughness=dh).attenuation == pytest.approx(a3 + (a4 - a3) / (10 * x) * (60e3 - d3), abs=0.7)


def test_smooth_moon_against_the_full_wave():
    # TerrainWave over smooth lunar soil at 450 MHz, antennas 10 and 2 m high
    for d, wave in ((2e3, 15.1), (5e3, 24.7), (10e3, 34.9), (20e3, 53.0), (30e3, 71.5), (45e3, 100.3)):
        assert p2170(*flat(d), 450e6, 10, 2).attenuation == pytest.approx(wave, abs=1.6)
    assert p2170(*flat(10e3), 450e6, 10, 2, constant=63.798).attenuation > 50                  # the constant as printed misses by 20 dB


def test_loss_grows_with_distance_and_share():
    a = [p2170_area(d, 2e9, 10, 2, roughness=100).attenuation for d in (1e3, 5e3, 20e3, 60e3)]
    assert a == sorted(a)
    low, mid, high = (p2170_area(5e3, 2e9, 10, 2, roughness=100, location=q) for q in (0.1, 0.5, 0.9))
    assert low.attenuation < mid.attenuation < high.attenuation and mid.spread < 10
    assert mid.loss - mid.attenuation == pytest.approx(20 * math.log10(4 * math.pi * 5e3 * 2e9 / 299792458))
    assert mid.mode == "line-of-sight" and p2170_area(60e3, 2e9, 10, 2).mode == "diffraction"


def test_hills_and_heights():
    x = np.arange(0, 6001, 10.0)
    ridge = 80 * np.exp(-((x - 3000) / 300) ** 2)
    assert p2170(x, ridge, 450e6, 10, 2).attenuation > p2170(x, 0 * x, 450e6, 10, 2).attenuation - 5
    bowl = 60 * ((x - 3000) / 3000) ** 2                                                       # both ends on a rim, in full view
    assert p2170(x, bowl, 450e6, 10, 2, heights="terrain").attenuation < p2170(x, bowl, 450e6, 10, 2).attenuation - 5
    same = [p2170(x, ridge + c, 450e6, 10, 2, permittivity=e).attenuation for c, e in ((0, 3 - 0.01j), (-2000, 3 + 0.01j))]
    assert same[0] == pytest.approx(same[1])


def test_heights_over_the_terrain_as_in_the_model_for_the_earth():
    x = np.arange(0, 6001, 10.0)
    for z in (60 * ((x - 3000) / 3000) ** 2, 80 * np.exp(-((x - 3000) / 300) ** 2) + 0.004 * x):       # in view, and behind a ridge
        th, dl, he, dh = earth._profile_geometry(z, 10.0, 1 / MOON, (10.0, 2.0))
        r = p2170(x, z, 450e6, 10, 2, heights="terrain")
        assert r.horizons == pytest.approx(dl) and r.roughness == pytest.approx(dh)
    # foot of the mast 30 m over the plain in front of it, the other end behind a ridge: the mast counts as higher
    z = 30 * np.exp(-(x / 200) ** 2) + 80 * np.exp(-((x - 4500) / 200) ** 2)
    assert p2170(x, z, 450e6, 10, 2, heights="terrain").attenuation < p2170(x, z, 450e6, 10, 2).attenuation - 2


def test_sign_of_the_horizon_over_rough_ground():
    ground = importlib.import_module("propagon.itu.p2170")
    for dh in (30.0, 500.0, 3000.0):
        he = (10.0, 2.0)
        dl = [earth._smooth_horizon(h, dh, MOON) for h in he]
        assert ground._angles(he, dl, dh) == pytest.approx([earth._smooth_angle(h, v, dh, MOON) for h, v in zip(he, dl)])
        assert sum(ground._angles(he, dl, dh, printed=True)) < -sum(dl) / MOON < sum(ground._angles(he, dl, dh))      # as printed, eq. (A-16) always takes its other term
    rough, printed = (p2170_area(2e3, 2.4e9, 10, 1.5, roughness=500, permittivity=3, printed=q).attenuation for q in (False, True))
    assert rough > 50 and printed < 15
    assert p2170_area(2e3, 2.4e9, 10, 1.5, roughness=1e-9) == p2170_area(2e3, 2.4e9, 10, 1.5, roughness=1e-9, printed=True)


@pytest.mark.parametrize("change, words", [(dict(fc=1e6), "20 MHz"), (dict(h_tx=0.1), "0.5 m"), (dict(location=1), "share"), (dict(pol="up"), "vertical")])
def test_limits(change, words):
    with pytest.raises(ValueError, match=words):
        p2170(*flat(2e3), **{**dict(fc=1e9, h_tx=10, h_rx=2), **change})
    with pytest.raises(ValueError, match="evenly"):
        p2170([0, 1, 5, 9, 12], np.zeros(5), 1e9, 10, 2)


# ---- Part C: the ground ----------------------------------------------------------------
def test_soil_of_part_c():
    ground = importlib.import_module("propagon.itu.p2170")
    assert ground.regolith_depth(-1200) == 9.5 and ground.regolith_depth([-9000, 9000]) == pytest.approx([1.0, 18.0], abs=0.01)
    e = ground.regolith_permittivity(1.5e9, ground.regolith_density([0, 0.2, 2.0]), 4 + 15)
    assert e.real == pytest.approx([2.05, 3.22, 3.40], abs=0.02)                               # read off figures 6 and 7 of the text
    assert -e.imag / e.real * 1e3 == pytest.approx([6.7, 11.5, 12.3], abs=0.15)


def test_rock_of_part_c():
    ground = importlib.import_module("propagon.itu.p2170")
    e = ground.rock_permittivity(1e9, np.array([2.0, 3.3]))
    assert e.real == pytest.approx([3.6826, 8.5931], abs=1e-4)                                  # the limits that the text gives
    assert -(e.imag / e.real)[0] == pytest.approx(10 ** (0.1919 * 2 + 0.418 - 3.26), rel=1e-6)
    assert ground.rock_permittivity(10.0, 3.0, 400.0).imag / ground.rock_permittivity(10.0, 3.0, 0.0).imag > 10     # warm rock conducts at 10 Hz
    assert ground.rock_permittivity(1e6, 3.0, 400.0) == pytest.approx(ground.rock_permittivity(1e6, 3.0, 0.0), rel=1e-6)


def test_mixture_of_soil_and_rock():
    ground = importlib.import_module("propagon.itu.p2170")
    soil, rock = 3 - 0.03j, 8 - 0.05j
    share = np.linspace(0, 1, 11)
    e = ground.mixed_permittivity(soil, rock, share)
    assert e[0] == pytest.approx(soil) and e[-1] == pytest.approx(rock) and np.all(np.diff(e.real) > 0)
    # spheres in a medium that is the mixture itself: what one kind scatters the other cancels (Bruggeman)
    assert np.abs((1 - share) * (soil - e) / (soil + 2 * e) + share * (rock - e) / (rock + 2 * e)).max() < 1e-12
    printed = ground.mixed_permittivity(soil, rock, share, printed=True)
    assert printed[0] == pytest.approx(soil) and abs(printed[-1] - rock) > 1                    # eq. (C-16) as printed does not end at the rock
