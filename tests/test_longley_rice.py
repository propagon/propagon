"""Longley-Rice against the output of NTIA's own program (github.com/NTIA/itm).

Over 6,000 random links (point to point and area, all climates and variability
modes) the largest difference is 1e-5 dB; a few cases are kept here."""
import math

import numpy as np
import pytest

from propagon.itu import PathProfile
from propagon.longley_rice import longley_rice, longley_rice_area

Z = np.array([200 + 80 * math.sin(i / 9) + 30 * math.cos(i / 3.7) for i in range(101)])


def _profile(step):
    return PathProfile(np.arange(101) * step / 1000, Z)


def test_point_to_point():
    a = longley_rice(_profile(300), 900e6, 20, 2)
    assert (a.loss, a.mode) == (pytest.approx(176.3336706776, abs=1e-6), "diffraction")
    b = longley_rice(_profile(1000), 3.5e9, 100, 10, 1, 90, 70, pol="h")
    assert (b.loss, b.mode) == (pytest.approx(201.9412481743, abs=1e-6), "troposcatter")
    c = longley_rice(_profile(4000), 300e6, 300, 10, 95, climate="equatorial", variability="mobile", n0=360, ground="good")
    assert c.loss == pytest.approx(220.9676304534, abs=1e-6)


def test_area():
    a = longley_rice_area(20e3, 900e6, 50, 2)
    assert (a.loss, a.mode) == (pytest.approx(140.6841717852, abs=1e-6), "line-of-sight")
    b = longley_rice_area(200e3, 150e6, 100, 3, 30, ("very-careful", "careful"), 10, 50, 90,
                          "maritime-temperate-sea", "accidental", n0=340, pol="h", ground="sea-water")
    assert b.loss == pytest.approx(171.2933248660, abs=1e-6)
    c = longley_rice_area(5e3, 2.4e9, 10, 1.5, 0, ("careful", "random"), 50, 50, 95, "maritime-subtropical", "single",
                          n0=320, ground="poor")
    assert c.loss == pytest.approx(136.7188455218, abs=1e-6)


def test_uneven_profile_and_limits():
    d = np.r_[np.arange(0, 50) * 0.3, np.arange(50, 101, 2) * 0.3]
    p = PathProfile(d, np.interp(d, np.arange(101) * 0.3, Z))
    assert longley_rice(p, 900e6, 20, 2).loss == pytest.approx(176.33, abs=1.5)
    with pytest.raises(ValueError):
        longley_rice_area(5e3, 60e9, 10, 2)
    assert longley_rice_area(500, 900e6, 50, 2).warnings
