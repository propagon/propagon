"""Classic empirical path loss models against the numbers their sources print."""
import warnings

import numpy as np
import pytest

from propagon.empirical import (EmpiricalRangeWarning, cost231_hata, extended_hata, extended_hata_sigma, okumura_hata,
                                walfisch_ikegami)


def _line(fn, *a, **k):
    x = fn(np.array([1e3, 10e3]), *a, **k)
    return x[0], x[1] - x[0]


def test_hata_link_budgets_of_tr_43030():
    # Table of Sec. 3.4.2: urban 123.3 + 33.7 log d, quasi-open 95.7 + 31.8 log d, open 90.7 + 31.8 log d
    assert _line(okumura_hata, 900e6, 50, 1.5) == pytest.approx((123.3, 33.7), abs=0.1)
    assert _line(okumura_hata, 900e6, 100, 1.5, "quasi-open") == pytest.approx((95.7, 31.8), abs=0.6)
    assert _line(okumura_hata, 900e6, 100, 1.5, "open") == pytest.approx((90.7, 31.8), abs=0.6)
    # DCS 1800: urban 133.2 + 33.8 log d, quasi-open 105.1 + 33.3 log d, open 100.1 + 33.3 log d
    assert _line(cost231_hata, 1800e6, 50, 1.5) == pytest.approx((133.2, 33.8), abs=0.2)
    assert _line(cost231_hata, 1800e6, 60, 1.5, "quasi-open") == pytest.approx((105.1, 33.3), abs=0.6)
    assert _line(cost231_hata, 1800e6, 60, 1.5, "open") == pytest.approx((100.1, 33.3), abs=0.6)
    assert cost231_hata(1e3, 1.8e9, 50, 1.5, metropolitan=True) - cost231_hata(1e3, 1.8e9, 50, 1.5) == pytest.approx(3)


def test_walfisch_ikegami():
    # microcell formula of TR 43.030 Sec. 3.4.3: 101.7 + 26 log d (900 MHz), 107.7 + 26 log d (1800 MHz)
    assert walfisch_ikegami(1e3, 900e6, 10, 1.5, los=True) == pytest.approx(101.7, abs=0.05)
    assert walfisch_ikegami(1e3, 1800e6, 10, 1.5, los=True) == pytest.approx(107.7, abs=0.05)
    d = np.array([200.0, 1000, 5000])
    above, below = walfisch_ikegami(d, 1.8e9, 30, 1.5), walfisch_ikegami(d, 1.8e9, 10, 1.5)
    assert np.all(np.diff(above) > 0) and np.all(below > above)
    # term by term: free space 97.51, roof to street 24.29, screens 6.17 dB (defaults, street at 90 degrees)
    assert walfisch_ikegami(1e3, 1.8e9, 30, 1.5) == pytest.approx(97.51 + 24.29 + 6.17, abs=0.02)


def test_extended_hata():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = np.geomspace(1, 1e5, 400)
        for f in (100e6, 900e6, 1.8e9, 2.6e9):
            L = extended_hata(d, f, 30, 1.5)
            assert np.all(np.diff(L) > -1e-9) and np.max(np.diff(L)) < 1.6          # continuous
        for f in (150e6, 2e9):
            assert extended_hata(5e3, f * 1.0001, 30, 1.5) == pytest.approx(extended_hata(5e3, f * 0.9999, 30, 1.5), abs=0.05)
    assert extended_hata(5e3, 900e6, 1.5, 50) == extended_hata(5e3, 900e6, 50, 1.5)
    assert extended_hata(5e3, 900e6, 50, 1.5) == pytest.approx(okumura_hata(5e3, 900e6, 50, 1.5), abs=0.2)
    assert extended_hata(5e3, 900e6, 50, 1.5, "suburban") == pytest.approx(okumura_hata(5e3, 900e6, 50, 1.5, "suburban"), abs=0.2)
    assert extended_hata_sigma([10, 70, 150, 400, 5000]) == pytest.approx([3.5, 7.75, 12, 10.5, 9])


def test_range_warnings():
    with pytest.warns(EmpiricalRangeWarning):
        okumura_hata(5e3, 3.5e9, 30, 1.5)
    with pytest.raises(ValueError):
        cost231_hata(5e3, 1.8e9, 30, 1.5, "suburban")
