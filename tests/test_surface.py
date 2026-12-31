"""Loss over many lines of ground."""
import numpy as np
import pytest

from propagon import surface


def hills(n=3, length=1500.0):
    x = np.arange(0, length + 1, 5.0)
    return [(x, 25 * np.sin(x / 300 + k) ** 2) for k in range(n)]


def test_lines_over_given_ground():
    s = surface.ground_lines("mars", fc=[433e6], profiles=hills(), height=10, receiver=1.5)
    assert s.loss_db.shape == (3, 1, len(s.distance)) and s.visible.any() and not s.visible.all()
    seen, hidden = s.fit(433e6, "visible"), s.fit(433e6, "hidden")
    assert hidden["excess"] > seen["excess"] + 5 and s.fit(433e6)["exponent"] > 2
    c = s.coverage(433e6, 110)
    assert c[0] == 1 and c[-1] <= c[0] and (s.coverage(433e6, 400) == 1).all()
    with pytest.raises(ValueError, match="not computed"):
        s.excess(1e9)
    with pytest.raises(ValueError, match="visible"):
        s.fit(433e6, "seen")


def test_free_space_gives_exponent_two():
    r = np.arange(100, 4000, 10.0)
    s = surface.GroundLines(np.array([1e9]), r, np.zeros((4, 1, len(r))), np.ones((4, len(r)), bool), np.zeros((4, 3)))
    f = s.fit(1e9)
    assert f["exponent"] == pytest.approx(2, abs=1e-9) and f["at_1m"] == pytest.approx(32.45, abs=0.01) and f["spread"] < 1e-9
    assert np.abs(s.excess(1e9)).max() < 1e-9                                             # also at the two ends
    with pytest.raises(ValueError, match="hidden"):
        s.fit(1e9, "hidden")


def test_needs_a_place():
    with pytest.raises(ValueError, match="lat and lon"):
        surface.ground_lines("mars")
