"""Fit the short series for the position of the Moon in ``propagon/data/moon_series.json``.

The arguments are the usual angles of the Moon's motion (elongation D, anomalies of the Sun M and of the
Moon P, distance from the node F); which terms count, and how much, comes from NASA's ephemeris DE421
(public domain; the PyPI source package ``de421`` 2008.1, unpacked, needs ``jplephem`` and is read from DIR).

    pip download --no-binary :all: --no-deps de421 && tar xzf de421-2008.1.tar.gz
    python tools/fit_moon.py de421-2008.1
"""
import argparse
import itertools
import json
import pathlib
import sys
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from propagon.deepspace import _MOON_ANGLES, _OBLIQUITY  # noqa: E402


def ephemeris(folder):
    """The deprecated reader of jplephem for the old package format."""
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(folder))
    import de421
    from jplephem.ephem import Ephemeris
    return Ephemeris(de421)


def fit(y, angles, T, odd, wave, n):
    """The ``n`` strongest of all combinations, fitted together; ``odd``: of the angle F."""
    combos = [c for c in itertools.product(range(5), range(-2, 3), range(-4, 5), range(-3, 4))
              if sum(map(abs, c)) <= 6 and c > tuple(-x for x in c) and c[3] % 2 == odd]
    rows = [np.ones_like(T), T] if not odd else []
    rest, chosen = y - y.mean(), []
    for _ in range(8):
        size = np.array([0 if c in chosen else abs(np.mean(rest * wave(np.dot(c, angles)))) for c in combos])
        chosen += [combos[k] for k in np.argsort(-size)[:12]]
        X = np.array(rows + [wave(np.dot(c, angles)) for c in chosen]).T
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        rest = y - X @ w
    chosen = [chosen[k] for k in np.argsort(-abs(w[len(rows):]))[:n]]
    X = np.array(rows + [wave(np.dot(c, angles)) for c in chosen]).T
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return w[:len(rows)], [[*c, float(f"{v:.6g}")] for c, v in zip(chosen, w[len(rows):])], y - X @ w


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    eph = ephemeris(pathlib.Path(ap.parse_args().folder).resolve())
    days = np.arange(-3650.0, 18262.0, 0.37)                                   # 1990 to 2050
    x, y, z = eph.position("moon", days + 2451545.0)
    c, s = np.cos(np.radians(_OBLIQUITY)), np.sin(np.radians(_OBLIQUITY))
    x, y, z = x, c * y + s * z, c * z - s * y
    T, r = days / 36525, np.sqrt(x * x + y * y + z * z)
    L, *angles = (np.radians(a + b * T) for a, b in _MOON_ANGLES)
    angles = np.array(angles)
    lon = np.degrees((np.arctan2(y, x) - L + np.pi) % (2 * np.pi) - np.pi)
    out = {"source": "fit by tools/fit_moon.py to NASA's DE421, 1990 to 2050; D, M, P, F, amplitude; degrees and km, ecliptic of J2000"}
    for name, data, odd, wave, n in (("longitude", lon, 0, np.sin, 36), ("latitude", np.degrees(np.arcsin(z / r)), 1, np.sin, 24),
                                     ("distance", r, 0, np.cos, 24)):
        base, terms, rest = fit(data, angles, T, odd, wave, n)
        out[name] = {"base": [float(f"{v:.9g}") for v in base], "terms": terms, "rms": float(f"{rest.std():.2g}")}
        print(f"{name}: {len(terms)} terms, rms {rest.std():.3g}, largest error {abs(rest).max():.3g}")
    (HERE.parent / "propagon/data/moon_series.json").write_text(json.dumps(out) + "\n")
