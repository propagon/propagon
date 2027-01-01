"""Small hills for places on Mars that have no fine map.

The maps of the whole of Mars show hills that are wider than about 1.5 km. The smaller ones are missing, and without them a
radio seems to reach farther than it will: at 225 places with a 1 m map (HiRISE), 44 % of the ground within 2 km is in view of
a mast of 10 m, and the global maps say 66 %. The hills themselves cannot be known without a better map, but their typical
size can. :func:`add_small_hills` adds such hills by chance; each number gives other hills, and several numbers give the range
in which the truth may lie. It also fills up the mean of the 20 m maps (:mod:`propagon.picture_maps`), which shows the
hills wider than 500 m and 80 % of the height of those of 300 m, but only 44 % at 150 m and 26 % at 100 m.

The size comes from the spectra of those places (``tools/make_small_hills.py``): the height of the waves of each half octave
from 2 km down to 22 m, as a power of the relief of larger hills around, which the map does show. Beyond 30 degrees of latitude
they are lower, near the poles less than half as high: a young mantle with much ice has smoothed the ground there (Kreslavsky
and Head, J. Geophys. Res. 105, 26695, 2000). At one relief the measured places still differ by a factor of about 2 either way.
Each drawing differs like one of these places, taken by chance from those with larger hills like here. Shorter waves go on in
the same row. The hills are as uneven as the measured ones: rough here and smooth there over some kilometres."""
from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import numpy as np

from . import _limits
from .picture_maps import AverageMap, _from_middle, _Grid, average_maps

__all__ = ["HillyMap", "add_small_hills", "draw"]


@functools.lru_cache(maxsize=None)
def _table(kind="global"):
    """``global`` or ``mars-20m``: how high the small hills are, against the larger ones on such a map."""
    d = json.loads((Path(__file__).parent / "data" / "mars_small_hills.json").read_text(encoding="utf-8"))[kind]
    return {k: np.array(v, float) if isinstance(v, list) else v for k, v in d.items()}


def _relief(z, t):
    """log10 of the height (rms, m) of the larger hills, waves of ``waves_m``, in windows of ``window_m`` of a map with a point every ``step_m``, one window for
    each km. And the mean square (m2) of the waves of each band of the table ``t`` that the map shows already."""
    step, edges = t["step_m"], t["edges_m"]
    n, every = int(round(t["window_m"] / step)), int(round(1000 / step))
    Y, X = np.mgrid[:n, :n]
    P = np.c_[X.ravel() / n - 0.5, Y.ravel() / n - 0.5, np.ones(n * n)]
    q = np.lib.stride_tricks.sliding_window_view(z, (n, n))[::every, ::every]
    rows, columns = q.shape[:2]
    q = q.reshape(-1, n * n)
    q = (q - (q @ np.linalg.pinv(P).T) @ P.T).reshape(-1, n, n)           # without their slope
    w = np.outer(np.hanning(n), np.hanning(n))
    k = np.hypot(np.fft.fftfreq(n, step)[:, None], np.fft.fftfreq(n, step)[None])
    power = np.abs(np.fft.fft2(q * w / np.sqrt((w ** 2).mean()))) ** 2 / n ** 4
    relief = 0.5 * np.log10(np.maximum((power * ((k > 1 / t["waves_m"][1]) & (k <= 1 / t["waves_m"][0]))).sum((1, 2)), 1e-4)).reshape(rows, columns)
    return relief, np.array([np.median((power * ((k > 1 / a) & (k <= 1 / b))).sum((1, 2))) for a, b in zip(edges[:-1], edges[1:])])


def _size(n):
    """The next number that a Fourier transform likes."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _bilinear(z, row, column):
    i, j = (np.clip(q.astype(int), 0, n - 2) for q, n in zip((row, column), z.shape))
    u, v = np.clip(row - i, 0, 1)[:, None], np.clip(column - j, 0, 1)[None]
    i, j = i[:, None], j[None]
    return (z[i, j] * (1 - u) + z[i + 1, j] * u) * (1 - v) + (z[i, j + 1] * (1 - u) + z[i + 1, j + 1] * u) * v


def draw(relief, x, y, seed, has=None, table=None, latitude=0.0):
    """Heights in metres of random small hills at the points ``x`` and ``y`` (evenly spaced, m). ``relief``: of the larger hills around, log10 of metres,
    a number or a function of x and y that gives it on their grid. ``has``: mean square in m2 of each band that the map shows already. ``latitude`` in degrees."""
    t, rng = table or _table(), np.random.default_rng(seed)
    d, e = abs(float(x[1] - x[0])), t["edges_m"]
    level = np.clip(relief(x, y) if callable(relief) else np.full((len(y), len(x)), float(relief)), t["relief"].min(), t["relief"].max())
    middle = float(level.mean())
    alike = np.argsort(np.abs(t["relief"] - middle), kind="stable")[:max(len(t["relief"]) // 3, 1)]      # measured places with larger hills like here
    size = t["slope"] * middle + t["polar"] * max(abs(latitude) - 30, 0) / 10 + t["level"] + t["wider"] * t["apart"][rng.choice(alike)]
    size = np.minimum(size, t["most"])
    size = np.sqrt(np.maximum(10 ** (2 * size) - (0.0 if has is None else has), 0.0))
    while e[-1] > 2 * d:                                                # shorter waves than the 1 m maps were read for
        e, size = np.r_[e, e[-1] / np.sqrt(2)], np.r_[size, size[-1] * t["shorter"]]
    power = np.r_[t["slope"], np.full(len(size) - len(t["slope"]), t["slope"][-1])]
    n = _size(max(len(x), len(y)) + int(np.ceil(2000 / d)))             # the far edge must not repeat the near one
    f = np.fft.fftfreq(n, d)
    k = np.hypot(f[:, None], np.fft.rfftfreq(n, d)[None])
    wave = 1 / np.maximum(k, 1e-12)
    F, z = np.fft.rfft2(rng.standard_normal((n, n))), 0.0
    both = np.where((np.arange(k.shape[1]) == 0) | (2 * np.arange(k.shape[1]) == n), 1.0, 2.0)          # the other half of the spectrum
    for group in np.array_split(np.arange(len(size)), 5):
        a = np.zeros(k.shape)
        for b in group:
            m = (wave < e[b]) & (wave >= e[b + 1])
            count = float((m * both).sum())
            if count:
                a[m] = size[b] / np.sqrt(count)
        z = z + np.fft.irfft2(F * a, (n, n))[:len(y), :len(x)] * n * 10 ** (power[group].mean() * (level - middle))
    s = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * ((wave < 4000) & (wave >= 1000)), (n, n))
    s = s[:len(y), :len(x)] / max(float(s.std()), 1e-12)
    uneven = t["uneven"] * np.exp(t["uneven_varies"] * rng.standard_normal())
    return t["scale"] * z * np.exp(uneven * s - uneven ** 2)


def _draw(relief, has, t, first, x, y, seed, latitude):
    """:func:`draw` with what :func:`_relief` found on a map whose first point lies ``first`` m east and north of the middle."""
    east, north = (f + (t["window_m"] - t["step_m"]) / 2 for f in first)  # the middle of the first window
    return draw(lambda x, y: _bilinear(relief, (y - north) / 1000, (x - east) / 1000), x, y, seed, has, t, latitude)


@dataclasses.dataclass(eq=False)
class HillyMap(_Grid):
    """A height map of Mars with typical small hills (:func:`add_small_hills`), for ``source`` of the functions of :mod:`propagon.planets`, :mod:`propagon.surface` and others."""

    ends = "the map with drawn hills does not reach"                       # start of the warning of these functions
    world: str
    lat: float
    lon: float
    spacing: float                                                         #: of the heights, in m
    x: np.ndarray                                                          #: m east of the place
    y: np.ndarray                                                          #: m north of the place
    z: np.ndarray                                                          #: heights in m above the level surface, one row for each ``y``
    hills: np.ndarray                                                      #: what was added to the map, in m
    relief: float                                                          #: height (rms) of the larger hills from which theirs follows, in m: waves of 1.4 to 4 km, on 20 m maps of 250 to 500 m
    seed: int
    credit: str


def add_small_hills(world, lat: float, lon: float, size: float, seed: int, source=None, spacing: float = 20.0, cache_dir=None) -> HillyMap:
    """A map of ``size`` m around a place of Mars with the hills that are missing in the public maps::

        from propagon.small_hills import add_small_hills
        for seed in range(12):
            ground = add_small_hills("mars", 4.5, 135.6, 5000, seed)                  # 2.5 km to each side
            lines = ground_lines("mars", 4.5, 135.6, 433e6, length=2400, source=ground)

    ``seed``: a whole number. Each draws other hills, and both their places and their strength are left to chance: take about twelve and look at the
    range of the results. Where the map ends the public ones go on, without small hills, and a warning says so. ``source``: ``mars-200m`` or ``mars-463m``
    (None: what :func:`propagon.planets.fetch_heights` takes), or ``mars-20m``, whose maps cover 21 % of Mars and leave less to chance. ``spacing`` of the
    points in m; waves shorter than two of them are left out."""
    from . import planets

    w = planets._world(world)
    if w is not planets.MARS:
        raise ValueError("the size of the small hills is known here for Mars only")
    _limits.place(lat, lon)
    _limits.above("the size in m", size)
    _limits.between("the spacing in m", spacing, 1, 500)
    if isinstance(source, str) and source == "mars-20m":
        source = average_maps(w, lat, lon, max(size + 200, 4000.0), cache_dir=cache_dir)
    if not (source is None or isinstance(source, AverageMap) or source in ("mars-200m", "mars-463m")):
        raise ValueError("small hills are missing in the maps mars-200m, mars-463m and mars-20m; finer maps have them")
    n = int(np.ceil(size / 2 / spacing)) + 3
    if n > 2000:
        raise ValueError(f"{2 * n + 1} points on a side are too many; take a larger spacing or a smaller size")
    x = np.arange(-n, n + 1) * float(spacing)

    def places(x):
        X, Y = np.meshgrid(x, x)
        return planets.travel(w, (lat, lon), np.degrees(np.arctan2(X, Y)), np.hypot(X, Y))
    chosen = source is None
    if isinstance(source, AverageMap):
        t, (east, north) = _table("mars-20m"), (float(v) for v in _from_middle(w, source.lat, source.lon, lat, lon))      # where the place lies on this map
        if planets._world(source.world) is not w or source.x[-1] < max(abs(east), abs(north)) + size / 2 or len(source.x) * t["step_m"] < t["window_m"]:
            raise ValueError(f"the mean of the 20 m maps must cover the whole square and be at least {t['window_m'] / 1000:g} km wide")
        first, larger = (source.x[0] - east, source.y[0] - north), planets._filled(source.z)
    else:
        t = _table("global")
        far = max(np.ceil(size / 2 / 1000), 1.0) * 1000 + (t["window_m"] - t["step_m"]) / 2
        wide = places(np.arange(-far, far + 1, t["step_m"]))
        source = planets._choose(w, *wide, t["step_m"], source, cache_dir)
        first, larger = (-far, -far), planets._complete(w, source, chosen, *wide, cache_dir, t["step_m"])[0]
    relief, has = _relief(larger, t)
    z, credit = planets._complete(w, source, chosen, *places(x), cache_dir, spacing)
    hills = _draw(relief, has, t, first, x, x, seed, lat)
    return HillyMap(w.name.lower(), float(lat), float(lon), float(spacing), x, x.copy(), z + hills, hills, float(10 ** relief.mean()), seed,
                    credit + "; typical small hills drawn by propagon")
