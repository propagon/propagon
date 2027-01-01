"""Fine height maps of Mars from pairs of pictures, and the mean of several of them.

The global maps of Mars have a height every 200 or 463 m and miss the small hills that
decide how far a radio reaches. The U.S. Geological Survey has made 126,618 finer maps
from pairs of pictures of NASA's Context Camera, with a height every 20 m. They cover
21 % of Mars, mostly places that missions have looked at, and 9 % with three maps or more.
A single map has a noise of 2 to 4 m, which looks like hills, and lies some 100 m beside
its true place. This module finds the maps of a place, moves them on top of each other,
takes the mean and removes what noise is left. The shortest way::

    area = planets.fetch_heights("mars", 4.5, 135.62, 4000, source="mars-20m")      # 10 to 30 s, later from the disk
    planets.skyline("mars", 4.5, 135.62, source="mars-20m")                         # with the global maps beyond 2 km

or step by step::

    fine = picture_maps.average_maps("mars", 4.5, 135.62, 4000)
    fine.maps, fine.noise                                       # the maps in it, and how uncertain the mean is, in m
    area = planets.fetch_heights("mars", 4.5, 135.62, 4000, source=fine)

Data: USGS Astrogeology, analysis ready data, in the public domain.
"""
from __future__ import annotations

import collections
import dataclasses
import functools
import json
import math
import re
import string
import time
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import planets
from .terrain import _cubic

__all__ = ["AverageMap", "PictureMap", "average_maps", "find_maps"]

_BUCKET = "https://astrogeo-ard.s3.us-west-2.amazonaws.com/"
_METHOD = 1                                                                # one more with each change of the mean: those on the disk are then made again


@dataclasses.dataclass(frozen=True)
class _Collection:
    """Maps in folders of their own, with the places of both pictures in the name of the folder."""

    world: str
    spacing: float                                                         # of the heights, in m
    folder: str                                                            # in the bucket
    file: str
    quality: str                                                           # file with the difference to the laser altimeter
    starts: tuple                                                          # how the names begin, to list them side by side
    blur: float                                                            # how far the matching of the pictures smears the hills, in m (standard deviation)
    laser: str                                                             # the map of the laser altimeter, a name of planets.HEIGHT_MAPS
    credit: str

    def address(self, name):
        return _BUCKET + self.folder + self.file.format(name)


_COLLECTIONS = {
    "mars": _Collection("mars", 20.0, "mars/mro/ctx/controlled/usgs_v2/", "{0}/{0}-DEM-geoid-adj.tif", "{0}/{0}-FINAL_geodiff-diff.csv",
                        tuple(a + b for a in string.ascii_uppercase for b in string.digits), 20.0, "mars-463m",
                        "NASA/JPL-Caltech/MSSS, Mars Reconnaissance Orbiter Context Camera; USGS"),
}


@dataclasses.dataclass(frozen=True)
class PictureMap:
    """A height map made from a pair of pictures (:func:`find_maps`)."""

    name: str
    url: str                                                               #: for ``source`` of :func:`~propagon.planets.fetch_heights`
    spacing: float                                                         #: of the heights, in m
    laser_rms: float                                                       #: difference to the heights of the laser altimeter, in m
    east: float = 0.0                                                      #: in an average: how far the map was moved to fit the others, in m
    north: float = 0.0
    noise: float = math.nan                                                #: in an average: rms difference to it, in m


class _Grid:
    """Heights ``z`` at evenly spaced points ``x`` and ``y`` around a place."""

    def heights(self, lat, lon):
        """Heights at any places, by cubic interpolation, NaN outside of the area."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        east, north = _from_middle(planets._world(self.world), self.lat, self.lon, lat, lon)
        c, r = (east - self.x[0]) / self.spacing, (north - self.y[0]) / self.spacing
        j, i = np.floor(c).astype(int) - 1, np.floor(r).astype(int) - 1
        out, on = np.full(lat.shape, np.nan), (j >= 0) & (i >= 0) & (j + 4 <= len(self.x)) & (i + 4 <= len(self.y))
        j, i = j[on], i[on]
        wr, wc = _cubic(r[on] - i - 1), _cubic(c[on] - j - 1)
        out[on] = sum(wr[m] * wc[n] * self.z[i + m, j + n] for m in range(4) for n in range(4))
        return out


@dataclasses.dataclass(eq=False)
class AverageMap(_Grid):
    """The mean of several height maps around a place (:func:`average_maps`), for ``source`` of the functions of :mod:`propagon.planets`."""

    ends = "the mean of the 20 m maps does not cover"                      # start of the warning of these functions
    world: str
    lat: float
    lon: float
    spacing: float                                                         #: of the heights, in m
    x: np.ndarray                                                          #: m east of the place
    y: np.ndarray                                                          #: m north of the place
    z: np.ndarray                                                          #: heights in m above the level surface, one row for each ``y``, NaN where no map has any
    count: np.ndarray                                                      #: number of maps at each place
    maps: tuple                                                            #: :class:`PictureMap` of each map in the mean
    noise: float                                                           #: uncertainty of the mean from the scatter of the maps, in m (NaN for one map)
    credit: str


def _from_middle(w, lat0, lon0, lat, lon):
    """How far places are to the east and north of a middle, in m, along the great circles from there (the way back from planets.travel)."""
    a, b, d = math.radians(lat0), np.radians(lat), np.radians(lon - lon0)
    east, north = np.cos(b) * np.sin(d), math.cos(a) * np.sin(b) - math.sin(a) * np.cos(b) * np.cos(d)
    side = np.hypot(east, north)
    far = w.radius * np.arctan2(side, math.sin(a) * np.sin(b) + math.cos(a) * np.cos(b) * np.cos(d)) / np.maximum(side, 1e-300)
    return far * east, far * north


def _get(url, first=None):
    """What a server answers, of a file only the ``first`` bytes. An HTTPError says that the file is not there, any other OSError that there was no answer."""
    for wait in (1, 3, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "propagon", **({"Range": f"bytes=0-{first - 1}"} if first else {})}), timeout=20).read()
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            if wait is None:
                raise OSError(f"no answer from {url}: {e}") from e
        except OSError:
            if wait is None:
                raise
        time.sleep(wait)


def _listed(q: _Collection, start):
    """Names of the folders that begin like this."""
    names, more = [], ""
    while True:
        t = _get(f"{_BUCKET}?list-type=2&delimiter=/&prefix={q.folder}{start}" + (f"&continuation-token={urllib.parse.quote(more, safe='')}" if more else "")).decode()
        names += [n[len(q.folder):-1] for n in re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", t)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", t)
        if not m:
            return names
        more = m[1].replace("&amp;", "&")


def _names(q: _Collection, cache_dir, days=180) -> tuple:
    """Names of all maps of a collection. The list stays on the disk, for half a year."""
    from .scene import _default_cache

    file = Path(cache_dir or _default_cache("planets")) / f"{q.world}-{q.spacing:g}m-maps.z"

    def kept():
        return tuple(zlib.decompress(file.read_bytes()).decode().split("\n"))
    if file.exists() and time.time() - file.stat().st_mtime < 86400 * days:
        return kept()
    try:
        with ThreadPoolExecutor(32) as pool:
            names = tuple(sorted(n for part in pool.map(lambda s: _listed(q, s), q.starts) for n in part))
    except OSError:
        if file.exists():
            return kept()
        raise
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{time.time_ns()}")
    part.write_bytes(zlib.compress("\n".join(names).encode(), 9))
    part.replace(file)
    return names


@functools.lru_cache(4)
def _middles(names: tuple):
    """Latitude of the middle of both pictures, and the western longitude in whole degrees, from the names of maps; and which names have them.

    A name holds the degree of latitude and longitude, and the place in the orbit in tenths of a degree, 1800 at the equator."""
    found = [re.findall(r"(\d{4})_X\w_(\d\d)([NS])(\d{3})W", n) for n in names]
    at = np.array([[(float(u), (float(b) + 0.5) * (-1 if s == "S" else 1), float(c)) for u, b, s, c in f] for f in found if len(f) == 2]).reshape(-1, 2, 3)
    lat = np.degrees(np.arcsin(np.sin(np.radians(at[:, :, 0] / 10 - 180)) * math.sin(math.radians(92.65))))
    return np.where(np.abs(lat - at[:, :, 1]) < 1, lat, at[:, :, 1]), at[:, :, 2], np.flatnonzero([len(f) == 2 for f in found])


def _near(q: _Collection, names, lat, lon, size):
    """Those of the maps that may cover ``size`` m around a place, the likely ones first.

    A picture is 30 km wide and mostly 100 to 300 km long. Its orbit, and the turn of the planet below it,
    lead it 0.126 degrees to the west for each degree to the north."""
    middle, west, which = _middles(tuple(names))
    c = math.cos(math.radians(lat))
    wide = max(15e3 - size / 2, 3e3) / (math.radians(1) * planets._world(q.world).radius * c)
    side = (-lon - west - 0.126 * (lat - middle) / c + 180) % 360 - 180    # from the western end of this degree
    chance = np.clip(np.minimum(1, side + wide) - np.maximum(0, side - wide), 0, 1) * np.clip(1.2 - np.abs(lat - middle) / 2, 0, 1)
    chance = chance.prod(1)
    return [names[which[i]] for i in np.argsort(-chance, kind="stable") if chance[i] > 0]


def _covers(q: _Collection, name, lat, lon):
    """Whether places lie in the outline of a map, from the small file that describes it."""
    try:
        shape = json.loads(_get(_BUCKET + q.folder + f"{name}/{name}.json"))["geometry"]
        parts = [shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]
        lines = [np.array([p[:2] for p in part[0]], float) for part in parts]
    except (urllib.error.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return False

    def inside(line):
        x, y = (line[:, :1] - lon + 180) % 360 - 180, line[:, 1:] - lat
        x2, y2 = np.roll(x, -1, 0), np.roll(y, -1, 0)
        cut = (y > 0) != (y2 > 0)                                          # edges that cross the parallel of the place, those to its east count
        return ((cut & (x - y * (x2 - x) / np.where(cut, y2 - y, 1) > 0)).sum(0) % 2).all()
    return any(inside(line) for line in lines)


def _laser_rms(q: _Collection, name):
    """Difference of a map to the heights of the laser altimeter, in m."""
    try:
        m = re.search(rb"StdDev of difference:\s+([\d.]+)", _get(_BUCKET + q.folder + q.quality.format(name), 2000))
    except urllib.error.HTTPError:
        return math.inf
    return float(m[1]) if m else math.inf


def find_maps(world, lat: float, lon: float, size: float = 0.0, most: int = 20, cache_dir=None) -> list[PictureMap]:
    """Public height maps made from pairs of pictures that cover ``size`` m around a place. Now for Mars,
    20 m apart (Context Camera of NASA's Mars Reconnaissance Orbiter).

    The ones that agree best with the laser altimeter come first. Maps with a picture in common share errors,
    thus each map counts as 30 % worse for every one before it that has a picture of it. Where thousands of maps
    cover a place, as in Jezero crater, only some hundred are looked at. This takes some 5 s. The first call also
    lists all 126,618 maps, in 5 to 10 s; this list stays on the disk."""
    w = planets._world(world)
    q = _COLLECTIONS.get(w.name.lower())
    if q is None:
        raise ValueError(f"no maps from pairs of pictures of {w.name} here; one of {', '.join(_COLLECTIONS)}")
    around = planets.travel(w, (lat, lon), np.arange(0, 360, 30.0), max(size / 2, 1.0))
    near, good, rms = _near(q, _names(q, cache_dir), lat, lon, size), [], {}
    with ThreadPoolExecutor(64) as pool:
        for k in range(0, len(near), 400):
            part = near[k:k + 400]
            rms.update(zip(part, pool.map(lambda n: _laser_rms(q, n), part)))
            part = sorted((n for n in part if math.isfinite(rms[n])), key=rms.get)
            for i in range(0, len(part), 64):
                if len(good) < 4 * most:
                    good += [n for n, on in zip(part[i:i + 64], pool.map(lambda n: _covers(q, n, *around), part[i:i + 64])) if on]
            if len(good) >= 4 * most:
                break
    rms = {n: rms[n] for n in good}
    found, used = [], collections.Counter()
    while rms and len(found) < most:
        n = min(rms, key=lambda n: rms[n] * (1 + 0.3 * sum(used[p] for p in n.split("__"))))
        found.append(PictureMap(n, q.address(n), q.spacing, rms.pop(n)))
        used.update(n.split("__"))
    return found


def _moved(z, rows, columns):
    """A grid of heights as seen from ``rows`` and ``columns`` further on, by cubic interpolation. NaN where that is outside."""
    for axis, s in ((0, rows), (1, columns)):
        n, t = math.floor(s), s - math.floor(s)
        w, m = _cubic(np.array(t)), z.shape[axis]
        out = np.zeros(z.shape)
        for k in range(4):
            at = np.arange(m) + n + k - 1
            part = np.take(z, np.clip(at, 0, m - 1), axis)
            bad = (at < 0) | (at >= m)
            part[(bad, slice(None)) if axis == 0 else (slice(None), bad)] = np.nan
            out += float(w[k]) * part if w[k] else 0.0 * np.nan_to_num(part)
        z = out
    return z


def average_maps(world, lat: float, lon: float, size: float, most: int = 8, cache_dir=None) -> AverageMap:
    """The mean of up to ``most`` public height maps from pairs of pictures, over ``size`` x ``size`` m around a place.

    The maps are moved sideways until their hills fit (they lie up to some 100 m apart), and up, down
    and tilted to the same level. The place is where most of them have it: in the middle
    (median) of their own positions. Maps that differ much more than the others are left out. What the
    maps do not agree on is noise and is taken out of the mean: on plains most of what is shorter than
    some 100 m, among hills little. With a single map the noise is estimated from its shortest
    wavelengths, which hold no hills. The result stays on the disk. Give it as ``source`` to
    :func:`~propagon.planets.fetch_heights`, :func:`~propagon.planets.fetch_profile` or
    :func:`~propagon.planets.skyline`; ``source="mars-20m"`` there calls this function.
    One picture is 30 km wide, thus areas of up to some 15 km find maps that cover them."""
    from .scene import _default_cache

    w = planets._world(world)
    q = _COLLECTIONS.get(w.name.lower())
    step, reach = q.spacing if q else 20.0, 600.0
    half = math.ceil(size / 2 / step) + 2                                  # cells from the middle to the edge, two more for the interpolation
    file = Path(cache_dir or _default_cache("planets")) / f"{w.name.lower()}-{step:g}m-mean-{lat:.5f}_{lon:.5f}_{half}_{most}_{_METHOD}.npz"
    if file.exists():
        try:
            return _load(file)
        except (OSError, ValueError, KeyError, EOFError):                  # a damaged file
            pass
    wide = max(half, math.ceil(3000 / step)) + math.ceil(reach / step) + 2
    g = np.arange(-wide, wide + 1) * step
    X, Y = np.meshgrid(g, g)
    at = planets.travel(w, (lat, lon), np.degrees(np.arctan2(X, Y)), np.hypot(X, Y))
    inner, middle, missed = (slice(wide - half, wide + half + 1),) * 2, (slice(wide - 5, wide + 6),) * 2, []

    def read(m, at=at, spacing=step):
        try:
            return np.asarray(planets._heights(m.url, *at, None, spacing, True), float)
        except (OSError, ValueError) as e:                                 # a map that is missing or damaged, or no answer
            if isinstance(e, OSError) and getattr(e, "code", 0) not in (403, 404):
                missed.append(m)
            return np.full(at[0].shape, np.nan)

    def usable(maps):
        return [(m, z) for m, z in zip(maps, pool.map(read, maps)) if np.isfinite(z[inner]).mean() > 0.7 and np.isfinite(z[middle]).any()]

    def rank(m, z):                                                        # where the pictures show little the map has gaps, and is worse also beside them
        return m.laser_rms * (3 - 2 * np.isfinite(z).mean())
    found = find_maps(w, lat, lon, size, 5 * most, cache_dir)
    with ThreadPoolExecutor(2 * most) as pool:
        laser, good = pool.submit(planets._heights, q.laser, *at, cache_dir, step, True), usable(found[:most + 2])
        if len(good) < 6 and len(found) > most + 2:                        # as on very flat land: look first which of the others have few gaps
            thin = (slice(inner[0].start, inner[0].stop, max(1, half // 12)),) * 2
            rough = pool.map(lambda m: read(m, tuple(v[thin] for v in at), 8 * step), found[most + 2:])
            good += usable([m for m, _ in sorted(zip(found[most + 2:], rough), key=lambda v: rank(*v))][:most + 2])
            good.sort(key=lambda v: rank(v[0], v[1][inner]))
        laser = np.asarray(laser.result(), float)
    if not good:
        raise ValueError(f"no height map from pictures covers {size / 1000:g} km around this place; take a smaller area or the global maps")
    a = _mean(w, q, lat, lon, good, g, inner, most, reach, laser)
    if missed:                                                             # the next call tries again
        return a
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{time.time_ns()}.npz")
    about = {"world": a.world, "lat": a.lat, "lon": a.lon, "spacing": a.spacing, "noise": a.noise, "credit": a.credit, "maps": [dataclasses.asdict(m) for m in a.maps]}
    np.savez_compressed(part, z=a.z.astype("f4"), count=a.count.astype("u1"), about=json.dumps(about))
    part.replace(file)
    return _load(file)


def _load(file):
    with np.load(file) as d:
        about, z, count = json.loads(str(d["about"])), d["z"].astype(float), d["count"].astype(int)
    half = len(z) // 2
    x = np.arange(-half, half + 1) * about["spacing"]
    return AverageMap(**{**about, "maps": tuple(PictureMap(**m) for m in about["maps"])}, x=x, y=x.copy(), z=z, count=count)


def _around(w, lat, lon, cache_dir):
    """The mean of the maps of an area with all these places, of at least 4 x 4 km."""
    a, b = np.radians(np.ravel(lat)), np.radians(np.ravel(lon))
    x, y, z = (np.cos(a) * np.cos(b)).mean(), (np.cos(a) * np.sin(b)).mean(), np.sin(a).mean()
    middle = round(math.degrees(math.atan2(z, math.hypot(x, y))), 4), round(math.degrees(math.atan2(y, x)), 4)
    reach = max(np.abs(v).max() for v in _from_middle(w, *middle, np.ravel(lat), np.ravel(lon)))
    return average_maps(w, *middle, 1000.0 * max(4, math.ceil(2 * reach / 1000 - 0.04)), cache_dir=cache_dir)


def _median(z):
    """The median of maps at every place, of those that have a height there. NaN where none has."""
    z, n = np.sort(z, 0), np.isfinite(z).sum(0)                            # NaN at the end
    return sum(np.take_along_axis(z, k[None], 0)[0] for k in (np.maximum(n - 1, 0) // 2, np.minimum(n // 2, len(z) - 1))) / 2


def _mean(w, q, lat, lon, good, g, inner, most, reach, laser=None):
    step, P = q.spacing, np.stack([v.ravel() for v in (*np.meshgrid(g, g), np.ones((len(g),) * 2))], 1)
    P[:, :2] /= g[-1]

    def plane(z):
        k = np.isfinite(z.ravel())
        return (P @ np.linalg.lstsq(P[k], z.ravel()[k], rcond=None)[0]).reshape(z.shape)

    def level(maps):                                                       # without their own slopes and heights, and the mean of these
        common, planes = None, None
        for _ in range(3 if len(maps) > 1 else 1):
            planes = [plane(z if common is None else z - common) for z in maps]
            common = _median(np.array([z - p for z, p in zip(maps, planes)]))
        return [z - p for z, p in zip(maps, planes)], common, planes

    def places(maps, ref):                                                 # how far each map is to be read further on to fit, NaN if it does not
        moves = np.full((len(maps), 2), np.nan)
        for i, z in enumerate(maps):
            f = planets._fit_shift(ref, z, int(reach / step), 2 * round(1000 / step) + 1, round(400 / step))
            if f is not None and f[2] - f[3] > 0.05 and (f[2] > 0.4 or math.hypot(f[0], f[1]) * step < 250):       # few maps lie further apart
                moves[i] = f[0] * step, f[1] * step
        return moves, np.isfinite(moves[:, 0])
    maps = [z for _, z in good]
    for best in maps[:3]:                                                  # first to the best map, then to the median of all that fit it
        moves, on = places(maps, best)
        if on.sum() > 1 and 2 * on.sum() >= len(maps):
            moves, on = places(maps, level([_moved(z, *(m / step)) for z, m, o in zip(maps, moves, on) if o])[1])
        if on.sum() > 1 and 2 * on.sum() >= len(maps):
            good, maps, moves = [v for v, o in zip(good, on) if o], [v for v, o in zip(maps, on) if o], moves[on]
            break
    else:                                                                  # nothing to see here: as they are
        moves = np.zeros((len(maps), 2))
    moves = moves - np.median(moves, 0)
    flat, common, planes = level([_moved(z, *(m / step)) for z, m in zip(maps, moves)])
    noise = np.array([np.sqrt(np.nanmean((z - common)[inner] ** 2)) for z in flat])
    keep = np.flatnonzero(noise <= 1.6 * np.median(noise))[:most]
    flat, planes = np.array([flat[i] for i in keep]), np.array([planes[i] for i in keep])
    on, base = np.isfinite(flat), planes.mean(0)
    n, share = on.sum(0), np.array([_fading(v) / m for v, m in zip(on, np.maximum(noise[keep], 1e-3))])          # the better a map agrees with the others, the more it counts
    z = np.where(n > 0, (np.nan_to_num(flat) * share).sum(0) / np.maximum(share.sum(0), 1e-9), np.nan)
    rest, z = np.where(on, flat - z, 0.0), planets._filled(z) + base
    if laser is not None and np.isfinite(laser).all():
        z, rest = _long_waves(z, rest, planes - base, laser, step)
    some = (n > 1)[inner]
    error = float(np.sqrt((((rest * on) ** 2).sum(0)[inner][some] / (n[inner][some] - 1) / n[inner][some]).mean())) if some.any() else math.nan
    z = np.where(n > 0, _without_noise(z, rest, n, q.blur / step), np.nan)
    used = tuple(dataclasses.replace(good[i][0], east=float(moves[i][1]), north=float(moves[i][0]), noise=float(noise[i])) for i in keep)
    return AverageMap(w.name.lower(), float(lat), float(lon), step, g[inner[1]], g[inner[0]], z[inner], n[inner], used, error, q.credit)


def _fading(on, cells=20):
    """How much a map counts: 1 in its middle, less and less towards its edge, to leave no step there."""
    s = on.astype(float)
    for axis in (0, 1):
        t = np.cumsum(np.pad(s, [(cells + 1, cells) if a == axis else (0, 0) for a in (0, 1)], "edge"), axis)
        s = (np.take(t, range(2 * cells + 1, t.shape[axis]), axis) - np.take(t, range(t.shape[axis] - 2 * cells - 1), axis)) / (2 * cells + 1)
    return np.where(on, np.clip(2 * s - 1, 1e-3, 1), 0.0)


# How much a single map is bent: squares of its waves (cosine transform) longer than 29, 9.7, 5.8, 4.2, 2.9, 2.1 and 1.5 km, and of its level. Median of eleven
# places, each map against the mean of the others.
_WAVES = np.array([29.2e3, 9.7e3, 5.8e3, 4.2e3, 2.9e3, 2.1e3, 1.5e3])
_BENT = np.array([57.0, 57.0, 128.0, 65.0, 59.0, 41.0, 37.0, 26.0]) ** 2


def _long_waves(z, rest, tilts, laser, step, more=1.5):
    """A mean of maps, its waves longer than 1.5 km taken from the map of the laser altimeter as far as the maps do not agree on them.

    The laser's heights are right to 1 m, but they lie some 100 m apart along its tracks and up to some km between them. Among hills the maps from pictures are better
    also in their long waves. On some plains they are bent by 10 m and more, and there the laser is better. ``rest``: what each map has more than the mean, without its level
    and slopes, and these, ``tilts``. Returns the mean, and the rest without what came from the laser."""
    k, n = len(rest), len(z)
    modes = np.arange(math.ceil(2 * n * step / _WAVES[-1]))
    C = np.cos(np.pi * modes[:, None] * (np.arange(n) + 0.5) / n) * np.where(modes, math.sqrt(2 / n), math.sqrt(1 / n))[:, None]
    wave = 2 * n * step / np.maximum(np.hypot(modes, modes[:, None]), 1e-9)
    band = np.digitize(-wave, -_WAVES)

    def power(a):
        return np.bincount(band.ravel(), (a ** 2).ravel(), len(_BENT)) / np.maximum(np.bincount(band.ravel(), minlength=len(_BENT)), 1)
    off, parts = C @ (z - laser) @ C.T, [C @ r @ C.T for r in rest]
    bent = more * sum(power(r + C @ t @ C.T) for r, t in zip(parts, tilts)) / (k * (k - 1)) if k > 1 else _BENT
    share = np.clip(bent / np.maximum(power(off), 1e-9), 0, 1)[band]
    return z - C.T @ (share * off) @ C, rest - np.array([C.T @ (share * r) @ C for r in parts])


# Noise of one map of the Context Camera in the rings of _without_noise, from wavelengths above 850 m down to 40 m: each map against the mean of the others, at
# eleven places. Only its shape counts.
_NOISE = np.array([2e5, 1.8e5, 1.5e5, 1.0e5, 8.5e4, 5.8e4, 3.6e4, 1.5e4, 4200.0, 1100.0, 360.0, 100.0, 14.0, 2.0, 0.3])


def _without_noise(z, rest, count, blur=0.0, size=64, more=1.5):
    """A mean of maps without what is noise in it (Wiener's filter, in windows of ``size`` cells that overlap by half), and not smeared by ``blur`` cells.

    ``rest``: what each map has more than the mean, 0 where it has nothing, ``count``: number of maps at each place.
    How much of each wavelength is noise follows from it: on a plain nearly everything shorter than a few 100 m,
    among hills hardly anything. For a single map it follows from
    the shortest wavelengths (3 to 8 cells), where hills are smeared away and only noise is left, and from the noise
    of maps that were compared (``_NOISE``). ``more``: the maps share pictures, and their mean is noisier than
    their scatter says."""
    half, (rows, columns), k = size // 2, z.shape, len(rest)
    pad = tuple((half, half + -(m - size) % half) for m in z.shape)
    z, count, rest = np.pad(z, pad, "symmetric"), np.pad(count, pad, "symmetric"), np.pad(rest, ((0, 0), *pad), "symmetric")
    wave = np.sin(np.pi * (np.arange(size) + 0.5) / size)
    window = np.outer(wave, wave)
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None])
    ring, sharper = np.digitize(f, np.geomspace(1.5 / size, 0.5, 14)), np.exp(2 * (np.pi * blur * np.minimum(f, 0.2)) ** 2)
    inside, u = np.maximum(np.bincount(ring.ravel()), 1), np.linspace(-1, 1, size)
    P = np.stack([np.tile(u, size), np.repeat(u, size), np.ones(size * size)], 1)
    fit, out = np.linalg.pinv(P), np.zeros(z.shape)

    def power(t):
        return np.bincount(ring.ravel(), (np.abs(t) ** 2).ravel(), len(inside)) / inside
    for i in range(0, z.shape[0] - size + 1, half):
        for j in range(0, z.shape[1] - size + 1, half):
            at = (slice(i, i + size), slice(j, j + size))
            slope = (P @ (fit @ z[at].ravel())).reshape(size, size)
            parts = rest[(slice(None), *at)].reshape(k, -1)
            parts = (parts - parts @ fit.T @ P.T).reshape(k, size, size)
            wave = np.fft.rfft2((z[at] - slope) * window)
            all_ = np.maximum(power(wave), 1e-12)
            here = (count[at] * window ** 2).sum() / (window ** 2).sum()
            if here > 1.5:
                noise = more * sum(power(t) for t in np.fft.rfft2(parts * window)) / (here * (here - 1))
            else:
                noise = _NOISE * np.exp(np.log(all_ / _NOISE)[8:12].mean())
            share = np.clip(1 - noise / all_, 0, 1)
            out[at] += (np.fft.irfft2(wave * share[ring] * sharper, (size, size)) + slope * window) * window
    return out[half:half + rows, half:half + columns]
