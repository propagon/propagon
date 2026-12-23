"""The Moon and Mars: worlds, height maps, soils, air and dust (8.0).

::

    from propagon import planets as pp

    site = pp.fetch_heights("moon", -89.45, -137.3, 8000, spacing=5)      # 8 km around a place at the south pole
    x, z = pp.fetch_profile("moon", (-89.45, -137.3), azimuth=90, length=10e3)       # heights along a line
    soil = pp.lunar_soil(iron_titanium=8)                                 # layered ground for that place
    w = fw.TerrainWave(x, z, 2.4e9, height=10, ground=soil, radius=pp.MOON.radius)

    pp.MOON.horizon(10) + pp.MOON.horizon(1.5)                            # how far two antennas see each other

Height maps come from NASA missions and are in the public domain; Propagon reads
them from the U.S. Geological Survey's open archive on Amazon S3 and only
downloads the part around the place. :data:`HEIGHT_MAPS` lists them with their
credits.

There is no air on the Moon, and so little on Mars that waves travel straight
and nearly without loss: hills, craters, the short distance to the horizon and
the dry ground decide how far a radio reaches.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .terrain import MapProjection, Terrain, geotiff_info, sample_map

__all__ = ["World", "EARTH", "MOON", "MARS", "HeightMap", "HEIGHT_MAPS", "fetch_heights", "fetch_profile", "travel"]


@dataclasses.dataclass(frozen=True)
class World:
    """A planet or moon. Lengths in m, ``gm`` in m^3/s^2, ``rotation`` in rad/s
    against the stars. ``refractivity``: of the air at the ground in N-units, and
    ``scale_height`` in m over which it falls to 1/e."""

    name: str
    radius: float
    equatorial_radius: float
    gm: float
    j2: float
    rotation: float
    refractivity: float = 0.0
    scale_height: float = 1.0

    @property
    def effective_radius(self) -> float:
        """Radius on which rays are straight lines: the air bends them slightly."""
        return self.radius / (1 - self.radius * self.refractivity * 1e-6 / self.scale_height)

    def horizon(self, height):
        """Distance in m to the horizon of a smooth world, from ``height`` m."""
        h, a = np.asarray(height, float), self.effective_radius
        return np.sqrt(h * (2 * a + h))

    @property
    def day(self) -> float:
        """Length of a turn against the stars, in seconds."""
        return 2 * math.pi / self.rotation


# Moon: GM of the DE440 ephemeris and J2 as quoted in arXiv:2406.16147, radius of the LOLA maps, turn of 27.321661 days.
# Mars: arXiv:2507.21388 (GM, rotation), J2 of Konopliv et al. (2011), radii of NASA's Mars fact sheet; the air is
# 95 % carbon dioxide at 6.1 hPa and 210 K, which gives 3.9 N-units (133.5 K/hPa for carbon dioxide).
EARTH = World("Earth", 6371000.0, 6378137.0, 3.986004418e14, 1.08262668e-3, 7.2921150e-5, 315.0, 7350.0)
MOON = World("Moon", 1737400.0, 1737400.0, 4.902800118e12, 2.033e-4, 2 * math.pi / (27.321661 * 86400))
MARS = World("Mars", 3389500.0, 3396190.0, 4.282837e13, 1.9566e-3, 7.088218e-5, 3.9, 11100.0)
_WORLDS = {"earth": EARTH, "moon": MOON, "mars": MARS}


def _world(world) -> World:
    if isinstance(world, World):
        return world
    try:
        return _WORLDS[str(world).lower()]
    except KeyError:
        raise ValueError(f"unknown world {world!r}; one of {', '.join(_WORLDS)}") from None


def travel(world, start, azimuth, distance):
    """Latitude and longitude after ``distance`` m from ``start (lat, lon)`` along the
    great circle that leaves at ``azimuth`` degrees clockwise from north."""
    la, lo = np.radians(np.asarray(start, float))
    az, d = np.broadcast_arrays(np.radians(np.asarray(azimuth, float)), np.asarray(distance, float) / _world(world).radius)
    lat = np.arcsin(np.clip(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(az), -1, 1))
    lon = lo + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(lat))
    return np.degrees(lat), (np.degrees(lon) + 180) % 360 - 180


@dataclasses.dataclass(frozen=True)
class HeightMap:
    """A public height map: ``spacing`` in m, address of the GeoTIFF, credit line."""

    world: str
    spacing: float
    url: str
    covers: str
    credit: str


_S3 = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
_LOLA, _MOLA = "NASA/GSFC/MIT, Lunar Orbiter Laser Altimeter", "NASA/GSFC, Mars Orbiter Laser Altimeter"
HEIGHT_MAPS = {
    "moon-118m": HeightMap("moon", 118.45, _S3 + "Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif", "the whole Moon", _LOLA),
    "moon-59m": HeightMap("moon", 59.225, _S3 + "LolaKaguya_Topo/Lunar_LRO_LOLAKaguya_DEMmerge_60N60S_512ppd.tif",
                          "60 degrees south to 60 degrees north", _LOLA + " and JAXA, SELENE Terrain Camera"),
    "moon-south-5m": HeightMap("moon", 5.0, _S3 + "Lunar_safed/LMAP/SouthPolar/ldem_87s_5mpp_cog.tif", "south of 87 degrees south", _LOLA),
    "haworth-1m": HeightMap("moon", 1.0, _S3 + "Lunar_Photoclinometry/Haworth-SfS/Lunar_LROnac_Haworth_sfs-dem_1m_v3.tif",
                            "Haworth crater", "NASA/GSFC/Arizona State University, Lunar Reconnaissance Orbiter Camera; USGS"),
    "apollo17-1.5m": HeightMap("moon", 1.5, _S3 + "Apollo17/APOLLO17_DTM_150CM.TIFF", "the Taurus-Littrow valley of Apollo 17",
                               "NASA/GSFC/Arizona State University, Lunar Reconnaissance Orbiter Camera; USGS"),
    "mars-463m": HeightMap("mars", 463.09, _S3 + "Mars_MGS_MOLA_DEM_mosaic_global_463m.tif", "the whole of Mars", _MOLA),
    "gale-1m": HeightMap("mars", 1.0, _S3 + "MSL_Gale_DEM_Mosaic_1m_v3.tif", "Curiosity's part of Gale crater",
                         "NASA/JPL-Caltech/University of Arizona, HiRISE; USGS"),
}
_INFO: dict = {}


def _info(name):
    if name not in _INFO:
        _INFO[name] = geotiff_info(HEIGHT_MAPS[name].url)
    return _INFO[name]


def _choose(world, lat, lon, spacing, source):
    """The map to use: the coarsest that is fine enough, else the finest that covers the places."""
    if source is not None:
        if source not in HEIGHT_MAPS and not str(source).lower().endswith((".tif", ".tiff")):
            raise ValueError(f"unknown height map {source!r}; one of {', '.join(HEIGHT_MAPS)} or the path of a GeoTIFF")
        return source
    names = sorted((n for n, m in HEIGHT_MAPS.items() if m.world == world.name.lower()), key=lambda n: -HEIGHT_MAPS[n].spacing)
    if not names:
        raise ValueError(f"no height maps of {world.name} here; for the Earth use propagon.terrain.fetch_dem")
    fits = []
    for n in names:
        info = _info(n)
        x, y = MapProjection(info).to_map(lat, lon)
        c, r = (x - info["x0"]) / info["dx"], (info["y0"] - y) / info["dy"]
        if c.min() > 3 and r.min() > 3 and c.max() < info["width"] - 3 and r.max() < info["height"] - 3:
            fits.append(n)
    if not fits:
        raise ValueError("no height map covers this place")
    fine = [n for n in fits if spacing is not None and HEIGHT_MAPS[n].spacing <= spacing * 1.001]
    return fine[0] if fine else fits[-1]


def _heights(source, lat, lon, cache_dir):
    from .scene import _default_cache

    if source in HEIGHT_MAPS:
        return sample_map(HEIGHT_MAPS[source].url, lat, lon, _info(source), cache_dir or _default_cache("planets"))
    return sample_map(source, lat, lon, None, cache_dir)


def fetch_profile(world, start, end=None, azimuth: float | None = None, length: float | None = None, spacing: float | None = None,
                  source: str | None = None, cache_dir=None):
    """Heights along a great circle, from ``start (lat, lon)`` to ``end``, or over
    ``length`` m at ``azimuth`` degrees from north.

    Returns ``x`` (distance in m) and ``z`` (height in m above the sphere of the
    map), ready for :class:`~propagon.fullwave.TerrainWave` with ``radius=world.radius``.
    ``spacing``: distance of the points (default: that of the finest map there).
    ``source``: a name of :data:`HEIGHT_MAPS` or the path of a GeoTIFF."""
    w = _world(world)
    if end is not None:
        (a, b), (c, d) = np.radians(np.asarray(start, float)), np.radians(np.asarray(end, float))
        azimuth = math.degrees(math.atan2(math.sin(d - b) * math.cos(c), math.cos(a) * math.sin(c) - math.sin(a) * math.cos(c) * math.cos(d - b)))
        h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
        length = 2 * w.radius * math.asin(min(1.0, math.sqrt(h)))
    if azimuth is None or not length:
        raise ValueError("give the end of the line, or its azimuth and length")
    source = _choose(w, *travel(w, start, azimuth, np.linspace(0, length, 200)), spacing, source)
    step = spacing or (HEIGHT_MAPS[source].spacing if source in HEIGHT_MAPS else geotiff_info(source)["dx"])
    x = np.linspace(0, length, max(int(round(length / step)), 2) + 1)
    return x, _heights(source, *travel(w, start, azimuth, x), cache_dir)


def fetch_heights(world, lat: float, lon: float, size, spacing: float | None = None, source: str | None = None, cache_dir=None,
                  material: str = "regolith", flat: bool = True) -> Terrain:
    """Terrain of ``size`` m (one number, or width and height) around a place.

    ``x`` points east and ``y`` north at the place, in m; ``z`` is relative to the
    ground there. ``flat=True`` gives ``z`` in the flat frame of a scene, where the
    ground falls away with the curve of the planet, so that straight rays are right.
    ``flat=False`` gives heights above the level surface and sets ``terrain.radius``."""
    w = _world(world)
    wide, high = (size, size) if np.ndim(size) == 0 else size
    X, Y = np.meshgrid(np.array([-1, 1]) * wide / 2, np.array([-1, 1]) * high / 2)
    azimuth, reach = np.degrees(np.arctan2(X, Y)), np.hypot(X, Y)
    source = _choose(w, *travel(w, (lat, lon), azimuth, reach), spacing, source)
    step = spacing or (HEIGHT_MAPS[source].spacing if source in HEIGHT_MAPS else geotiff_info(source)["dx"])
    x, y = (np.arange(-int(q / 2 / step), int(q / 2 / step) + 1) * step for q in (wide, high))
    X, Y = np.meshgrid(x, y)
    d = np.hypot(X, Y)
    ground = 2 * w.radius * np.arcsin(np.minimum(d / (2 * w.radius), 1)) if not flat else w.radius * np.arcsin(np.minimum(d / w.radius, 1))
    z = _heights(source, *travel(w, (lat, lon), np.degrees(np.arctan2(X, Y)), ground), cache_dir)
    z0 = float(z[len(y) // 2, len(x) // 2])
    if flat:
        z = (w.radius + z) * np.cos(ground / w.radius) - (w.radius + z0)
    else:
        z = z - z0
    credit = HEIGHT_MAPS[source].credit if source in HEIGHT_MAPS else str(source)
    return Terrain(x, y, z, origin=(lat, lon), material=material, elevation_at_origin=z0, source=credit,
                   radius=None if flat else w.effective_radius + z0)
