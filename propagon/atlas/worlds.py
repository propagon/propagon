"""Radio channels of real places on the Moon and Mars, one file per place.

::

    from propagon import atlas
    from propagon.orbit import lunar_relays

    atlas.search(world="moon")                                # the places of the library
    sc = atlas.load("moon-apollo17")                          # downloads once
    p = sc.paths("base", "grid", 2.6e9)                       # from the mast in the middle to 1,680 places around it
    p = sc.paths("base", "rover", 2.6e9, tx_index=1)          # a drive of 400 m, every metre, with its Doppler shifts

    sky = atlas.Sky.open("moon-apollo17")                     # the same file: relay satellites in any direction
    f = sky.fly(lunar_relays(["LCRNS"]), 2.25e9, times=range(0, 86400, 60), min_elevation_deg=5)

A file is a Propagon scenario file (:mod:`propagon.atlas.format`) with real heights of the ground within 10 km, and

* ``"base"``: three masts of 10 m, in the middle and on high ground within 1.5 km;
* ``"grid"``: antennas 1.5 m above the ground (an astronaut, a rover), every 100 m over 4 km x 4 km;
* ``"rover"``: a drive over gentle ground, one place every metre;
* ``"sky"`` and ``"street"``: satellites in 169 directions and 100 antennas on the ground, read by :class:`~propagon.atlas.Sky`,
  with the skyline of each antenna up to 150 km (Moon) or 200 km (Mars) away.

There are no houses. The wave equation on the slice of ground below each link gives the wave over hills and craters
(:mod:`propagon.fullwave.landscape`), and :mod:`propagon.fullwave.slopes` the echoes of the slopes. The air of Mars is left out: it takes
less than 0.1 dB from these links on a clear day (:func:`propagon.planets.mars_zenith_loss_db`).

``meta["map_spacing_m"]`` says how fine the heights are: 5 m or finer from laser and stereo maps, or 59 to 200 m where nothing finer is public.
Ground from a coarse map is too smooth. ``meta["fine"]`` is True for the first kind.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from importlib import resources

import numpy as np

from .format import DeviceSet, Scenario, flatten_paths, merge_flat, prune_paths, trace_scenario, unflatten_paths
from .sky import SKYLINE, sky_directions, sky_satellites

__all__ = ["GROUND_CARRIERS", "RELAY_CARRIERS", "world_places", "site_terrain", "site_devices", "site_skyline", "world_scenario"]

#: Links on the ground: bands of the frequency plan for the Moon (435-450, 2503.5-2655 and 5150-5835 MHz); the same are used for Mars, to compare.
GROUND_CARRIERS = (0.44e9, 2.6e9, 5.8e9)
#: Links with satellites: UHF and S band, and the Ka band of lunar relays; for Mars UHF, and X and Ka band to the Earth.
RELAY_CARRIERS = {"moon": (0.44e9, 2.25e9, 27.25e9), "mars": (0.44e9, 8.42e9, 32e9)}
RELAY_ELEVATIONS = (2.0, 4.0, 7.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 75.0)
FINE_HALF, FAR_HALF, FINE_STEP, FAR_STEP = 2200.0, 10_000.0, 5.0, 100.0
MAST, HAND = 10.0, 1.5
ECHOES = 12
DEEPEST = 30.0          # dB: waves from a satellite that lose more than this at a single sharp edge on the terrain are left out; echoes are 15 dB or more above them


def world_places() -> dict:
    """The places of the library by name: ``world``, ``title``, ``lat``, ``lon``, ``map`` (the address or name of the fine height map), ``what``."""
    return json.loads(resources.files("propagon.atlas").joinpath("data/world_sites.json").read_text(encoding="utf-8"))["places"]


def _axis(fine, far, step, widest, growth=1.04):
    """Points every ``step`` m up to ``fine``, then further and further apart up to ``far``."""
    x = list(np.arange(0.0, fine + step / 2, step))
    d = step
    while x[-1] < far:
        d = min(d * growth, widest)
        x.append(x[-1] + d)
    x = np.array(x)
    return np.r_[-x[:0:-1], x]


def site_terrain(world, lat: float, lon: float, source: str | None = None, *, fine: float = FINE_HALF, far: float = FAR_HALF, step: float = FINE_STEP,
                 blend: float = 400.0, at=None, cache_dir=None):
    """Heights around a place from a fine map in the middle and a coarse one around it, as one :class:`~propagon.terrain.Terrain`.

    The points are ``step`` m apart up to ``fine`` m from the middle and up to 100 m apart at ``far``. ``source``: the fine map, a name of
    :data:`propagon.planets.HEIGHT_MAPS` or the address of a GeoTIFF; without, only the coarse map is used. The coarse map is moved up or down by the median
    difference, and what is left of the step at the edge of the fine map fades out over ``blend`` m. ``at``: latitude and longitude of the middle on the fine map, where
    that map lies beside its true place. Where the 200 m map of Mars has hills that do not exist, the laser map with 463 m takes its place. Returns the terrain and which of its points lie wholly on the
    fine map (all, without one)."""
    from .. import planets as pp
    from ..terrain import Terrain
    w = pp._world(world)
    moon = w is pp.MOON
    base = "mars-200m" if not moon else "moon-59m" if abs(lat) < 59 else "moon-118m"
    x = _axis(fine, far, step, FAR_STEP)
    X, Y = np.meshgrid(x, x)
    ground = w.radius * np.arcsin(np.hypot(X, Y) / w.radius)
    la, lo = pp.travel(w, (lat, lon), np.degrees(np.arctan2(X, Y)), ground)
    if not moon and pp._wrong(base, la, lo).any():
        base = "mars-463m"
    z = pp._heights(base, la, lo, cache_dir)
    if moon and la.min() < -87:                                                  # next to the pole a finer map of the same laser altimeter
        polar = pp._heights("moon-south-5m", la, lo, cache_dir, 20.0, inside=True)
        z = np.where(np.isfinite(polar), polar, z)
    on, shift, credit = np.ones(z.shape, bool), 0.0, [pp.HEIGHT_MAPS[base].credit]
    if source is not None:
        from scipy.spatial import cKDTree
        f = pp._heights(source, *((la, lo) if at is None else pp.travel(w, tuple(at), np.degrees(np.arctan2(X, Y)), ground)), cache_dir, step, inside=True)
        ok = np.isfinite(f)
        if not ok[len(x) // 2, len(x) // 2]:
            raise ValueError("the fine map has no height in the middle")
        shift = float(np.median((f - z)[ok]))
        z = z + shift
        if not ok.all():                                                         # the fine map in the evenly spaced part, and the step at its edge fades out beyond it
            ok &= np.maximum(np.abs(X), np.abs(Y)) <= fine + 1e-6
            inside = ok.copy()
            inside[1:-1, 1:-1] = ok[1:-1, 1:-1] & ok[:-2, 1:-1] & ok[2:, 1:-1] & ok[1:-1, :-2] & ok[1:-1, 2:]
            rim = ok & ~inside
            near, k = cKDTree(np.c_[X[rim], Y[rim]]).query(np.c_[X[~ok], Y[~ok]], distance_upper_bound=blend)
            t = np.clip(1 - near / blend, 0, 1)
            z[~ok] += np.append((f - z)[rim], 0.0)[k] * t * t * (3 - 2 * t)
        z = np.where(ok, f, z)
        on = ok
        known = pp.HEIGHT_MAPS.get(source)
        credit.insert(0, known.credit if known else _credit(source))
    z0 = float(z[len(x) // 2, len(x) // 2])
    z = (w.radius + z) * np.cos(ground / w.radius) - (w.radius + z0)
    t = Terrain(x, x, z, origin=(lat, lon), material=pp.regolith(w).name, elevation_at_origin=z0, source="; ".join(credit), curve=w.radius + z0)
    t.info = dict(coarse=base, fine=source, shift_m=round(shift, 2), fine_share=round(float(on[np.ix_(np.abs(x) <= 2000, np.abs(x) <= 2000)].mean()), 4))
    return t, on


def _credit(url: str) -> str:
    if "hirise" in url:
        return f"NASA/JPL-Caltech/University of Arizona, HiRISE terrain model {url.split('/')[-1].split('.')[0]}; USGS Astrogeology (CC0)"
    if "/ctx/" in url:
        return f"NASA/JPL-Caltech/MSSS, Context Camera terrain model {url.split('/')[-1].split('.')[0].removesuffix('_dtm')}; USGS Astrogeology (CC0)"
    if "barker" in url:
        return f"NASA/GSFC, Lunar Orbiter Laser Altimeter, map {url.split('/')[-1].split('.')[0]} of Barker et al.; USGS Astrogeology (CC0)"
    return str(url)


def _slopes(t):
    gy, gx = np.gradient(t.z, t.y, t.x)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def site_devices(t, on, world="moon", *, spacing: float = 100.0, half: float = 2000.0, drive: int = 400, n_users: int = 100, seed: int = 0) -> dict:
    """The masts, the grid, the drive and the antennas under the sky (see the module notes) on a terrain of :func:`site_terrain`."""
    X, Y = np.meshgrid(t.x, t.y)
    slope = _slopes(t)
    good = on & (np.maximum(np.abs(X), np.abs(Y)) <= half) & (slope < 15)
    at = [(0.0, 0.0)]
    for away in (500.0, 800.0):                                                   # the highest gentle ground, at some distance from the masts before
        ok = good & (np.hypot(X, Y) <= 1500) & np.all([np.hypot(X - a, Y - b) >= away for a, b in at], 0)
        if ok.any():
            i = np.argmax(np.where(ok, t.z, -np.inf))
            at.append((float(X.flat[i]), float(Y.flat[i])))
    at = np.array(at)
    masts = DeviceSet("base", np.c_[at, t.height(at[:, 0], at[:, 1]) + MAST], "bs", info=dict(height=MAST))

    def fine_at(x, y):
        i, j = (np.clip(np.searchsorted(g, q) - 1, 0, len(g) - 2) for g, q in ((t.y, y), (t.x, x)))
        return on[i, j] & on[i + 1, j] & on[i, j + 1] & on[i + 1, j + 1]
    g = np.arange(-int(half / spacing), int(half / spacing) + 1) * spacing
    gx, gy = (q.ravel() for q in np.meshgrid(g, g))
    free = fine_at(gx, gy) & np.all([np.hypot(gx - a, gy - b) > 5 for a, b in at], 0)
    grid = DeviceSet("grid", np.c_[gx, gy, t.height(gx, gy) + HAND][free], "grid", grid=dict(x=g.tolist(), y=g.tolist(), z=HAND, shape=[len(g), len(g)], index=np.flatnonzero(free)),
                     info=dict(height=HAND, spacing=spacing))
    best = None                                                                   # the gentlest of 72 straight drives that start 50 m from the mast
    r = 50.0 + np.arange(drive)
    for a in np.arange(72) * math.pi / 36:
        x, y = r * math.cos(a), r * math.sin(a)
        if fine_at(x, y).all():
            steep = float(np.max(np.abs(np.gradient(t.height(x, y, smooth=True), r))))
            if best is None or steep < best[0]:
                best = steep, a, x, y
    sets = dict(base=masts, grid=grid)
    if best is not None:
        steep, a, x, y = best
        speed = 2.5 if str(world) == "moon" else 0.04                              # m/s: about 9 km/h as the Apollo rover, and a Mars rover of today
        h = t.height(x, y, smooth=True)
        v = np.stack([np.full(drive, math.cos(a)), np.full(drive, math.sin(a)), np.gradient(h, r)], 1)
        v *= speed / np.linalg.norm(v, axis=1)[:, None]
        s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(h)))] / speed
        sets["rover"] = DeviceSet("rover", np.c_[x, y, t.height(x, y) + HAND], "route", velocities=v, times=s,
                                  info=dict(height=HAND, speed=speed, steepest_deg=round(math.degrees(math.atan(steep)), 1)))
    who = np.sort(np.random.default_rng(seed).choice(len(grid), min(n_users, len(grid)), replace=False))
    sets["street"] = DeviceSet("street", grid.positions[who], "ue", info=dict(height=HAND, grid_rows=who.tolist()))
    return sets


def site_skyline(world, t, eyes, n_azimuth: int = 360, reach: float | None = None, cache_dir=None, towards=None):
    """Elevation in degrees of the highest ground, ``(eyes, n_azimuth)``, counter-clockwise from east: the terrain itself, and the coarse map of
    the world beyond it, as far as a mountain of 6 km sticks out. Places without a hill have the (negative) angle of the horizon.

    ``towards``: azimuths and elevations of satellites in degrees. Then also ``(eyes, satellites)``: how far the ground beyond the terrain stands in their way,
    as the parameter of a sharp edge times the square root of the wavelength in m."""
    from .. import planets as pp
    from ..fullwave.slopes import HillEchoes, _horizon
    w = pp._world(world)
    lat, lon = t.origin
    edge, reach = float(min(t.x[-1], t.y[-1])), reach or math.sqrt(2 * w.radius * 6000.0)
    r = [edge]
    while r[-1] < reach:
        r.append(r[-1] * 1.01)
    a = np.arange(1440) * 2 * math.pi / 1440
    R, A = np.meshgrid(np.array(r), a)
    la, lo = pp.travel(w, (lat, lon), 90 - np.degrees(A), R)
    z = np.full(la.shape, np.nan)
    for lo_r in 2.0 ** np.arange(0, 12) * edge:                                   # ring by ring, each from maps as fine as its points
        k = np.flatnonzero((r >= lo_r * (1 - 1e-9)) & (np.array(r) < 2 * lo_r * (1 - 1e-9)))
        step = max(100.0, 0.01 * lo_r)
        for q in pp._by_fit(w, step) if len(k) else ():
            left = np.isnan(z[:, k])
            if left.any():
                part = z[:, k]
                part[left] = pp._heights(q, la[:, k][left], lo[:, k][left], cache_dir, step, inside=True, given=False)
                z[:, k] = part
    z = np.where(np.isnan(z), np.nanmin(z), z)
    if t.info["coarse"] and t.info["fine"]:
        z = z + t.info["shift_m"]
    far = (w.radius + z)[..., None] * np.stack([np.sin(R / w.radius) * np.cos(A), np.sin(R / w.radius) * np.sin(A), np.cos(R / w.radius)], -1)
    far = far.reshape(-1, 3) - np.array([0, 0, t.curve])
    H = HillEchoes(t)
    out = np.empty((len(eyes), n_azimuth))
    if towards is not None:
        az, el = (np.asarray(v, float) for v in towards)
        edge_of = np.full((len(eyes), len(az)), -np.inf)
    for i, e in enumerate(np.atleast_2d(eyes)):
        near = _horizon(*H.map, *(float(v) for v in e), H.radii, 4 * n_azimuth)[:, -1]
        top = np.maximum.reduce([near[(np.arange(n_azimuth) * 4 + q) % (4 * n_azimuth)] for q in (-1, 0, 1)])      # the highest within a quarter of a degree
        d = far - e
        flat = np.hypot(d[:, 0], d[:, 1])
        k = np.rint(np.degrees(np.arctan2(d[:, 1], d[:, 0])) * n_azimuth / 360).astype(int) % n_azimuth
        rise = np.full(n_azimuth, -np.inf)
        np.maximum.at(rise, k, d[:, 2] / flat)
        out[i] = np.degrees(np.arctan(np.maximum(top, rise)))
        for j in range(len(az)) if towards is not None else ():
            q = np.flatnonzero(k == int(round(az[j] * n_azimuth / 360)) % n_azimuth)
            edge_of[i, j] = np.max((np.arctan(d[q, 2] / flat[q]) - math.radians(el[j])) * np.sqrt(2 * flat[q]), initial=-np.inf)
    return out.astype(np.float32) if towards is None else (out.astype(np.float32), edge_of)


def _past_far_hills(flat, line, edge_of, sats, fc):
    """Flat path arrays of the sky with the loss of the ground beyond the terrain: where the skyline hides the satellite, the direct waves lose what a single sharp
    edge there takes (ITU-R P.526), and none of them counts as line of sight. The echoes keep their power."""
    from ..fullwave.landscape import KIND_TERRAIN
    from ..geometry import SPEED_OF_LIGHT
    from ..raytrace import KIND_LOS, KIND_SCATTERING
    az, el = (np.asarray(sats.info[k], float) for k in ("azimuth", "elevation"))
    hidden = (el[None] <= line[:, np.round(az * line.shape[1] / 360).astype(int) % line.shape[1]]).T.ravel()                    # (directions, users)
    v = np.maximum(edge_of.T.ravel() / math.sqrt(SPEED_OF_LIGHT / fc), -0.78) - 0.1
    loss = np.where(hidden, np.maximum(6.9 + 20 * np.log10(np.sqrt(v * v + 1) + v), 0.0), 0.0)
    n = np.diff(flat["offsets"])
    link = np.repeat(np.arange(len(n)), n)
    wave = hidden[link] & (flat["kind"] != KIND_SCATTERING)
    out = {k: q.copy() for k, q in flat.items()}
    out["a"] *= np.where(wave, 10 ** (-loss[link] / 20), 1.0)[:, None, None].astype(np.float32)
    out["kind"][wave & (flat["kind"] == KIND_LOS)] = KIND_TERRAIN
    return out


def _strongest(flat, sats, users, fc, max_paths, threshold_db):
    """Flat path arrays with the paths of each link that :func:`~propagon.atlas.format.prune_paths` keeps; the echoes left out give their power to those that stay."""
    return merge_flat([flatten_paths([prune_paths(unflatten_paths(flat, sats.positions[t], users.positions, fc, t), max_paths, threshold_db, keep_scattered_power=True)])
                       for t in range(len(sats))])


def world_scenario(name: str, world=None, lat: float | None = None, lon: float | None = None, source: str | None = None, *, map_spacing_m: float | None = None, map_at=None, ground_carriers=GROUND_CARRIERS, relay_carriers=None,
                   elevations=RELAY_ELEVATIONS, n_azimuth: int = 20, echoes: int = ECHOES, max_paths: int = 14, threshold_db: float = 30.0, meta=None, terrain=None,
                   devices: dict | None = None, tracer: dict | None = None, cache_dir=None, seed: int = 0, progress=None, out=None) -> Scenario:
    """Compute the channels of a place on the Moon or Mars (see the module notes) and return them as a :class:`~propagon.atlas.Scenario`.

    A ``name`` of :func:`world_places` is enough for the places of the library; else give ``world`` (``"moon"`` or ``"mars"``), ``lat``, ``lon`` in degrees (east positive),
    and ``map_spacing_m``, how fine ``source`` is (default 5 m).
    ``source``, ``map_at``: the fine height map and the place on it, as ``source`` and ``at`` of :func:`site_terrain`; ``terrain``: ``(terrain, mask)`` of your own instead; ``devices``: other settings of
    :func:`site_devices`. ``echoes``: paths per link for the echoes of the slopes. Each link keeps its paths within ``threshold_db`` of the strongest one, and the
    echoes left out give their power to those that stay."""
    from .. import planets as pp
    from ..raytrace import RayTracer
    from ..scene import Scene
    t0 = time.time()
    if world is None:
        if name not in world_places():
            raise KeyError(f"no place {name!r} in world_places(); give world, lat and lon")
        p = world_places()[name]
        world, lat, lon, source, map_spacing_m = (p[k] for k in ("world", "lat", "lon", "map", "map_spacing_m"))
        map_at = p.get("map_at")
        meta = dict(dict(title=p["title"], what=p["what"]), **(meta or {}))
    w = pp._world(world)
    kind = w.name.lower()
    t, on = terrain or site_terrain(w, lat, lon, source, at=map_at, cache_dir=cache_dir)
    sets = site_devices(t, on, kind, seed=seed, **(devices or {}))
    scene = Scene(origin=(lat, lon))
    t.add_to(scene, mesh=False)
    relay_carriers = RELAY_CARRIERS[kind] if relay_carriers is None else relay_carriers
    spacing = float(pp.HEIGHT_MAPS[t.info["coarse"]].spacing if source is None else map_spacing_m or FINE_STEP)
    m = dict(meta or {}, kind="world", world=kind, origin=[lat, lon], attribution=t.source.split("; "), fine=spacing <= FINE_STEP, map=t.info, map_spacing_m=spacing,
             setup=dict(kind="world", lat=lat, lon=lon, source=source, **({} if map_at is None else dict(map_at=[float(v) for v in map_at])), ground_carriers=[float(f) for f in ground_carriers], relay_carriers=[float(f) for f in relay_carriers],
                        elevations=[float(e) for e in elevations], n_azimuth=n_azimuth, echoes=echoes, deepest_db=DEEPEST, max_paths=max_paths, threshold_db=threshold_db, seed=seed))
    waves = dict(dict(split=True, echoes=echoes, deepest=DEEPEST), **(tracer or {}))
    rt = RayTracer(scene, terrain_waves=waves, seed=seed, scattering_xpd=0.0)
    ground = {k: sets[k] for k in ("grid", "rover") if k in sets}
    kw = dict(max_paths=max_paths, threshold_db=threshold_db, progress=progress)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extrapolated.*")
        sc = trace_scenario(name, scene, {"base": sets["base"]}, dict(ground, base=sets["base"]), ground_carriers, tracer=rt, meta=m, **kw)
        sats = sky_satellites(*sky_directions(elevations, n_azimuth))
        sky = trace_scenario(name, scene, {"sky": sats}, {"street": sets["street"]}, relay_carriers, tracer=rt, progress=progress)
    sc.add_transmitters("sky", sats)
    sc.add_receivers("street", sets["street"])
    line, edge_of = site_skyline(w, t, sets["street"].positions, cache_dir=cache_dir, towards=(sats.info["azimuth"], sats.info["elevation"]))
    for l in sky.links:
        flat = _past_far_hills(sky.link_arrays(l["tx_set"], l["rx_set"], l["fc"]), line, edge_of, sats, l["fc"])                  # first the far hills, then
        sc.add_flat(l["tx_set"], l["rx_set"], l["fc"], _strongest(flat, sats, sets["street"], l["fc"], max_paths, threshold_db))   # the strongest paths of what is left
    sc._arrays[SKYLINE] = line
    sc.meta["trace_seconds"] = round(time.time() - t0, 1)
    if out:
        sc.save(out)
    return sc
