"""Compares ray traces of central London with Ofcom's measurements of 2017 at six frequencies, nothing adjusted to them.

    python tools/check_city.py OFCOM_DIR LIDAR_DIR --json docs/city-measurements.json              # adds to the file
    python tools/check_city.py OFCOM_DIR LIDAR_DIR --town --json docs/city-measurements.json       # each trace also with trees, several bounces and roof waves
    python tools/check_city.py OFCOM_DIR LIDAR_DIR --town --places 600 --position=-20,-84 --position=-28,-76 --json docs/city-measurements.json

``OFCOM_DIR`` holds ``london449.csv``, ``915``, ``1802``, ``2695``, ``3602`` and ``5850`` of "UK radiowave propagation
measurement data for frequencies below 6 GHz" (Ofcom). ``LIDAR_DIR`` holds the GeoTIFFs ``DSM_*.tif`` (surface) and ``DTM_*.tif``
(ground) of the Environment Agency's time-stamped LIDAR tiles of 2015 at 1 m, squares TQ28se and TQ38sw, from
https://environment.data.gov.uk/survey (Open Government Licence). Neither is passed on here: only the errors are stored.
Needs numba, rasterio, pyproj, matplotlib and pandas. Each of the four traces takes some 3 minutes with 4 cores.

What is compared: the mean path loss at places (positions rounded to 0.0001 degrees) 30 to 1,000 m from the transmitter,
whose antenna was 25 m above the ground, with the settings of the city libraries. The elevation pattern of the transmitter is that
of a uniform line with the gain of the document. The radiated powers are those of its Table 3: the headers of the files repeat the
link budget of another town. At 1802 MHz the transmitter was off for a while: values more than 25 dB below the 2695 MHz
value of the same place are left out. ``error`` is the predicted minus the measured signal, positive when it is predicted too strong.

Two scenes. "city library": the map and the building heights that the city libraries use, thus the town of today. "London of 2015": the
town as a laser survey saw it on 6 February 2015, two years before the measurements. Blocks next to the transmitter were torn
down after the measurements to make room for a new railway station, and today's map lacks them. Every building gets its height of 2015,
those that did not stand yet are left out, and what the map lacks is added from the survey.

Two positions of the transmitter. The files put it at 51.5305, -0.13399 ("stated"). The survey has a building 24 m high there, but the
van had a mast of 17 m and "was parked on a raised structure". "station deck" puts it on the deck of Euston station, 8 m above the
street, at the spot that ``tools/find_city_transmitter.py`` finds from the pattern of the measured losses over the town, without this
ray tracer. Other spots can be given in metres, as in the last line above. They are traced in the town of 2015 alone, to show how much the
errors depend on the spot.

``--town`` traces everything a second time with ``atlas.TOWN_TRACER`` and the open map of tree heights: trees, paths that scatter
after other bounces, and waves over several roofs. This takes some 40 minutes more. These three were built after the first comparison
had shown what was missing. Which of the candidates to build was decided with 1,200 of the places, drawn at random. Nothing in them has a
value taken from the measurements. The errors of the places that had no part in this are given apart ("not used for the choice", for
the station deck and the town of 2015).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from propagon.atlas import city
from propagon.atlas.heights import LIBRARY_HEIGHTS
from propagon.raytrace import RayTracer
from propagon.scenarios import get_scenario
from propagon.terrain import fetch_tree_heights
from propagon.uncertainty import ModelError
from propagon.wideband import _Memo

LAT, LON, HEIGHT, HALF = 51.5305, -0.13399, 25.0, 1150
EIRP = {449.425: 40.3, 915.95: 47.3, 1802.5: 48.0, 2695.0: 47.6, 3602.5: 70.0, 5850.0: 92.5}       # dBm, Table 3
GAIN = {449.425: 5.4, 915.95: 6.1, 1802.5: 8.0, 2695.0: 9.0, 3602.5: 9.0, 5850.0: 11.0}              # dBi, Annex 1
NOISE = {449.425: -122, 915.95: -124, 1802.5: -124, 2695.0: -120, 3602.5: -109, 5850.0: -91}         # dBm
M_LAT, M_LON = 111_320.0, 111_320.0 * np.cos(np.radians(LAT))
DECK = (-20.0, -84.0)                 # metres east and north of the stated position, from tools/find_city_transmitter.py
DRAWN_AROUND = (-63.0, -14.0)         # where we first thought that the van stood, when the places for the choice of the methods were drawn
START = np.array([(-180, 37), (-139, 15), (-99, 0), (-60, -20), (-40, -50.0)])      # the ramp to the deck and the yard on it, where the drives start


def measured(folder):
    """Mean path loss per place and frequency."""
    out = []
    for f, p in EIRP.items():
        file = Path(folder) / f"london{int(f)}.csv"
        skip = 1 + next(i for i, line in enumerate(file.read_text("latin-1").splitlines()) if line.startswith("Date"))
        t = pd.read_csv(file, skiprows=skip, header=None, usecols=[2, 3, 4], names=["d", "t", "lat", "lon", "p"], encoding="latin-1")
        t = t.apply(pd.to_numeric, errors="coerce").dropna()
        g = t.assign(lat=t.lat.round(4), lon=t.lon.round(4), low=t.p < NOISE[f] + 6).groupby(["lat", "lon"]).agg(p=("p", "mean"), low=("low", "max"))
        out.append(g[~g.low].assign(f=f, loss=p - g.p).reset_index())
    g = pd.concat(out)
    ref = g[g.f == 2695.0].set_index(["lat", "lon"]).loss.reindex(pd.MultiIndex.from_frame(g[["lat", "lon"]])).to_numpy()
    g = g[~((g.f == 1802.5) & (g.loss - ref > 25))]
    return g.assign(x=(g.lon - LON) * M_LON, y=(g.lat - LAT) * M_LAT)


def laser(folder):
    """Surface and ground heights (m) of the survey on a 1 m grid around the transmitter."""
    import pyproj
    import rasterio
    a = np.arange(-HALF, HALF + 1.0)
    x, y = np.meshgrid(a, a)
    e, n = pyproj.Transformer.from_crs(4326, 27700, always_xy=True).transform(LON + x / M_LON, LAT + y / M_LAT)
    out = []
    for kind in ("DSM", "DTM"):
        grid = np.full(x.shape, np.nan)
        for file in sorted(Path(folder).rglob(f"{kind}_*.tif")):
            with rasterio.open(file) as s:
                r, c = (np.floor(v).astype(int) for v in ((s.bounds.top - n) / s.res[0], (e - s.bounds.left) / s.res[1]))
                m = (r >= 0) & (r < s.height) & (c >= 0) & (c < s.width)
                if not m.any():
                    continue
                r0, c0 = r[m].min(), c[m].min()
                grid[m] = s.read(1, window=((r0, r[m].max() + 1), (c0, c[m].max() + 1)))[r[m] - r0, c[m] - c0]
        out.append(np.where(grid < -100, np.nan, grid))
    return out


def footprints(scene):
    """The cells of the 1 m grid inside each building: ``(building, rows, columns)``."""
    from matplotlib.path import Path as Outline
    a = np.arange(-HALF, HALF + 1)
    for i, b in enumerate(scene.buildings):
        lo = np.clip(np.floor(b.footprint.min(0)).astype(int) + HALF, 0, 2 * HALF)
        hi = np.clip(np.ceil(b.footprint.max(0)).astype(int) + HALF + 1, 0, 2 * HALF + 1)
        x, y = np.meshgrid(a[lo[0]:hi[0]], a[lo[1]:hi[1]])
        if x.size:
            r, c = np.nonzero(Outline(b.footprint).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape))
            yield i, r + lo[1], c + lo[0]


def lacking(scene, height):
    """What the survey has and the map lacks, flat and more than 3 m high, in parts of similar height: ``(outline, height)``."""
    import shapely
    from affine import Affine
    from rasterio import features
    from scipy import ndimage
    free, out, grid = np.zeros(height.shape, bool), [], Affine.translation(-HALF - 0.5, -HALF - 0.5)
    free[60:-60, 60:-60] = True                                    # the map ends 1,100 m from the transmitter
    for _, r, c in footprints(scene):
        free[r, c] = False
    h = np.nan_to_num(height)
    smooth = ndimage.median_filter(h, 5)
    roof = ndimage.uniform_filter((np.abs(h - smooth) < 0.5).astype(float), 5) > 0.6      # not the crown of a tree
    solid = ndimage.binary_opening((smooth > 3) & roof & ndimage.binary_erosion(free, iterations=2), iterations=2)
    part, keep = np.where(solid, np.ceil(smooth / 4), 0).astype(np.int32), np.zeros(h.shape, bool)
    for v in range(1, part.max() + 1):
        lab, n = ndimage.label(part == v)
        keep |= (ndimage.sum(part == v, lab, range(n + 1)) >= 50)[lab] & (lab > 0)
    lab, n = ndimage.label(solid)
    part = part[tuple(ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True))]      # small parts join the next one
    part[~np.isin(lab, np.setdiff1d(lab[keep], 0))] = 0
    for shape, _ in features.shapes(part, mask=part > 0, transform=grid):
        p = shapely.geometry.shape(shape)
        q = p.simplify(1.5)
        if q.area >= 30:
            inside = features.rasterize([p], h.shape, transform=grid).astype(bool)
            out.append((np.array(q.exterior.coords)[:-1], float(np.median(smooth[inside]))))
    return out


def as_surveyed(scene, height):
    """Gives the scene the heights of the survey, and what the map lacks. Returns the heights; below 2 m nothing stood there."""
    new = {i: float(np.nanmedian(height[r, c])) for i, r, c in footprints(scene) if len(r) and np.isfinite(height[r, c]).any()}
    more = lacking(scene, height)
    scene.set_building_heights({i: v if v >= 2 else 0.1 for i, v in new.items()})
    for outline, h in more:
        scene.add_building(outline, height=h, base=min(scene.floor(*p) for p in outline), name="survey")
    return new


def cell(xy):
    return xy[..., 1].round().astype(int) + HALF, xy[..., 0].round().astype(int) + HALF


def in_view(surface, ground, tx, places, up):
    """True where nothing of the laser survey, trees included, stands in the direct line, and where the highest thing in the way is."""
    top, s = ground[cell(tx)] + HEIGHT, np.linspace(0, 1, 2200)
    clear, where = np.zeros(len(places), bool), np.zeros((len(places), 2))
    for i, p in enumerate(places):
        q = tx + (p - tx) * s[:, None]
        over = surface[cell(q)] - (top + (ground[cell(p)] + up[i] - top) * s)
        over[np.hypot(*(p - tx)) * (1 - s) <= 1.5] = -1                          # the car itself
        clear[i], where[i] = over.max() <= 0.3, q[over.argmax()]
    return clear, where


def near_a_tree(xy, least=3.0, reach=4.0):
    """True where the open map of tree heights has a tree of at least 3 m within 4 m."""
    d = np.arange(-reach, reach + 1, 2.0)
    x, y = (xy[:, k, None, None] + np.meshgrid(d, d)[k] for k in (0, 1))
    return fetch_tree_heights(LAT + y / M_LAT, LON + x / M_LON).max((1, 2)) >= least


def roof_edges(scene, tx, rx):
    """How many roof edges a string pulled tight over the scene from the transmitter to each receiver bends around."""
    top = np.full((2 * HALF + 1,) * 2, -np.inf)
    for i, r, c in footprints(scene):
        top[r, c] = np.maximum(top[r, c], scene.buildings[i].top)
    out = np.zeros(len(rx), int)
    for n, p in enumerate(rx):
        far = np.hypot(*(p - tx)[:2])
        s = np.linspace(0, 1, max(int(far), 3) + 1)
        x, z = far * s, top[cell(tx[:2] + (p - tx)[:2] * s[:, None])]
        z[0], z[-1] = tx[2], p[2]
        hull = []
        for k in np.flatnonzero(np.isfinite(z)):
            while len(hull) > 1 and (z[hull[-1]] - z[hull[-2]]) * (x[k] - x[hull[-2]]) <= (z[k] - z[hull[-2]]) * (x[hull[-1]] - x[hull[-2]]):
                hull.pop()
            hull.append(k)
        out[n] = len(hull) - 2
    return out


def places_on_the_road(scene, xy, highest=10.0):
    """Receivers 1.5 m above the ground, or on top of the bridges and ramps of the survey, which are up to 10 m high. Those up to 12 m inside
    the outline of a house move to 1 m in front of it. The others are left out."""
    import shapely
    xy, z = xy.copy(), np.array([scene.floor(*p) for p in xy]) + 1.5
    ok, up = np.ones(len(xy), bool), np.full(len(xy), 1.5)
    for i in np.flatnonzero((b := scene.inside(np.c_[xy, z])) >= 0):
        house = scene.buildings[b[i]]
        if house.name == "survey" and house.top - scene.floor(*xy[i]) <= highest:
            up[i] = house.top + 1.5 - scene.floor(*xy[i])
        else:
            edge, p = shapely.Polygon(house.footprint).exterior, shapely.Point(xy[i])
            d, o = edge.distance(p), np.array(edge.interpolate(edge.project(p)).coords[0])
            xy[i] = o + (o - xy[i]) / max(d, 1e-6)
            ok[i] = d <= 12
        z[i] = scene.floor(*xy[i]) + up[i]
        ok[i] &= scene.inside(np.r_[xy[i], z[i]][None])[0] < 0
    return np.c_[xy, z], ok, up


def on_the_deck(xy, within=12.0):
    """True for places on the ramp and the yard where the drives start. The scene has no such level: its station is one house."""
    out = np.zeros(len(xy), bool)
    for a, b in zip(START[:-1], START[1:]):
        t = np.clip((xy - a) @ (b - a) / np.sum((b - a) ** 2), 0, 1)
        out |= np.hypot(*(xy - a - t[:, None] * (b - a)).T) < within
    return out


def predicted(scene, tx, rx, ok, settings=city.LIBRARY_TRACER, log=print):
    """Path loss (dB, NaN without a path, a column per frequency) and view of the transmitter for each place."""
    rt = RayTracer(scene, **settings)
    rt._lit_tiles(tx)
    loss, view = np.full((len(rx), len(EIRP)), np.nan), np.zeros(len(rx), bool)
    todo = np.flatnonzero(ok)
    for k in range(0, len(todo), 50):
        i, rt._memo = todo[k:k + 50], _Memo()                     # the geometry is kept for all six frequencies
        for j, f in enumerate(EIRP):
            p = rt.trace(tx, rx[i], f * 1e6)
            up = np.clip(p.dod[..., 2], -1, 1)
            size = 10 ** (GAIN[f] / 10) / 2                        # length of the line in wavelengths
            pattern = np.maximum((np.sinc(size * up) ** 2) * (1 - up ** 2), 0.01)
            w = np.where(p.valid, np.nan_to_num(p.path_gain("V")) * pattern, 0).sum(1)
            loss[i[w > 0], j] = -10 * np.log10(w[w > 0])
            view[i] = np.any(p.valid & (p.kind == 0), 1)
        rt._memo = None
        if k % 1000 == 0:
            log(f"  {k} of {len(todo)} places", flush=True)
    return loss, view


def errors(e):
    e = np.asarray(e)[np.isfinite(e)]
    return {"n": len(e), "mean_db": round(float(e.mean()), 1), "spread_db": round(float(e.std()), 1), "rms_db": round(float(np.sqrt((e ** 2).mean())), 1)}


def each_value(g, places, loss, view, ok, edges, seen, tree):
    """The error of every measured value: of the ray tracer, and of the urban macro path loss of TR 38.901 with the view of the same map."""
    i = pd.MultiIndex.from_frame(places[["lat", "lon"]]).get_indexer(pd.MultiIndex.from_frame(g[["lat", "lon"]]))
    j = g.f.map({f: k for k, f in enumerate(EIRP)}).to_numpy()
    g = g.assign(ray=loss[i, j], view=view[i], seen=seen[i], tree=tree[i], edges=edges[i], place=i)[ok[i]]
    d3, uma = np.hypot(g.far, HEIGHT - 1.5).to_numpy(), np.zeros(len(g))
    for f, k in g.groupby("f").indices.items():
        size, up = 10 ** (GAIN[f] / 10) / 2, (HEIGHT - 1.5) / d3[k]
        uma[k] = get_scenario("UMa").pathloss(g.far.to_numpy()[k], d3[k], HEIGHT, 1.5, f / 1e3, g["view"].to_numpy()[k])[0]
        uma[k] -= 10 * np.log10(np.maximum(np.sinc(size * up) ** 2 * (1 - up ** 2), 0.01))
    return g.assign(propagon=g.loss - g.ray, uma=g.loss - uma)


def compare(g):
    """The errors in groups. The formula is counted where the ray tracer has a path, and once for all values."""
    far, v, s, path = g.far.to_numpy(), g["view"].to_numpy(), g.seen.to_numpy(), g.ray.notna().to_numpy()
    groups = {"all": far > 0, "blocked": ~v & ~s, "in view": v & s, "in view on the map alone": v & ~s}
    groups |= {f"blocked, {a} to {b} m": groups["blocked"] & (far >= a) & (far < b) for a, b in ((30, 300), (300, 700), (700, 1000))}
    groups |= {f"blocked, {f:g} MHz": groups["blocked"] & (g.f == f).to_numpy() for f in EIRP}
    out = {k: {"propagon": errors(g.propagon[w & path]), "TR 38.901 UMa": errors(g.uma[w & path])} for k, w in groups.items()}
    alone = g[v & ~s].drop_duplicates(["lat", "lon"])
    bars = {}
    if min((v & path).sum(), (~v & path).sum()) >= 20:                          # as propagon/data/measured_errors.json has it
        m = ModelError.from_comparison(-g.ray, -g.loss, los=v, positions=g[["x", "y"]])
        bars = {"error_bars_in_view_and_not": {"mean_db": np.round(m.mean_db, 1).tolist(), "sd_db": np.round(m.sd_db, 1).tolist(),
                                               "corr_distance_m": np.round(m.corr_distance_m, -1).tolist(), "n": m.n}}
    return bars | {"places": int(g.groupby(["lat", "lon"]).ngroups), "without_a_path": round(float((~path).mean()), 3),
            "of_these_behind_two_or_more_roof_edges": round(float((g.edges[~path] >= 2).mean()), 3),
            "in_view_on_the_map_alone_with_a_tree_in_the_way": round(float(alone.tree.mean()), 2),
            "errors": out, "TR 38.901 UMa, also without a path": errors(g.uma)}


def used_for_the_choice(values, scene):
    """The 1,200 places with which it was decided what to build, drawn as they were then. ``scene``: the London of 2015."""
    far = np.hypot(values.x - DRAWN_AROUND[0], values.y - DRAWN_AROUND[1])
    t = values[(far >= 30) & (far < 1000)].drop_duplicates(["lat", "lon"])[["lat", "lon", "x", "y"]].sort_values(["lat", "lon"])
    t = t.sample(len(t), random_state=0).reset_index(drop=True)
    ok = places_on_the_road(scene, t[["x", "y"]].to_numpy(), np.inf)[1]
    return pd.MultiIndex.from_frame(t.loc[np.random.default_rng(1).choice(np.flatnonzero(ok), 1200, replace=False), ["lat", "lon"]])


def with_more(scene, tx, rx, ok, before, value, used=None):
    """The errors with the open map of tree heights, several bounces and waves over the roofs. ``before``: the errors without them, ``value``:
    from path losses to errors. ``used``: the places with which the three were chosen. Then also step by step, and at the other places alone."""
    trees = scene.fetch_tree_map()
    steps = {"trees": city.LIBRARY_TRACER, "trees and several bounces": dict(city.TOWN_TRACER, roof_waves=False), "all three": city.TOWN_TRACER}
    path, out = before.ray.notna().to_numpy(), {"share_of_the_ground_under_trees": round(trees.cover, 3)}
    both = lambda e, w: {"propagon": errors(e.propagon[w]), "TR 38.901 UMa": errors(e.uma[w])}      # noqa: E731
    rest = np.ones(len(before), bool) if used is None else ~pd.MultiIndex.from_frame(before[["lat", "lon"]]).isin(used)
    for name, settings in steps.items() if used is not None else [("all three", city.TOWN_TRACER)]:
        loss, view = predicted(scene, tx, rx, ok, settings)
        e = value(loss, view)
        if used is not None:
            out.setdefault("step by step, where there was a path before", {"none of the three": both(before, path & rest)})[name] = both(e, path & rest)
        print(name, json.dumps(both(e, path)), flush=True)
    scene.set_tree_map(None)
    got = compare(e)
    out |= {k: got[k] for k in ("error_bars_in_view_and_not", "without_a_path", "errors") if k in got}
    out["errors where there was a path before"] = both(e, path)
    out["errors where there was none"] = both(e, ~path & e.ray.notna().to_numpy())
    if used is not None:
        out["errors where there was a path before, places not used for the choice"] = both(e, path & rest)
    return out, e


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ofcom"), a.add_argument("lidar"), a.add_argument("--json")
    a.add_argument("--position", action="append", help="only this position of the transmitter: stated, 'station deck', or metres east and north of the stated one, as in --position=-28,-76. May be repeated")
    a.add_argument("--places", type=int, help="only this many places, drawn at random, the same ones for every position")
    a.add_argument("--each", help="folder for tables with the errors of every value, for maps")
    a.add_argument("--town", action="store_true", help="also with trees, several bounces and waves over the roofs")
    a = a.parse_args()
    values, (surface, ground) = measured(a.ofcom), laser(a.lidar)
    out = {"measurements": "Ofcom, central London, March to May 2017, 449 to 5850 MHz", "survey": "Environment Agency LIDAR tiles of 6 February 2015, 1 m"}
    for position in a.position or ("stated", "station deck"):
        named = {"stated": (0.0, 0.0), "station deck": DECK}
        at = np.array(named.get(position) or position.split(","), float)
        places = values.drop_duplicates(["lat", "lon"])[["lat", "lon", "x", "y"]].sort_values(["lat", "lon"]).sample(frac=1, random_state=0)
        far = np.hypot(places.x - at[0], places.y - at[1])
        places = places[(far >= 30) & (far < 1000)][:a.places].reset_index(drop=True)
        g, xy = values.merge(places[["lat", "lon"]], on=["lat", "lon"]), places[["x", "y"]].to_numpy()
        g = g.assign(far=np.hypot(g.x - at[0], g.y - at[1]))
        scene, _ = city.city_scene(LAT, LON, 1100.0, heights=LIBRARY_HEIGHTS)
        out[position] = {"metres_east_and_north_of_the_stated_position": [float(v) for v in at]}
        for name in ("city library", "London of 2015") if position in named else ("London of 2015",):
            if name == "London of 2015":
                old = [(b.height_source or "assumed", b.height) for b in scene.buildings]
                new = as_surveyed(scene, surface - ground)
                e = pd.DataFrame([(old[i][0], old[i][1] - h) for i, h in new.items() if h >= 2], columns=["kind", "e"]).groupby("kind").e
                out["heights_of_the_library_minus_survey_m"] = {k: {m.replace("_db", ""): v for m, v in errors(x).items()} for k, x in e}
                out["buildings"] = {"of_the_map": len(old), "of_these_not_there_in_2015": sum(h < 2 for h in new.values()), "parts_added_from_the_survey": len(scene.buildings) - len(old)}
            print(position, name, flush=True)
            tx = np.array([*at, scene.floor(*at) + HEIGHT])
            rx, ok, up = places_on_the_road(scene, xy)
            ok &= ~on_the_deck(xy)
            seen, highest = in_view(surface, ground, at, xy, up)
            loss, view = predicted(scene, tx, rx, ok)
            around = roof_edges(scene, tx, rx), seen, near_a_tree(highest)
            e = each_value(g, places, loss, view, ok, *around)
            out[position][name] = compare(e)
            print(json.dumps({k: v for k, v in out[position][name].items() if k != "errors"} | out[position][name]["errors"]["all"]), flush=True)
            kind = np.select([e["view"] & e.seen, e["view"], e.seen], ["in view", "in view on the map alone", "in view in the survey alone"], "blocked")
            t = {"x_m": e.x - at[0], "y_m": e.y - at[1], "frequency_mhz": e.f, "view": kind, "propagon_error_db": e.propagon, "uma_error_db": e.uma}
            if a.town:
                used = used_for_the_choice(values, scene) if position == "station deck" and name == "London of 2015" else None
                more = with_more(scene, tx, rx, ok, e, lambda *q: each_value(g, places, *q, ok, *around), used)
                out[position][name]["with trees, several bounces and waves over the roofs"] = more[0]
                t["propagon_error_db_with_trees_bounces_and_roof_waves"] = more[1].propagon
                if position not in named:                         # in short
                    end = more[0]["errors where there was a path before"]
                    spots = out.setdefault(f"at other likely spots, London of 2015, {a.places or 'all'} places", {})
                    spots[position] = {"before": out.pop(position)[name]["errors"]["all"]["propagon"], "with all three": end["propagon"], "TR 38.901 UMa": end["TR 38.901 UMa"]}
            if a.each:
                pd.DataFrame(t).round(1).to_csv(Path(a.each) / f"{position} {name}.csv".replace(" ", "-"), index=False)
    if a.json:
        file = Path(a.json)
        old = json.loads(file.read_text()) if file.exists() else {}
        out |= {k: old[k] | v for k, v in out.items() if k.startswith("at other") and k in old}
        file.write_text(json.dumps(old | out, indent=1) + "\n")


if __name__ == "__main__":
    main()
