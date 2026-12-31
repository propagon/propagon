"""Heights for the buildings that the map gives none.

OpenStreetMap, read through Overture, has no height for most buildings outside
Europe and North America. The importers then give them ``default_height``
(10 m) and record ``Building.height_source = "assumed"``. :func:`fill_heights`
replaces those heights with open data, in this order:

1. the map's own height, else its floors x 3 m (these stay as they are);
2. a height from official records: EUBUCCO v0.1 in Europe, PLATEAU in Japan;
3. an estimate from satellite images: Google Open Buildings 2.5D Temporal, its
   2023 layer, in Africa, South and South-East Asia and Latin America;
4. the median of the place's known heights, when at least ``min_known``
   buildings have one;
5. otherwise the flat value stays, as ``"assumed"``.

Each building keeps where its height comes from in ``Building.height_source``:
the map's ``"height"`` or ``"levels"``, a data set's name and year
(``"eubucco-0.1"``, ``"plateau-2023"``, ``"open-buildings-2023"``),
``"place-median"`` or ``"assumed"``. :data:`DATASETS` says which come from
records and which are estimates, under which licence, and the attribution line.

How good each is, against the heights the map already has (test of
25 Dec 2026, mean error): EUBUCCO 2.4 m, PLATEAU 4.8 m where it differs from
the map, Google 3.9 m, the place's median 4.1 m, and a flat 10 m 8.0 m.
Google's layer stops at 100 m: its heights of 90 m or more are lower bounds.

Reading the data needs ``pyarrow`` and ``shapely``, as
:func:`propagon.scene.fetch_overture` does. The first use of a data set builds
an index of where its files are (EUBUCCO about 3,200 file footers, PLATEAU
about 200, Google's tile lists), kept in ``cache_dir`` (default
``~/.cache/propagon/heights``).
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.parse
import warnings
from pathlib import Path

import numpy as np

from .. import scene as _scene

SOURCE_COOP = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop"
EUBUCCO_PREFIX = "abry-tudelft/eubucco/parquet/h3/"
FLATEAU_PREFIX = "pacificspatial/flateau/parquet/"
OPEN_BUILDINGS = "https://storage.googleapis.com/open-buildings-temporal-data"
OPEN_BUILDINGS_DATE = "2023_06_30"

#: Where a height can come from: "record" (survey, laser scan or official
#: register), "estimate" (from images or other buildings) or "assumed".
DATASETS = {
    "height": dict(kind="record", licence="ODbL 1.0", attribution="",
                   about="the height in the map (OpenStreetMap through Overture)"),
    "levels": dict(kind="record", licence="ODbL 1.0", attribution="",
                   about="the floors in the map times 3 m"),
    "eubucco-0.1": dict(kind="record", licence="ODbL 1.0",
                        attribution="Building heights in Europe: EUBUCCO v0.1, Milojevic-Dupont et al., "
                                    "Scientific Data 10, 147 (2023), ODbL 1.0",
                        about="official building data of European countries and regions, gathered by EUBUCCO"),
    "plateau": dict(kind="record", licence="CC BY 4.0",
                    attribution="Building heights in Japan: Project PLATEAU, Ministry of Land, Infrastructure, "
                                "Transport and Tourism (CC BY 4.0), through Flateau by Pacific Spatial "
                                "Solutions (CC BY 4.0)",
                    about="heights measured by aerial survey for Japan's 3D city models, else storeys times 3 m"),
    "open-buildings-2023": dict(kind="estimate", licence="CC BY 4.0 or ODbL 1.0",
                                attribution="Building heights: Google Open Buildings 2.5D Temporal, "
                                            "2023 layer (CC BY 4.0 or ODbL 1.0)",
                                about="heights estimated from satellite images; 90 m or more means at least that"),
    "place-median": dict(kind="estimate", licence="", attribution="",
                         about="the median height of the place's buildings that have one"),
    "assumed": dict(kind="assumed", licence="", attribution="", about="no height anywhere: a flat default"),
}

#: The order used for the city libraries.
LIBRARY_HEIGHTS = ("eubucco-0.1", "plateau", "open-buildings-2023", "place-median")

LEVEL_HEIGHT = 3.0          # m per floor, as the importers use
MIN_HEIGHT = 2.0            # m: lower values from a data set are not used
GOOGLE_MIN_PRESENCE = 0.2   # mean "presence" inside the footprint
GOOGLE_MIN_HEIGHT = 2.5     # m
GOOGLE_MIN_PIXELS = 4       # 0.5 m pixels inside the footprint


def dataset_of(source: str) -> str:
    """The :data:`DATASETS` key of a ``height_source`` (``"plateau-2023"`` -> ``"plateau"``)."""
    if source in DATASETS:
        return source
    return "plateau" if source.startswith("plateau-") else source


def attribution(scene) -> list:
    """The attribution lines that the scene's building heights need."""
    used = {dataset_of(b.height_source) for b in scene.buildings}
    return [DATASETS[k]["attribution"] for k in DATASETS if k in used and DATASETS[k]["attribution"]]


def mark_assumed(scene, default_height: float = 10.0) -> int:
    """For scenes saved before the heights were recorded (``height_source`` empty):
    mark the buildings exactly ``default_height`` high as ``"assumed"``. Returns how many."""
    n = 0
    for b in scene.buildings:
        if not b.height_source and abs(b.height - default_height) < 1e-6:
            b.height_source = "assumed"
            n += 1
    return n


def fill_heights(scene, sources=LIBRARY_HEIGHTS, *, min_known: int = 20, overlap: float = 0.5,
                 cache_dir=None, fetch=None) -> dict:
    """Give the buildings with ``height_source == "assumed"`` a height from ``sources``,
    tried in order (see the module notes). ``overlap``: a data set's building
    counts as the same as a map building when their common area is at least this
    share of the smaller of the two. ``fetch``: replaces the readers of the data
    sets, ``{name: function(south, west, north, east, cache_dir)}``; for EUBUCCO
    and PLATEAU it returns ``(rings, heights, labels)`` with rings as
    ``(n, 2)`` arrays of longitude and latitude, for Google ``(height,
    presence, transform, epsg)`` rasters (see :func:`open_buildings_raster`).
    Returns how many buildings got a height under each ``height_source`` they
    now record (``"plateau-2023"``, not ``"plateau"``), and how many stay
    assumed."""
    if scene.origin is None:
        raise ValueError("the scene needs an origin (latitude, longitude) to look up heights")
    try:
        import pyarrow  # noqa: F401
        import shapely  # noqa: F401
    except ImportError as e:            # pragma: no cover - optional dependency
        raise ImportError("filling heights needs pyarrow and shapely: pip install 'propagon[cities]'") from e
    fetch = dict(fetch or {})
    readers = dict(_READERS, **fetch)
    done = {}
    box = _box(scene, 50.0)
    for name in sources:
        todo = [i for i, b in enumerate(scene.buildings) if b.height_source == "assumed"]
        if not todo:
            break
        if name == "place-median":
            known = [b.height for b in scene.buildings if b.height_source not in ("assumed",)]
            if len(known) >= min_known:
                h = float(np.median(known))
                done.update(_apply(scene, {i: (h, "place-median") for i in todo}))
            continue
        if name not in readers:
            raise ValueError(f"unknown height source {name!r}: one of {sorted(_READERS) + ['place-median']}")
        got = readers[name](*box, cache_dir)
        if name == "open-buildings-2023":
            est = _raster_heights(scene, todo, *got)
        else:
            est = _vector_heights(scene, todo, *got, overlap=overlap)
        for label, n in _apply(scene, est).items():
            done[label] = done.get(label, 0) + n
    done["assumed"] = sum(b.height_source == "assumed" for b in scene.buildings)
    return done


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #

def _wall_height(b, total_height):
    """The height of the walls that gives ``total_height`` above the ground: the
    building's own ``min_height`` (a raised part) is kept below it. None when
    that is below :data:`MIN_HEIGHT`."""
    raised = _scene._parse_length(b.tags.get("min_height")) if b.tags else None
    if raised is None and b.tags and _scene._parse_length(b.tags.get("min_floor")) is not None:
        raised = LEVEL_HEIGHT * _scene._parse_length(b.tags.get("min_floor"))
    h = float(total_height) - (raised or 0.0)
    return h if h >= MIN_HEIGHT else None


def _apply(scene, est) -> dict:
    """Set ``{index: (total height, label)}``, walls and roofs made again; returns how many were set
    under each label."""
    new = {}
    for i, (h, label) in est.items():
        w = _wall_height(scene.buildings[i], h)
        if w is not None:
            new[i] = (w, label)
    scene.set_building_heights({i: w for i, (w, _) in new.items()})
    count = {}
    for i, (_, label) in new.items():
        scene.buildings[i].height_source = label
        count[label] = count.get(label, 0) + 1
    return count


def _box(scene, margin):
    xy = np.concatenate([b.footprint for b in scene.buildings])
    x0, y0 = xy.min(0) - margin
    x1, y1 = xy.max(0) + margin
    la, lo = _scene.latlon_from_enu(np.array([x0, x1]), np.array([y0, y1]), scene.origin)
    return float(la[0]), float(lo[0]), float(la[1]), float(lo[1])       # south, west, north, east


def _vector_heights(scene, todo, rings, heights, labels, overlap=0.5):
    """``{building: (height, label)}`` from the data set building that covers it most."""
    import shapely

    if not len(rings):
        return {}
    polys = []
    for r in rings:
        x, y = _scene.enu_from_latlon(r[:, 1], r[:, 0], scene.origin)
        polys.append(shapely.make_valid(shapely.Polygon(np.column_stack([x, y]))))
    tree = shapely.STRtree(polys)
    out = {}
    for i in todo:
        g = shapely.make_valid(shapely.Polygon(scene.buildings[i].footprint))
        if g.is_empty or g.area <= 0:
            continue
        best, j_best = 0.0, None
        for j in tree.query(g):
            a = g.intersection(polys[j]).area                # the most common area: a shed inside a block has all of its own
            if a > best and a >= overlap * max(min(g.area, polys[j].area), 1e-9):
                best, j_best = a, j
        if j_best is not None and np.isfinite(heights[j_best]) and heights[j_best] >= MIN_HEIGHT:
            out[i] = (float(heights[j_best]), labels[j_best])
    return out


def _raster_heights(scene, todo, height, presence, transform, epsg):
    """``{building: (height, "open-buildings-2023")}``: the mean of the height
    raster inside each footprint, where enough of it is building."""
    import shapely

    x0, y0, px = transform                           # top-left corner and pixel size, in the raster's metres
    zone, south = epsg % 100, epsg // 100 == 327
    out = {}
    for i in todo:
        fp = scene.buildings[i].footprint
        la, lo = _scene.latlon_from_enu(fp[:, 0], fp[:, 1], scene.origin)
        ux, uy = utm_from_latlon(la, lo, zone, south)
        c0, c1 = int(math.floor((ux.min() - x0) / px)), int(math.ceil((ux.max() - x0) / px))
        r0, r1 = int(math.floor((y0 - uy.max()) / px)), int(math.ceil((y0 - uy.min()) / px))
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, height.shape[1]), min(r1, height.shape[0])
        if c1 <= c0 or r1 <= r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        inside = shapely.contains_xy(shapely.Polygon(np.column_stack([ux, uy])),
                                     x0 + (cc + 0.5) * px, y0 - (rr + 0.5) * px)
        h, p = height[rr[inside], cc[inside]], presence[rr[inside], cc[inside]]
        ok = np.isfinite(h) & (h > -90) & np.isfinite(p) & (p > -90)
        if ok.sum() < GOOGLE_MIN_PIXELS:
            continue
        hm, pm = float(h[ok].mean()), float(p[ok].mean())
        if pm >= GOOGLE_MIN_PRESENCE and hm >= GOOGLE_MIN_HEIGHT:
            out[i] = (hm, "open-buildings-2023")
    return out


def utm_from_latlon(lat, lon, zone: int, south: bool = False):
    """UTM easting and northing (m) on WGS 84 (Krueger's series to the third
    order: well under a millimetre inside a zone)."""
    a, f = 6378137.0, 1 / 298.257223563
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = (n / 2 - 2 / 3 * n ** 2 + 5 / 16 * n ** 3, 13 / 48 * n ** 2 - 3 / 5 * n ** 3, 61 / 240 * n ** 3)
    phi = np.radians(np.asarray(lat, float))
    dl = np.radians(np.asarray(lon, float)) - math.radians(6 * zone - 183)
    c = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - c * np.arctanh(c * np.sin(phi)))
    xi, eta = np.arctan2(t, np.cos(dl)), np.arctanh(np.sin(dl) / np.sqrt(1 + t ** 2))
    x = eta + sum(al[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3))
    y = xi + sum(al[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3))
    return 500000.0 + 0.9996 * A * x, 0.9996 * A * y + (10000000.0 if south else 0.0)


# --------------------------------------------------------------------------- #
# Reading the data sets
# --------------------------------------------------------------------------- #

def _cache(cache_dir) -> Path:
    c = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "propagon" / "heights"
    c.mkdir(parents=True, exist_ok=True)
    return c


def _write_json(path: Path, obj) -> None:
    """Write a cache file whole or not at all: several processes may fill the cache at once."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(part, path)


def _s3_keys(prefix, url=SOURCE_COOP):
    keys, token = [], None
    while True:
        q = f"{url}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            q += "&continuation-token=" + urllib.parse.quote(token, safe="")
        text = _scene._read_url(q, timeout=60).decode()
        for blk in re.findall(r"<Contents>(.*?)</Contents>", text, re.DOTALL):
            keys.append((re.search(r"<Key>([^<]+)", blk).group(1), int(re.search(r"<Size>(\d+)", blk).group(1))))
        m = re.search(r"<NextContinuationToken>([^<]+)", text)
        if not m:
            return keys
        token = m.group(1)


def _parquet_index(name, list_keys, columns, cache_dir, url=SOURCE_COOP):
    """``[[key, size, [[xmin, ymin, xmax, ymax] per row group]], ...]`` from the
    footers of the files that ``list_keys()`` names, kept in the cache."""
    import pyarrow.parquet as pq

    from concurrent.futures import ThreadPoolExecutor

    f = _cache(cache_dir) / f"{name}_index.json"
    if f.exists():
        index = json.loads(f.read_text(encoding="utf-8"))
    else:
        index = [[k, n, None] for k, n in list_keys() if k.endswith(".parquet") and n > 0]

    def footer(item):
        key, size = item
        try:
            md = pq.ParquetFile(_scene._HTTPRange(f"{url}/{key}", size)).metadata
        except Exception as exc:  # noqa: BLE001 - a file not read now: left out, and tried again next time
            warnings.warn(f"{key}: not read ({exc}); it is tried again the next time")
            return None
        names = [md.schema.column(i).path for i in range(md.num_columns)]
        ci = [names.index(c) for c in columns]
        groups = []
        for g in range(md.num_row_groups):
            st = [md.row_group(g).column(i).statistics for i in ci]
            groups.append([st[0].min, st[1].min, st[2].max, st[3].max])
        return groups
    todo = [i for i, e in enumerate(index) if not e[2]]      # new, or not read before
    if todo:
        with ThreadPoolExecutor(16) as pool:                 # one footer per file, read side by side
            got = list(pool.map(footer, [(index[i][0], index[i][1]) for i in todo]))
        for i, g in zip(todo, got):
            index[i][2] = g
        _write_json(f, index)
    return [e for e in index if e[2]]


def _read_box(index, south, west, north, east, columns, url=SOURCE_COOP):
    """The rows of the row groups that touch the box, as pyarrow tables, with their keys."""
    import pyarrow.parquet as pq

    for key, size, groups in index:
        sel = [g for g, b in enumerate(groups) if b[2] >= west and b[0] <= east and b[3] >= south and b[1] <= north]
        if sel:
            yield key, pq.ParquetFile(_scene._HTTPRange(f"{url}/{key}", size)).read_row_groups(sel, columns=columns)


def _rings(wkb):
    """Outer rings ``(n, 2)`` (longitude, latitude) of polygons in WKB, the largest part of multipolygons."""
    import shapely

    out = []
    for g in shapely.from_wkb(wkb):
        if g is None or g.is_empty:
            out.append(None)
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        out.append(np.asarray(g.exterior.coords, float)[:, :2] if g.geom_type == "Polygon" else None)
    return out


def _eubucco_index(cache_dir=None):
    return _parquet_index("eubucco-0.1", lambda: _s3_keys(EUBUCCO_PREFIX),
                          [f"bbox.{c}" for c in ("xmin", "ymin", "xmax", "ymax")], cache_dir)


def eubucco_buildings(south, west, north, east, cache_dir=None):
    """EUBUCCO v0.1 buildings in a box: ``(rings, heights, labels)``."""
    import pyarrow.compute as pc

    index = _eubucco_index(cache_dir)
    rings, heights = [], []
    for _, t in _read_box(index, south, west, north, east, ["height", "geometry", "bbox"]):
        bb = t.column("bbox")
        m = pc.and_(pc.and_(pc.greater_equal(pc.struct_field(bb, "xmax"), west), pc.less_equal(pc.struct_field(bb, "xmin"), east)),
                    pc.and_(pc.greater_equal(pc.struct_field(bb, "ymax"), south), pc.less_equal(pc.struct_field(bb, "ymin"), north)))
        t = t.filter(m)
        h = np.asarray(t.column("height").to_numpy(zero_copy_only=False), float)
        for r, v in zip(_rings(t.column("geometry").to_numpy(zero_copy_only=False)), h):
            if r is not None and np.isfinite(v):
                rings.append(r)
                heights.append(v)
    return rings, np.asarray(heights, float), ["eubucco-0.1"] * len(rings)


def _flateau_keys():
    """The newest building file of each city."""
    best = {}
    for key, size in _s3_keys(FLATEAU_PREFIX):
        m = re.search(r"/(\d{5})_[^/]*_(\d{4})_building_lod0\.parquet$", key)
        if m and (m.group(1) not in best or best[m.group(1)][2] < int(m.group(2))):
            best[m.group(1)] = (key, size, int(m.group(2)))
    return [(k, s) for k, s, _ in best.values()]


_PLATEAU_BOX = ("cal_xmin", "cal_ymin", "cal_xmax", "cal_ymax")


def _plateau_index(cache_dir=None):
    return _parquet_index("plateau", _flateau_keys, list(_PLATEAU_BOX), cache_dir)


def plateau_buildings(south, west, north, east, cache_dir=None):
    """PLATEAU buildings (through Flateau) in a box: ``(rings, heights, labels)``;
    the measured height, else storeys times 3 m."""
    cols = list(_PLATEAU_BOX)
    index = _plateau_index(cache_dir)
    rings, heights, labels = [], [], []
    for key, t in _read_box(index, south, west, north, east, ["GEOM", "measured_height", "storeys_above_ground"] + cols):
        x0, x1 = (np.asarray(t.column(c).to_numpy(zero_copy_only=False), float) for c in ("cal_xmin", "cal_xmax"))
        y0, y1 = (np.asarray(t.column(c).to_numpy(zero_copy_only=False), float) for c in ("cal_ymin", "cal_ymax"))
        m = (x1 >= west) & (x0 <= east) & (y1 >= south) & (y0 <= north)
        t = t.filter(m)
        year = re.search(r"_(\d{4})_building_lod0", key).group(1)
        h = np.asarray(t.column("measured_height").to_numpy(zero_copy_only=False), float)
        f = np.asarray(t.column("storeys_above_ground").to_numpy(zero_copy_only=False), float)
        h = np.where(np.isfinite(h) & (h > 0), h, np.where(np.isfinite(f) & (f > 0), LEVEL_HEIGHT * f, np.nan))
        for r, v in zip(_rings(t.column("GEOM").to_numpy(zero_copy_only=False)), h):
            if r is not None and np.isfinite(v):
                rings.append(r)
                heights.append(v)
                labels.append(f"plateau-{year}")
    return rings, np.asarray(heights, float), labels


def _open_buildings_tiles(epsg, cache_dir):
    """``[(url, x0, y0, pixel, width, height)]`` of the 2023 tiles in one UTM zone."""
    c = _cache(cache_dir)
    f = c / f"open-buildings-{OPEN_BUILDINGS_DATE}_EPSG_{epsg}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    names, token = [], None
    lst = c / "open-buildings-manifests.json"
    if lst.exists():
        names = json.loads(lst.read_text(encoding="utf-8"))
    else:
        while True:
            q = ("https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o?prefix=v1/manifests/"
                 "&fields=items(name),nextPageToken&maxResults=1000" + (f"&pageToken={token}" if token else ""))
            d = json.loads(_scene._read_url(q, timeout=60))
            names += [i["name"] for i in d.get("items", [])]
            token = d.get("nextPageToken")
            if not token:
                break
        _write_json(lst, names)
    tiles = []
    for name in names:
        if not name.endswith(f"_EPSG_{epsg}_{OPEN_BUILDINGS_DATE}.json"):
            continue
        m = json.loads(_scene._read_url(f"{OPEN_BUILDINGS}/{name}"))
        pre = m["uriPrefix"].replace("gs://open-buildings-temporal-data/", f"{OPEN_BUILDINGS}/")
        for ts in m["tilesets"]:
            for s in ts["sources"]:
                a, d = s["affineTransform"], s["dimensions"]
                tiles.append([pre + s["uris"][0], a["translateX"], a["translateY"], a["scaleX"], d["width"], d["height"]])
    _write_json(f, tiles)
    return tiles


def _utm_epsg(lat, lon) -> int:
    """EPSG code of the UTM zone of a point (326xx north, 327xx south)."""
    return (32700 if lat < 0 else 32600) + int((lon + 180) // 6) + 1


def open_buildings_raster(south, west, north, east, cache_dir=None):
    """Google Open Buildings 2.5D Temporal (2023 layer) over a box: ``(height,
    presence, (x0, y0, pixel), epsg)`` in the UTM zone of the box's centre, NaN
    where there is no tile."""
    from ..terrain import geotiff_info, read_window

    epsg = _utm_epsg((south + north) / 2, (west + east) / 2)
    zone, south_ = epsg % 100, epsg >= 32700
    ux, uy = utm_from_latlon(np.array([south, south, north, north]), np.array([west, east, west, east]), zone, south_)
    px = 0.5
    x0, y0 = math.floor(ux.min()), math.ceil(uy.max())
    W, H = int(math.ceil((ux.max() - x0) / px)) + 1, int(math.ceil((y0 - uy.min()) / px)) + 1
    height, presence = np.full((H, W), np.nan, np.float32), np.full((H, W), np.nan, np.float32)
    for url, tx0, ty0, tpx, tw, th in _open_buildings_tiles(epsg, cache_dir):
        c0, r0 = int(round((x0 - tx0) / tpx)), int(round((ty0 - y0) / tpx))
        a0, a1, b0, b1 = max(c0, 0), min(c0 + W, tw), max(r0, 0), min(r0 + H, th)
        if a1 <= a0 or b1 <= b0 or abs(tpx - px) > 1e-9:
            continue
        info = geotiff_info(url)
        for band, out in ((1, height), (2, presence)):          # bands: fractional count, height, presence
            v = read_window(url, b0, b1, a0, a1, info, band=band)
            v[v <= -90] = np.nan
            blk = out[b0 - r0:b1 - r0, a0 - c0:a1 - c0]
            np.copyto(blk, v, where=np.isnan(blk))
    return height, presence, (float(x0), float(y0), px), epsg


def prepare(places, sources=LIBRARY_HEIGHTS, cache_dir=None) -> dict:
    """Fill the caches of ``sources`` for ``places`` ``[(lat, lon), ...]`` once, so that
    processes that fill heights side by side do not each build them. Returns the number
    of files indexed per data set (for Google, of tiles per UTM zone)."""
    out = {}
    if "eubucco-0.1" in sources:
        out["eubucco-0.1"] = len(_eubucco_index(cache_dir))
    if "plateau" in sources:
        out["plateau"] = len(_plateau_index(cache_dir))
    if "open-buildings-2023" in sources:
        zones = sorted({_utm_epsg(lat, lon) for lat, lon in places})
        out["open-buildings-2023"] = {z: len(_open_buildings_tiles(z, cache_dir)) for z in zones}
    return out


_READERS = {"eubucco-0.1": eubucco_buildings, "plateau": plateau_buildings,
            "open-buildings-2023": open_buildings_raster}
