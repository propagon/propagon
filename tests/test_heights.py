"""Heights from open data for buildings that the map gives none (propagon.atlas.heights),
with stand-ins for the data sets: no network."""
import struct
import zlib

import numpy as np
import pytest

pytest.importorskip("shapely")

from propagon import terrain as T
from propagon.atlas import heights as H
from propagon.atlas.city import height_sources
from propagon.scene import from_geojson, latlon_from_enu

ORIGIN = (10.5, -66.9)


def _square(x, y, half):
    """A square footprint in longitude and latitude around local metres (x, y)."""
    xs = np.array([x - half, x + half, x + half, x - half, x - half])
    ys = np.array([y - half, y - half, y + half, y + half, y - half])
    la, lo = latlon_from_enu(xs, ys, ORIGIN)
    return np.column_stack([lo, la])


def _scene(props):
    feats = [dict(type="Feature", properties=p, geometry=dict(type="Polygon", coordinates=[_square(40 * k, 0, 8).tolist()]))
             for k, p in enumerate(props)]
    with pytest.warns(UserWarning, match="have no height"):
        return from_geojson(dict(type="FeatureCollection", features=feats), origin=ORIGIN)


def test_utm_against_known_points():
    # reference values from PROJ (EPSG:32619 and EPSG:32723)
    x, y = H.utm_from_latlon(10.501182, -66.893795, 19)
    assert abs(x - 730516.9153) < 2e-4 and abs(y - 1161598.2475) < 2e-4
    x, y = H.utm_from_latlon(-23.505284, -46.656338, 23, south=True)
    assert abs(x - 330878.1644) < 2e-4 and abs(y - 7399568.5032) < 2e-4


def test_rule_order_overlap_and_place_median():
    s = _scene([{"height": 30}, {"num_floors": 4}, {}, {}, {}])
    assert [b.height_source for b in s.buildings] == ["height", "levels", "assumed", "assumed", "assumed"]
    # a data set building over the third (same outline) and one that covers a quarter of the fourth
    rings = [_square(80, 0, 8), _square(128, 8, 8)]
    calls = []

    def eub(south, west, north, east, cache_dir):
        calls.append((south, west, north, east))
        return rings, np.array([21.0, 50.0]), ["eubucco-0.1"] * 2

    done = H.fill_heights(s, ("eubucco-0.1", "place-median"), min_known=3, fetch={"eubucco-0.1": eub})
    src = [b.height_source for b in s.buildings]
    assert src == ["height", "levels", "eubucco-0.1", "place-median", "place-median"]
    assert s.buildings[2].height == pytest.approx(21.0, abs=0)
    assert s.buildings[3].height == pytest.approx(np.median([30.0, 12.0, 21.0]), abs=0)
    assert done == {"eubucco-0.1": 1, "place-median": 2, "assumed": 0}
    south, west, north, east = calls[0]
    la, lo = latlon_from_enu(np.array([-8.0, 168.0]), np.array([-8.0, 8.0]), ORIGIN)
    assert south < la[0] < la[1] < north and west < lo[0] < lo[1] < east
    assert H.attribution(s) == [H.DATASETS["eubucco-0.1"]["attribution"]]
    assert height_sources(s) == {"eubucco-0.1": 0.2, "height": 0.2, "levels": 0.2, "place-median": 0.4}


def test_too_few_known_heights_stay_assumed_and_raised_parts_keep_their_base():
    s = _scene([{"height": 30}, {}, {"min_height": 6}])
    done = H.fill_heights(s, ("plateau", "place-median"), min_known=5,
                          fetch={"plateau": lambda *a: ([_square(80, 0, 8)], np.array([20.0]), ["plateau-2023"])})
    assert [b.height_source for b in s.buildings] == ["height", "assumed", "plateau-2023"]
    assert s.buildings[1].height == 10.0 and s.buildings[2].height == pytest.approx(14.0, abs=0)
    assert done == {"plateau": 1, "assumed": 1}
    assert H.dataset_of("plateau-2023") == "plateau" and "Project PLATEAU" in H.attribution(s)[0]


def _raster(s, value, presence, epsg=32619):
    """Height and presence rasters at 0.5 m in UTM over the scene."""
    la, lo = latlon_from_enu(np.array([-60.0, 200.0]), np.array([-60.0, 60.0]), ORIGIN)
    ux, uy = H.utm_from_latlon(la, lo, epsg % 100)
    x0, y0 = np.floor(ux.min()), np.ceil(uy.max())
    w, h = int((ux.max() - x0) / 0.5) + 2, int((y0 - uy.min()) / 0.5) + 2
    return np.full((h, w), value, np.float32), np.full((h, w), presence, np.float32), (float(x0), float(y0), 0.5), epsg


def test_satellite_estimate_needs_enough_building_in_the_footprint():
    s = _scene([{}, {}])
    hgt, pre, tr, epsg = _raster(s, 14.0, 0.6)
    # the second building: the image sees almost nothing there
    ux, uy = H.utm_from_latlon(*latlon_from_enu(np.array([40.0]), np.array([0.0]), ORIGIN), 19)
    c, r = int((ux[0] - tr[0]) / 0.5), int((tr[1] - uy[0]) / 0.5)
    pre[r - 30:r + 30, c - 30:c + 30] = 0.05
    done = H.fill_heights(s, ("open-buildings-2023",), fetch={"open-buildings-2023": lambda *a: (hgt, pre, tr, epsg)})
    assert [b.height_source for b in s.buildings] == ["open-buildings-2023", "assumed"]
    assert s.buildings[0].height == pytest.approx(14.0, abs=1e-6) and done == {"open-buildings-2023": 1, "assumed": 1}


def test_old_scenes_marked_by_their_flat_height():
    s = _scene([{"height": 10}, {}, {"height": 25}])
    for b in s.buildings:
        b.height_source = ""
    assert H.mark_assumed(s) == 2 and [b.height_source for b in s.buildings] == ["assumed", "assumed", ""]


def _write_bands(path, bands, x0, y0, px, epsg, tile=16):
    """Tiny GeoTIFF with several float32 bands stored one after another (PlanarConfiguration 2)."""
    h, w = bands[0].shape
    blocks = []
    for z in bands:
        for ty in range(0, h, tile):
            for tx in range(0, w, tile):
                b = np.full((tile, tile), -99.0, np.float32)
                part = z[ty:ty + tile, tx:tx + tile]
                b[:part.shape[0], :part.shape[1]] = part
                blocks.append(zlib.compress(b.astype("<f4").tobytes()))
    nb = len(bands)
    entries = [(256, 3, [w]), (257, 3, [h]), (258, 3, [32] * nb), (259, 3, [8]), (277, 3, [nb]), (284, 3, [2]),
               (317, 3, [1]), (322, 3, [tile]), (323, 3, [tile]), (324, 4, [0] * len(blocks)),
               (325, 4, [len(b) for b in blocks]), (339, 3, [3] * nb), (33550, 12, [px, px, 0.0]),
               (33922, 12, [0, 0, 0, x0, y0, 0.0]), (34735, 3, [1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, epsg])]
    fmt = {3: "H", 4: "I", 12: "d"}
    n = len(entries)
    data_off = 8 + 2 + n * 12 + 4
    size = sum(len(struct.pack("<" + fmt[t] * len(v), *v)) for _, t, v in entries
               if len(struct.pack("<" + fmt[t] * len(v), *v)) > 4)
    offs = list(np.cumsum([0] + [len(b) for b in blocks[:-1]]) + data_off + size)
    entries[9] = (324, 4, [int(o) for o in offs])
    extra, at = bytearray(), {}
    for tag, t, v in entries:
        raw = struct.pack("<" + fmt[t] * len(v), *v)
        if len(raw) > 4:
            at[tag] = data_off + len(extra)
            extra += raw
    out = bytearray(b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", n))
    for tag, t, v in entries:
        raw = struct.pack("<" + fmt[t] * len(v), *v)
        out += struct.pack("<HHI", tag, t, len(v)) + (struct.pack("<I", at[tag]) if len(raw) > 4 else raw.ljust(4, b"\0"))
    out += struct.pack("<I", 0) + extra + b"".join(blocks)
    path.write_bytes(bytes(out))


def test_reader_takes_one_band_of_a_file_with_several(tmp_path):
    rng = np.random.default_rng(0)
    bands = [rng.normal(0, 1, (37, 41)).astype(np.float32) + 10 * k for k in range(3)]
    f = tmp_path / "three.tif"
    _write_bands(f, bands, 605396.0, 1134416.0, 0.5, 32619)
    info = T.geotiff_info(f)
    assert (info["width"], info["height"], info["dx"]) == (41, 37, 0.5)
    for k in range(3):
        v = T.read_window(f, 3, 30, 5, 40, info, band=k)
        assert np.array_equal(v, bands[k][3:30, 5:40])
    with pytest.raises(ValueError, match="band 3"):
        T.read_window(f, 0, 2, 0, 2, info, band=3)
