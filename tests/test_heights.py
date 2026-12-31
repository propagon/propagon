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
    assert done == {"plateau-2023": 1, "assumed": 1}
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


def _roof(s, i):
    """Highest point of building ``i`` among the triangles that the ray tracer sees."""
    tris, _, _, blk = s.triangles()
    owner = np.array([b["building"] for b in s._all_blocks()])[blk]
    return tris[owner == i][..., 2].max()


def test_filled_heights_move_the_walls_and_roofs_the_tracer_sees():
    s = _scene([{"height": 30}, {}, {}])
    assert _roof(s, 1) == pytest.approx(10.0, abs=1e-9)
    H.fill_heights(s, ("eubucco-0.1",), fetch={"eubucco-0.1": lambda *a: ([_square(40, 0, 8)], np.array([27.0]),
                                                                          ["eubucco-0.1"])})
    assert s.buildings[1].height == pytest.approx(27.0, abs=0)
    assert _roof(s, 1) == pytest.approx(27.0, abs=1e-9) and _roof(s, 2) == pytest.approx(10.0, abs=1e-9)
    assert s.bounds()[1][2] == pytest.approx(30.0, abs=1e-9)


def _town(props, step=40.0):
    """Buildings on a 3 x 3 grid around the origin, ``props`` in row order."""
    at = [(x, y) for y in (-step, 0.0, step) for x in (-step, 0.0, step)]
    feats = [dict(type="Feature", properties=p, geometry=dict(type="Polygon", coordinates=[_square(*at[k], 8).tolist()]))
             for k, p in enumerate(props)]
    with pytest.warns(UserWarning, match="have no height"):
        return from_geojson(dict(type="FeatureCollection", features=feats), origin=ORIGIN)


def test_remake_of_a_stored_place(tmp_path):
    from propagon import atlas
    from propagon.atlas import Scenario, community

    # the building in the middle is the one the data set knows
    s = _town([{"height": 30}, {}, {}, {"num_floors": 4}, {}, {"height": 6}, {"height": 7}, {"height": 8}, {"height": 9}])
    for b in s.buildings:
        b.height_source = ""                      # as in the files of the published libraries
    atlas.city_scenario("old", *ORIGIN, 40.0, carriers=[3.5e9, 28e9], n_bs=2, grid_spacing=10.0, scene=s,
                        tracer=dict(scattering=False), meta=dict(city="Somewhere", attribution=["map line"]),
                        out=str(tmp_path / "old.pgs"))
    old = Scenario.open(str(tmp_path / "old.pgs"))
    grid, bs_old = old.rx_sets["grid"].positions.copy(), old.tx_sets["bs"].positions.copy()
    assert bs_old[:, 2].max() < 16                # on the flat 10 and 12 m roofs

    def eub(south, west, north, east, cache_dir):
        return [_square(0, 0, 8)], np.array([45.0]), ["eubucco-0.1"]

    new = atlas.remake_scenario(old, heights=("eubucco-0.1", "place-median"), tracer=dict(scattering=False),
                                fetch={"eubucco-0.1": eub}, out=str(tmp_path / "new.pgs"))
    r = new.meta["remade"]
    assert r["marked_assumed"] == 3 and r["assumed_before"] == 0.3333 and r["heights"] == {"eubucco-0.1": 1, "assumed": 2}
    assert r["bs_before"] == np.round(bs_old, 2).tolist() and r["by"].startswith("propagon ")
    assert new.meta["height_sources"] == {"assumed": 0.2222, "eubucco-0.1": 0.1111, "unknown": 0.6667}
    assert new.meta["city"] == "Somewhere" and new.meta["attribution"][0] == "map line"
    assert H.DATASETS["eubucco-0.1"]["attribution"] in new.meta["attribution"]
    assert new.meta["setup"]["heights"] == ["eubucco-0.1", "place-median"]
    assert new.tracer["tiles_per_user"] == atlas.LIBRARY_TRACER["tiles_per_user"]
    assert new.meta["pruning"] == dict(max_paths=32, threshold_db=None, keep_scattered_power=True)
    # the 45 m building has glass walls now and carries a mast; the users stay where they were
    sc = new.scene()
    assert sc.buildings[4].height == 45.0 and getattr(sc.buildings[4].material, "name", sc.buildings[4].material) == "itu-glass"
    assert new.tx_sets["bs"].positions[:, 2].max() == pytest.approx(48.0, abs=1e-6)
    assert np.array_equal(new.rx_sets["grid"].positions, grid)
    assert {(l["tx_set"], l["rx_set"], l["fc"]) for l in new.links} == {(l["tx_set"], l["rx_set"], l["fc"]) for l in old.links}
    again = Scenario.open(str(tmp_path / "new.pgs"), verify=True)
    assert _roof(again.scene(), 4) == pytest.approx(45.0, abs=1e-6)
    # the stored paths are those of the stored scene: the community check traces links again from the file
    rep = community.check_upload(str(tmp_path / "new.pgs"), links=20, seed=1)
    assert rep["ok"], community.format_report(rep)
    assert rep["retrace"]["worst_db"] < 1e-6


def test_remake_library_tool(tmp_path):
    # tools/retrace_library.py --remake: a new file with the tracer of this version, a report, and a run that resumes
    import importlib
    import json
    import os
    import sys
    from pathlib import Path

    from propagon import atlas
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    rl = importlib.import_module("retrace_library")
    s = _town([{"height": 30}, {}, {}, {"num_floors": 4}, {}, {"height": 6}, {"height": 7}, {"height": 8}, {"height": 9}])
    for b in s.buildings:
        b.height_source = ""
    (tmp_path / "lib").mkdir()
    path = tmp_path / "lib" / "unit.pgs"
    old = atlas.city_scenario("unit", *ORIGIN, 40.0, carriers=[3.5e9], n_bs=2, grid_spacing=10.0, scene=s,
                              tracer=dict(scattering=False), out=str(path))
    entry = dict(old.summary(), file="unit.pgs", bytes=os.path.getsize(path), sha256=rl.sha256_file(path),
                 lat=ORIGIN[0], lon=ORIGIN[1], city="Test", seconds=1.0)
    entry.pop("materials", None)
    idx = tmp_path / "library_unit.json"
    idx.write_text(json.dumps(dict(library="unit", base_url="https://example.invalid/unit", scenarios={"unit": entry})))
    out = tmp_path / "out"
    args = ["--index", str(idx), "--find", str(path.parent), "--out", str(out), "--workers", "1", "--remake",
            "--heights", "none"]
    assert rl.main(args) == 0
    rep = json.loads((out / "remake_report.json").read_text())["unit"]
    assert rep["marked_assumed"] == 3 and rep["assumed_before"] == 0.3333 and rep["heights"] == {}
    assert rep["height_sources"] == {"assumed": 0.3333, "unknown": 0.6667}
    assert set(rep["before"]) == {"n_paths", "in_view", "no_path"} and rep["after"]["in_view"]["3.5GHz"] > 0
    new = atlas.load(str(out / "unit.pgs"))
    assert new.meta["remade"]["previous_sha256"] == entry["sha256"] and new.meta["setup"]["heights"] is None
    assert new.tracer["tiles_per_user"] == atlas.LIBRARY_TRACER["tiles_per_user"] and new.tracer["scattering"]
    e = json.loads((out / "index.json").read_text())["scenarios"]["unit"]
    assert e["city"] == "Test" and e["sha256"] == rl.sha256_file(out / "unit.pgs") and e["height_sources"]["assumed"] > 0
    log = (out / "remake.log").read_text()
    assert "[done] unit" in log and "heights guessed 33 % -> 33 %" in log
    assert rl.main(args) == 0 and "0 to make again, 1 done" in (out / "remake.log").read_text()


def test_downloads_are_tried_again_after_a_dropped_connection(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from propagon import scene as S
    calls = []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def flaky(req, timeout=None):
        calls.append(req)
        if len(calls) < 3:
            raise ConnectionResetError(54, "Connection reset by peer")
        return Answer(b"ok")

    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert S._read_url("https://example.invalid/a") == b"ok" and len(calls) == 3

    def missing(req, timeout=None):
        calls.append(req)
        raise urllib.error.HTTPError("https://example.invalid/b", 404, "Not Found", {}, None)

    calls.clear()
    monkeypatch.setattr(urllib.request, "urlopen", missing)
    with pytest.raises(urllib.error.HTTPError):
        S._read_url("https://example.invalid/b")
    assert len(calls) == 1                         # a missing file is not asked for again


def test_a_data_set_file_not_read_is_tried_again_next_time(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    f = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x0": [1.0, 2.0], "y0": [5.0, 6.0], "x1": [1.5, 2.5], "y1": [5.5, 6.5]}), f)
    fail = [True]

    class Local:                                   # stands in for the HTTP range reader
        def __init__(self, url, size):
            if fail[0]:
                raise ConnectionResetError(54, "Connection reset by peer")
            self._f = open(f, "rb")

        def __getattr__(self, name):
            return getattr(self._f, name)

    monkeypatch.setattr(H._scene, "_HTTPRange", Local)
    keys = lambda: [("data/part.parquet", f.stat().st_size)]          # noqa: E731
    with pytest.warns(UserWarning, match="tried again"):
        assert H._parquet_index("unit", keys, ["x0", "y0", "x1", "y1"], tmp_path) == []
    fail[0] = False
    index = H._parquet_index("unit", keys, ["x0", "y0", "x1", "y1"], tmp_path)
    assert index == [["data/part.parquet", f.stat().st_size, [[1.0, 5.0, 2.5, 6.5]]]]
    assert H._parquet_index("unit", lambda: [], ["x0", "y0", "x1", "y1"], tmp_path) == index     # from the cache


def test_the_building_that_covers_most_gives_the_height_not_a_shed_inside():
    s = _scene([{}])
    rings = [_square(0, 0, 1.5), _square(1, 0, 8)]              # a shed inside, and the block itself, drawn 1 m off
    out = H._vector_heights(s, [0], rings, np.array([2.5, 22.0]), ["eubucco-0.1"] * 2)
    assert out == {0: (22.0, "eubucco-0.1")}
