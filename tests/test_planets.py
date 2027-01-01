"""8.0: the Moon and Mars: height maps, soils, air, dust, temperatures, satellites."""
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
import propagon.fullwave as fw
from propagon import planets as pp
from propagon.orbit import Constellation, ecef_to_enu, lunar_relays, orbit_period
from propagon.raytrace import KIND_LOS, RayTracer
from propagon.terrain import MapProjection, Terrain, coarser_copy, geotiff_info, read_window, sample_map

C = 299792458.0
R = pp.MOON.radius
SPHERE = {1024: 1, 2057: R, 2058: R}
MAPS = {
    "equirectangular": {**SPHERE, 3075: 17, 3078: 20.0, 3088: 30.0},
    "polar": {**SPHERE, 3075: 15, 3081: -90.0, 3095: 0.0, 3092: 1.0},
    "mercator": {**SPHERE, 3075: 1, 3081: 0.0, 3080: 30.0, 3092: 0.9996},
}
PLACE = {"equirectangular": (20.2, 30.7), "polar": (-89.4, -137.0), "mercator": (20.2, 30.7)}


def write_map(path, z, x0, y0, step, keys, integers=False, tile=None, nodata=None, copy=0):
    """A small uncompressed GeoTIFF on a sphere; ``x0, y0``: outer corner in the north-west.
    ``copy``: also a copy whose pixels are the means of ``copy x copy`` pixels."""
    doubles, geo = [], [1, 1, 0, len(keys) + 1, 1025, 0, 1, 1]
    for k, v in keys.items():
        if isinstance(v, float):
            geo += [k, 34736, 1, len(doubles)]
            doubles.append(v)
        else:
            geo += [k, 0, 1, v]
    place = [(33550, 12, [step, step, 0.0]), (33922, 12, [0, 0, 0, x0, y0, 0.0]), (34735, 3, geo), (34736, 12, doubles)]
    if nodata is not None:
        place.append((42113, 2, f"{nodata}\0".encode()))
    if integers:
        place.append((42112, 2, b'<GDALMetadata><Item name="OFFSET" sample="0" role="offset">100</Item><Item name="SCALE" sample="0" '
                                b'role="scale">0.5</Item></GDALMetadata>\0'))
    fmt, where, count = {3: "H", 4: "I", 12: "d"}, 324 if tile else 273, 325 if tile else 279

    def image(z, more, start, last):
        h, w = z.shape
        data = np.asarray(z, "<i2" if integers else "<f4")
        if tile:
            full = np.zeros((-(-h // tile) * tile, -(-w // tile) * tile), data.dtype)
            full[:h, :w] = data
            blocks = [full[a:a + tile, b:b + tile].tobytes() for a in range(0, h, tile) for b in range(0, w, tile)]
        else:
            blocks = [row.tobytes() for row in data]
        tags = [(256, 3, [w]), (257, 3, [h]), (258, 3, [16 if integers else 32]), (259, 3, [1]), (277, 3, [1]), (339, 3, [2 if integers else 3])] + more
        tags += [(322, 3, [tile]), (323, 3, [tile])] if tile else [(278, 3, [1])]

        def head(first):
            at = np.cumsum([0] + [len(b) for b in blocks[:-1]]) + first
            rows = sorted(tags + [(where, 4, [int(a) for a in at]), (count, 4, [len(b) for b in blocks])])
            out, extra = bytearray(struct.pack("<H", len(rows))), bytearray()
            for tag, typ, v in rows:
                raw = v if typ == 2 else struct.pack("<" + fmt[typ] * len(v), *v)
                if len(raw) > 4:
                    val = struct.pack("<I", start + 2 + 12 * len(rows) + 4 + len(extra))
                    extra += raw
                else:
                    val = raw.ljust(4, b"\0")
                out += struct.pack("<HHI", tag, typ, len(v)) + val
            after = 0 if last else first + sum(len(b) for b in blocks)
            return bytes(out + struct.pack("<I", after) + extra)
        return head(start + len(head(0))) + b"".join(blocks)
    file = b"II*\0" + struct.pack("<I", 8)
    file += image(z, place, 8, not copy)
    if copy:
        n = z.shape[0] // copy
        file += image(z.reshape(n, copy, n, copy).mean((1, 3)), [(254, 4, [1])], len(file), True)
    path.write_bytes(file)
    return path


def made(tmp_path, kind, step=20.0, n=160, height=None, **more):
    """A map around PLACE with heights that are a quadratic function of the map coordinates."""
    P = MapProjection(dict(keys=MAPS[kind]))
    x, y = (float(v) for v in P.to_map(*PLACE[kind]))
    x0, y0 = round(x / step) * step - n / 2 * step, round(y / step) * step + n / 2 * step
    X, Y = np.meshgrid(x0 + (np.arange(n) + 0.5) * step, y0 - (np.arange(n) + 0.5) * step)
    height = height or (lambda X, Y: 300 + 0.02 * (X - x) - 0.03 * (Y - y) + 1e-5 * (X - x) * (Y - y) + 2e-5 * (X - x) ** 2)
    return write_map(tmp_path / f"{kind}.tif", height(X, Y), x0, y0, step, MAPS[kind], **more), P, height, (x, y)


@pytest.mark.parametrize("kind", list(MAPS))
def test_projections_there_and_back_with_the_right_scale(kind):
    P = MapProjection(dict(keys=MAPS[kind]))
    rng = np.random.default_rng(0)
    lat = -90 + 20 * rng.random(50) if kind == "polar" else rng.uniform(-60, 60, 50)
    lon = rng.uniform(-180, 180, 50) if kind != "mercator" else 30 + rng.uniform(-40, 40, 50)
    back = P.to_latlon(*P.to_map(lat, lon))
    assert np.allclose(back[0], lat, atol=1e-9) and np.allclose((back[1] - lon + 180) % 360 - 180, 0, atol=1e-7)
    x, y = P.to_map(*pp.travel("moon", PLACE[kind], np.array([0.0, 90, 180, 270]), 100.0))
    a, b = P.to_map(*PLACE[kind])
    stretch = np.hypot(x - a, y - b) / 100
    la = math.radians(PLACE[kind][0])
    want = {"equirectangular": np.array([1, math.cos(math.radians(20)) / math.cos(la)] * 2), "polar": 2 / (1 + abs(math.sin(la))) * np.ones(4),
            "mercator": 0.9996 / math.sqrt(1 - (math.cos(la) * math.sin(math.radians(0.7))) ** 2) * np.ones(4)}[kind]
    assert np.allclose(stretch, want, rtol=2e-5)
    with pytest.raises(NotImplementedError):
        MapProjection(dict(keys={3075: 8}))


@pytest.mark.parametrize("kind,more", [("equirectangular", {}), ("polar", dict(tile=32)), ("mercator", dict(integers=True))])
def test_heights_of_a_projected_map(tmp_path, kind, more):
    f, P, height, (x, y) = made(tmp_path, kind, **more, height=(lambda X, Y: 40 + np.round(np.sin(X / 300) * 200)) if "integers" in more else None)
    info = geotiff_info(f)
    assert info["keys"][3075] == MAPS[kind][3075]
    rng = np.random.default_rng(1)
    X, Y = x + rng.uniform(-900, 900, 60), y + rng.uniform(-900, 900, 60)
    z = sample_map(f, *P.to_latlon(X, Y))
    if "integers" in more:                                                                      # stored as half meters above -100 m
        assert np.all(np.abs(z - (100 + 0.5 * (40 + np.sin(X / 300) * 200))) < 0.7)
    else:
        assert np.allclose(z, height(X, Y), atol=2e-3)                                          # cubic samples follow a parabola exactly
    with pytest.raises(ValueError):
        sample_map(f, *P.to_latlon(x + 5000, y))


def test_only_a_strip_of_each_row_is_read(tmp_path):
    f, P, height, (x, y) = made(tmp_path, "equirectangular")
    whole = read_window(f, 10, 60, 20, 120)
    spans = np.c_[20 + np.arange(50), 30 + np.arange(50)]
    part = read_window(f, 10, 60, 20, 120, spans=spans)
    for r in range(50):
        a, b = spans[r] - 20
        assert np.allclose(part[r, a:b], whole[r, a:b]) and np.isnan(part[r, :a]).all() and np.isnan(part[r, b:]).all()
    kept = read_window(f, 10, 60, 20, 120, spans=spans, cache_dir=tmp_path / "kept")
    f.rename(tmp_path / "gone")                                                                 # the second time nothing is read
    (tmp_path / "gone").with_name(f.name).write_bytes(b"")
    again = read_window(f, 10, 60, 20, 120, info=geotiff_info(tmp_path / "gone"), spans=spans, cache_dir=tmp_path / "kept")
    assert np.array_equal(kept, part, equal_nan=True) and np.array_equal(again, part, equal_nan=True)
    g = made(tmp_path, "polar", height=lambda X, Y: np.where(X > x, 1.0, 5.0), nodata=5.0)[0]
    assert np.isnan(read_window(g, 0, 4, 0, 4)).all()


@pytest.mark.parametrize("more", [dict(copy=4), dict(copy=4, tile=16), {}])
def test_coarse_samples_come_from_a_smaller_copy(tmp_path, more):
    x, y = (float(v) for v in MapProjection(dict(keys=MAPS["polar"])).to_map(*PLACE["polar"]))
    f, P, height, _ = made(tmp_path, "polar", height=lambda X, Y: 5 + 0.02 * (X - x) - 0.03 * (Y - y), **more)
    info = geotiff_info(f)
    small = coarser_copy(f, info, 100.0)
    if more:                                                                                    # a copy of 80 m; without copies every fifth row
        assert (small["width"], small["height"], small["dx"], small["dy"]) == (40, 40, 80, 80)
    else:
        assert (small["width"], small["height"], small["dx"], small["dy"]) == (160, 32, 20, 100)
    assert coarser_copy(f, info, 30.0) is info and coarser_copy(f, info, 79.0)["dx"] == 20
    X, Y = x + np.linspace(-900, 900, 40), y + np.linspace(700, -800, 40)
    for spacing in (None, 40.0, 100.0):                                                         # a sloping plane is the same in every copy
        assert np.allclose(sample_map(f, *P.to_latlon(X, Y), spacing=spacing, cache_dir=tmp_path / "kept"), height(X, Y), atol=2e-3)


def test_a_map_in_degrees(tmp_path):
    n, step = 160, math.degrees(20 / R)                                                         # pixels of 20 m
    west, north = 30.7 - n / 2 * step, 20.2 + n / 2 * step
    lon, lat = np.meshgrid(west + (np.arange(n) + 0.5) * step, north - (np.arange(n) + 0.5) * step)

    def height(lat, lon):
        return 50 + 800 * (lat - 20.2) - 500 * (lon - 30.7)
    f = write_map(tmp_path / "degrees.tif", height(lat, lon), west, north, step, {1024: 2, 2057: R})
    info = geotiff_info(f)
    assert abs(info["dx"] * info["metres"] - 20) < 1e-6 and coarser_copy(f, info, 100.0)["height"] == 32
    x, z = pp.fetch_profile("moon", (20.2, 30.7), azimuth=40.0, length=900, source=str(f))
    assert len(x) == 46 and np.allclose(z, height(*pp.travel("moon", (20.2, 30.7), 40.0, x)), atol=1e-3)


@pytest.mark.parametrize("keys", [{**SPHERE, 3075: 17, 3078: 0.0, 3088: 0.0}, {1024: 2, 2057: R}])
def test_a_map_of_the_whole_world_has_no_edge_at_180_degrees(tmp_path, keys):
    P = MapProjection(dict(keys=keys))
    n, step = 720, 2 * math.pi * P.radius / 720                                                 # half a degree
    lon, lat = np.meshgrid(-180 + (np.arange(n) + 0.5) / 2, 90 - (np.arange(n // 2) + 0.5) / 2)

    def height(lat, lon):
        return 1000 * np.sin(np.radians(3 * lat)) + 2000 * np.cos(np.radians(lat)) ** 2 * np.cos(np.radians(2 * lon + 30))
    f = write_map(tmp_path / "world.tif", height(lat, lon), -n / 2 * step, n / 4 * step, step, keys, tile=48)
    la, lo = np.array([10.0, -44.5, 80, 0, -3]), np.array([179.9, -179.95, 180.0, -180.0, 178.2])
    assert np.allclose(sample_map(f, la, lo), height(la, lo), atol=0.2)                         # on both sides at once
    for a, b in zip(la, lo):
        assert np.allclose(sample_map(f, a, b), height(a, b), atol=0.2)
    assert abs(float(sample_map(f, -90.0, 20.0)) - 1000) < 5 and abs(float(sample_map(f, 89.99, 100.0)) + 1000) < 5
    x, z = pp.fetch_profile("moon", (-44.5, 175.0), (-44.0, -174.0), spacing=5000, source=str(f))
    la, lo = pp.travel("moon", (-44.5, 175.0), math.degrees(math.atan2(math.sin(math.radians(11)) * math.cos(math.radians(-44)), math.cos(math.radians(-44.5)) * math.sin(
        math.radians(-44)) - math.sin(math.radians(-44.5)) * math.cos(math.radians(-44)) * math.cos(math.radians(11)))), x)
    assert lo.min() < -179 and lo.max() > 179 and np.allclose(z, height(la, lo), atol=0.2)
    here, there = pp.skyline("moon", 0.0, 180.0, 10.0, 12, 60e3, str(f)), pp.skyline("moon", 0.0, 0.0, 10.0, 12, 60e3, str(f))
    assert np.allclose(here[1], there[1], atol=0.01)                                            # the heights repeat after half a turn
    band = write_map(tmp_path / "band.tif", height(lat, lon)[60:300], -n / 2 * step, 60 * P.radius * math.pi / 180, step, keys)
    assert np.allclose(sample_map(band, 10.0, 179.9), height(10.0, 179.9), atol=0.2)
    with pytest.raises(ValueError):
        sample_map(band, 75.0, 179.9)


def test_the_line_of_hills_around_a_place(tmp_path):
    P = MapProjection(dict(keys=MAPS["polar"]))
    here = PLACE["polar"]
    x, y = (float(v) for v in P.to_map(*here))
    east = [float(v) for v in P.to_map(*pp.travel("moon", here, 90.0, 1500.0))]                 # a round hill 400 m high, 1.5 km to the east
    f = made(tmp_path, "polar", step=20.0, n=320, height=lambda X, Y: 100 + 400 * np.exp(-((X - east[0]) ** 2 + (Y - east[1]) ** 2) / 2 / 200 ** 2), copy=4)[0]
    az, up = pp.skyline("moon", *here, height=5.0, azimuths=36, source=str(f), reach=3000)
    r = np.linspace(1000, 1500, 200)
    slope = np.degrees(np.arctan2(400 * np.exp(-(r - 1500) ** 2 / 2 / 200 ** 2) - 5 - r ** 2 / 2 / R, r)).max()
    assert az[9] == 90 and abs(up[9] - slope) < 0.1 and up.argmax() == 9
    level = -np.degrees(np.sqrt(2 * 5 / R))                                                     # the horizon of smooth ground
    assert np.all(np.abs(up[18:] - level) < 0.02)
    one = pp.skyline("moon", *here, height=5.0, azimuths=[90.0], source=str(f), reach=3000)[1]
    assert abs(one[0] - up[9]) < 1e-9


def test_a_fine_map_in_the_middle_of_a_coarse_one(tmp_path):
    here = PLACE["polar"]
    to_map = MapProjection(dict(keys=MAPS["polar"])).to_map
    (e, _), (n, m) = ([float(v) for v in to_map(*pp.travel("moon", here, a, d))] for a, d in ((90.0, 300.0), (0.0, 4000.0)))
    _, f = (float(v) for v in to_map(*pp.travel("moon", here, 90.0, 300.0)))

    def near(X, Y):                                                                             # a hill of 30 m close by
        return 30 * np.exp(-((X - e) ** 2 + (Y - f) ** 2) / 2 / 40 ** 2)

    def far(X, Y):                                                                              # another 400 m high, 4 km away; this map lacks the first and lies 37 m too low
        return -37 + 400 * np.exp(-((X - n) ** 2 + (Y - m) ** 2) / 2 / 300 ** 2)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    fine, coarse = str(made(tmp_path / "a", "polar", step=10.0, n=160, height=near)[0]), str(made(tmp_path / "b", "polar", step=80.0, n=160, height=far)[0])
    look = dict(height=5.0, azimuths=36, reach=6000)
    both, alone = pp.skyline("moon", *here, source=[fine, coarse], **look)[1], pp.skyline("moon", *here, source=coarse, **look)[1]
    assert abs(both[9] - 5.0) < 0.5 and alone[9] < 0                                            # the near hill is in the fine map alone
    assert abs(both[0] - alone[0]) < 0.1 and both[0] > 5                                        # and the far one in the other, at the right height
    level = -np.degrees(np.sqrt(2 * 5 / R))
    assert np.all(np.abs(both[18:30] - level) < 0.05)
    with pytest.raises(ValueError):
        pp.skyline("moon", *here, source=[fine, "no such map"], **look)


def test_a_map_that_lies_beside_its_true_place(tmp_path, monkeypatch):
    """The 1 m map of Pathfinder's landing place on Mars is 1.5 km off; the hills of a coarser map show it."""
    here, P = PLACE["equirectangular"], MapProjection(dict(keys=MAPS["equirectangular"]))
    (x, y), rng = (float(v) for v in P.to_map(*here)), np.random.default_rng(4)
    hills = [(x + 900.0, y, 150.0, 250.0)] + [(x + a, y + b, h, s) for a, b, h, s in zip(*rng.uniform([[-9e3]] * 2 + [[20], [200]], [[9e3]] * 2 + [[120], [500]], (4, 60)))]

    def ground(X, Y):
        return sum(h * np.exp(-((X - a) ** 2 + (Y - b) ** 2) / 2 / s ** 2) for a, b, h, s in hills)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    fine = str(made(tmp_path / "a", "equirectangular", step=50.0, n=160, height=lambda X, Y: 55 + ground(X - 1300.0, Y + 750.0))[0])
    coarse = str(made(tmp_path / "b", "equirectangular", step=200.0, n=160, height=ground)[0])
    fit = pp.locate_on_map("moon", *here, fine, reference=coarse)
    assert abs(fit.east - 1300) < 30 and abs(fit.north + 750) < 30 and fit.match > 0.95 and fit.other < 0.8
    right, beside = (pp.fetch_heights("moon", *q, 2400, spacing=50, source=fine) for q in ((fit.lat, fit.lon), here))
    true = pp.fetch_heights("moon", *here, 2400, spacing=50, source=coarse)
    off = [np.std(q.z - true.z) for q in (right, beside)]
    assert off[0] < 6 and off[1] > 25
    look, r, az = dict(height=5.0, azimuths=36, reach=8000.0), np.arange(50.0, 8000, 25), np.radians(np.arange(0, 360, 10.0))[:, None]
    up = np.degrees(np.arctan2(ground(x + r * np.sin(az), y + r * np.cos(az)) - ground(x, y) - 5 - r ** 2 / 2 / R, r)).max(1)
    placed, unplaced = (pp.skyline("moon", *here, source=[s, coarse], **look)[1] for s in ((fine, fit.lat, fit.lon), fine))
    assert np.std(placed - up) < 0.5 and np.std(unplaced - up) > 1.5
    monkeypatch.setattr(pp, "HEIGHT_MAPS", {"rest": pp.HeightMap("moon", 200.0, coarse, "the whole Moon", "nobody")})      # None: the maps of the package
    assert np.allclose(pp.skyline("moon", *here, source=[(fine, fit.lat, fit.lon), None], **look)[1], placed)
    assert pp.locate_on_map("moon", *here, fine) == fit
    hills[:] = [(x, y, 1.0, 4000.0)]
    flat = str(made(tmp_path / "a", "equirectangular", step=50.0, n=160, height=ground)[0])
    with pytest.warns(RuntimeWarning, match="too flat"):
        pp.locate_on_map("moon", *here, flat, reference=coarse)


def test_place_on_a_narrow_map_of_a_steep_slope(tmp_path):
    """Near the edge of a map the mean height around a place is that of one side only. On a slope this looked like hills of its own, and moved the place."""
    here = PLACE["equirectangular"]
    x, y = (float(v) for v in MapProjection(dict(keys=MAPS["equirectangular"])).to_map(*here))

    hills = np.random.default_rng(3).uniform([-5000, -5000, -40, 150], [5000, 5000, 40, 400], (150, 4))

    def ground(X, Y):
        return 0.3 * (X - x) + sum(h * np.exp(-((X - x - a) ** 2 + (Y - y - b) ** 2) / w ** 2) for a, b, h, w in hills)
    (tmp_path / "strip").mkdir()
    whole = str(made(tmp_path, "equirectangular", step=50.0, n=200, height=ground)[0])
    strip = str(made(tmp_path / "strip", "equirectangular", step=50.0, n=200,
                     height=lambda X, Y: np.where(np.abs(X - x - 400) < 2000, ground(X - 300, Y + 200), np.nan))[0])
    fit = pp.locate_on_map("moon", *here, strip, reference=whole, reach=1000)
    assert abs(fit.east - 300) < 15 and abs(fit.north + 200) < 15 and fit.match > 0.85 and fit.other < 0.5
    empty = str(made(tmp_path / "strip", "equirectangular", step=50.0, height=lambda X, Y: np.where(np.abs(X - x) < 300, ground(X, Y), np.nan))[0])
    with pytest.raises(ValueError, match="too few heights"):
        pp.locate_on_map("moon", *here, empty, reference=whole, reach=1000)


def test_gaps_of_a_map_are_filled_from_the_ground_around(tmp_path, monkeypatch):
    """Before, they became pits as deep as the lowest ground in the area."""
    here = PLACE["equirectangular"]
    x, y = (float(v) for v in MapProjection(dict(keys=MAPS["equirectangular"])).to_map(*here))

    def ground(X, Y):
        return 300 + 0.1 * (X - x) + 50 * np.cos((X - x) / 400) * np.cos((Y - y) / 500)
    (tmp_path / "whole").mkdir()
    gap = made(tmp_path, "equirectangular", height=lambda X, Y: np.where(np.hypot(X - x - 300, Y - y + 200) < 120, np.nan, ground(X, Y)))[0]
    whole = made(tmp_path / "whole", "equirectangular", height=ground)[0]
    with pytest.warns(RuntimeWarning, match="no heights at 3 %"):
        t = pp.fetch_heights("moon", *here, 1600, spacing=20, source=str(gap))
    off = t.z - pp.fetch_heights("moon", *here, 1600, spacing=20, source=str(whole)).z
    assert 0.1 < np.abs(off).max() < 6 and np.mean(off == 0) > 0.95                             # a pit would be 150 m deep
    with pytest.warns(RuntimeWarning, match="no heights"):
        line, full = (pp.fetch_profile("moon", here, azimuth=123.7, length=700, spacing=20, source=str(f))[1] for f in (gap, whole))
    assert 0.1 < np.abs(line - full).max() < 20
    inside = pp.travel("moon", here, 123.7, 360)
    with pytest.raises(ValueError, match="no height at this place"):
        pp.skyline("moon", *inside, source=str(gap), azimuths=4, reach=500)
    with pytest.raises(ValueError, match="no heights here"):
        pp.fetch_heights("moon", *inside, 60, spacing=20, source=str(gap))
    (tmp_path / "rest").mkdir()                                                                 # maps of the package: the coarser one goes on in the gap
    rest = made(tmp_path / "rest", "equirectangular", step=100.0, height=lambda X, Y: 37 + ground(X, Y))[0]
    monkeypatch.setattr(pp, "HEIGHT_MAPS", {"fine": pp.HeightMap("moon", 20.0, str(gap), "here", "A"), "rest": pp.HeightMap("moon", 100.0, str(rest), "the whole Moon", "B")})
    t = pp.fetch_heights("moon", *here, 1600, spacing=20)
    off = t.z - pp.fetch_heights("moon", *here, 1600, spacing=20, source=str(whole)).z
    assert np.abs(off).max() < 0.2 and t.source == "A; B"
    assert np.abs(pp.fetch_profile("moon", here, azimuth=123.7, length=700, spacing=20)[1] - full).max() < 0.2
    assert abs(pp.fetch_heights("moon", *inside, 60, spacing=20).elevation_at_origin - 37 - sample_map(whole, *inside)) < 0.2


def test_wrong_heights_in_the_middle_of_an_area(tmp_path, monkeypatch):
    """A false hill that does not reach the corners of the area. The map is still used around it, and the coarser one in its place."""
    here = PLACE["equirectangular"]

    def ground(X, Y):
        return 40 * np.sin(X / 900) + 30 * np.cos(Y / 700)
    (tmp_path / "rest").mkdir()
    true, P = made(tmp_path, "equirectangular", step=20.0, height=ground)[:2]
    rest = made(tmp_path / "rest", "equirectangular", step=100.0, height=ground)[0]
    z = pp.fetch_heights("moon", *here, 3000, spacing=20, source=str(true))
    x0, y0 = P.to_map(*here)
    (tmp_path / "bad").mkdir()
    bad = made(tmp_path / "bad", "equirectangular", step=20.0, height=lambda X, Y: ground(X, Y) + 200 * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / 150 ** 2))[0]

    def wrong(name, lat, lon):
        X, Y = P.to_map(np.asarray(lat, float), np.asarray(lon, float))
        return (name == "fine") & (np.hypot(X - x0, Y - y0) < 500)
    monkeypatch.setattr(pp, "HEIGHT_MAPS", {"fine": pp.HeightMap("moon", 20.0, str(bad), "here", "A"), "rest": pp.HeightMap("moon", 100.0, str(rest), "the whole Moon", "B"),
                                            "elsewhere": pp.HeightMap("moon", 50.0, str(made(tmp_path, "polar", step=50.0)[0]), "the pole", "C")})
    monkeypatch.setattr(pp, "_wrong", wrong)
    t = pp.fetch_heights("moon", *here, 3000, spacing=20)
    assert np.abs(t.z + t.elevation_at_origin - z.z - z.elevation_at_origin).max() < 1 and t.source == "A; B"
    line, full = (pp.fetch_profile("moon", pp.travel("moon", here, 250.0, 1400), azimuth=70.0, length=2800, spacing=20, source=q)[1] for q in (None, str(true)))
    assert np.abs(line - full).max() < 1
    small, full = (pp.fetch_heights("moon", *here, 600, spacing=20, source=q) for q in (None, str(true)))    # wrong everywhere: all of it from the other map
    assert small.source == "B" and np.abs(small.z + small.elevation_at_origin - full.z - full.elevation_at_origin).max() < 1


def test_wrong_areas_of_the_200_m_map_of_mars(monkeypatch):
    """That map shows false hills in strips, as in Gusev crater, and on smooth land, as where Pathfinder and Opportunity landed."""
    gusev, jezero = (-14.57, 175.48), (18.9, 77.45)
    assert pp._wrong("mars-200m", [gusev[0], 19.1, -1.95], [gusev[1], 326.75, -5.53]).all() and not pp._wrong("mars-463m", *gusev)
    assert not pp._wrong("mars-200m", [jezero[0], -4.59, 18.4, 68.22], [jezero[1], 137.44, 226.6, 234.25]).any()
    assert 0.02 < json.loads((Path(pp.__file__).parent / "data" / "mars_200m_wrong.json").read_text())["share"] < 0.4
    monkeypatch.setattr(pp, "_info", lambda name: name)
    monkeypatch.setattr(pp, "_covered", lambda info, lat, lon: np.full(np.shape(lat), info in ("mars-200m", "mars-463m")))
    assert pp._choose(pp.MARS, *gusev, None, None) == "mars-463m" and pp._choose(pp.MARS, *jezero, None, None) == "mars-200m"
    with pytest.warns(RuntimeWarning, match="do not exist"):
        assert pp._choose(pp.MARS, *gusev, None, "mars-200m") == "mars-200m"
    lat = np.array([gusev[0], jezero[0]])
    monkeypatch.setattr(pp, "coarser_copy", lambda src, info, spacing: info)
    monkeypatch.setattr(pp, "sample_map", lambda src, lat, lon, *a, **k: np.ones(np.shape(lat)))
    assert np.isnan(pp._heights("mars-200m", lat, [gusev[1], jezero[1]], None, None, True, given=False)).tolist() == [True, False]
    assert np.all(pp._heights("mars-200m", lat, [gusev[1], jezero[1]], None, None, True) == 1)


def test_profiles_and_terrains_from_a_map(tmp_path):
    f, P, height, _ = made(tmp_path, "polar")
    here = PLACE["polar"]
    x, z = pp.fetch_profile("moon", here, azimuth=50.0, length=900, spacing=20, source=str(f))
    assert len(x) == 46 and x[-1] == 900 and np.allclose(z, height(*P.to_map(*pp.travel("moon", here, 50.0, x))), atol=2e-3)
    end = pp.travel("moon", here, 50.0, 900.0)
    x2, z2 = pp.fetch_profile("moon", here, end, spacing=20, source=str(f))
    assert abs(x2[-1] - 900) < 1e-3 and np.allclose(z2, z, atol=1e-3)
    ter = pp.fetch_heights("moon", *here, 800, spacing=20, source=str(f))
    assert ter.z.shape == (41, 41) and ter.radius is None and ter.material == "lunar-regolith" and ter.height(0.0, 0.0) == 0
    lat, lon = pp.travel("moon", here, 90.0, 300.0)                                             # x points east
    drop = 300.0 ** 2 / 2 / R
    assert abs(float(ter.height(300.0, 0.0)) - float(sample_map(f, lat, lon) - ter.elevation_at_origin) + drop) < 2e-3
    level = pp.fetch_heights("moon", *here, 800, spacing=20, source=str(f), flat=False)
    assert abs(level.radius - R - level.elevation_at_origin) < 1e-6 and abs(float(level.height(300.0, 0) - ter.height(300.0, 0)) - drop) < 2e-3
    with pytest.raises(ValueError):
        pp.fetch_profile("moon", here, azimuth=0.0, length=100, source="no such map")
    with pytest.raises(ValueError):
        pp.fetch_profile("earth", (0, 0), azimuth=0.0, length=100)
    with pytest.raises(ValueError):
        pp.fetch_heights("venus", 0, 0, 100)


def test_worlds():
    assert abs(pp.MOON.horizon(10) - math.sqrt(2 * R * 10)) < 1 and 8100 < pp.MARS.horizon(10) < 8400 and 12900 < pp.EARTH.horizon(10) < 13300
    assert abs(pp.EARTH.effective_radius / pp.EARTH.radius - 4 / 3) < 0.05 and pp.MOON.effective_radius == R
    assert abs(pp.MARS.day - 88642.66) < 1 and abs(pp.MOON.day / 86400 - 27.3217) < 1e-3


def test_soils():
    soil = pp.lunar_soil(8)
    e = np.asarray(soil.permittivity(1e9))
    assert abs(e[0] - 1.919 ** 1.1 * (1 - 1j * 10 ** (0.038 * 8 + 0.312 * 1.1 - 3.26))) < 1e-9
    assert np.all(np.diff(e.real) > 0) and 2.0 < e[0].real < 2.1 and abs(e[-1] - 1.919 ** 1.7977 * (1 - 1j * 10 ** (0.038 * 8 + 0.312 * 1.7977 - 3.26))) < 1e-4
    assert pp.lunar_soil(20).permittivity(1e9)[-1].imag < 2.5 * e[-1].imag                      # titanium and iron absorb
    te, _ = soil.reflection(1e6, np.array([90.0]))                                              # waves much longer than the layers see only the deep soil
    n = np.sqrt(e[-1])
    assert abs(abs(te[0]) - abs((1 - n) / (1 + n))) < 2e-3
    te, _ = soil.reflection(60e9, np.array([90.0]))                                             # short ones the loose dust on top
    n = np.sqrt(e[0])
    assert abs(abs(te[0]) - abs((1 - n) / (1 + n))) < 0.002
    assert len(pp.lunar_soil(rock=5.0).permittivity(1e9)) == len(e) + 1
    with pytest.raises(ValueError):
        pp.lunar_soil(rock=0.2)
    mars = pp.martian_soil().permittivity(1e9)[-1]
    assert mars.real == 3.6 and abs(mars.imag + 3.6 * 0.0087) < 1e-9 and len(pp.martian_soil(rock=3.0).permittivity(1e9)) == 2


def test_three_sources_of_the_loss_of_lunar_soil():
    def tan(fc, *a, **k):
        e = pp.lunar_soil(*a, **k).permittivity(fc)[-1]
        return -e.imag / e.real
    assert 0.0032 < tan(500e6) < 0.0044                                                         # the radar of Chang'E-4 (arXiv:2203.02840)
    high, plains = ([tan(f, model="radiometer", titanium=t) for f in (3e9, 7.8e9, 19.35e9, 37e9)] for t in (None, 6.7))
    assert np.all(np.diff(high) > 0) and 0.006 < high[0] < high[-1] < 0.0125 and np.all(np.diff(plains) < 0) and 0.012 < plains[-1] < plains[0] < 0.016
    assert tan(1e9, 19, model="itu") == pytest.approx(0.0115, abs=0.0005) and tan(37e9, 19, model="itu") > 0.4
    assert len(pp.lunar_soil(model="itu", rock=5.0).permittivity(1e9)) == 18
    with pytest.raises(ValueError):
        pp.lunar_soil(model="cheese")


def test_rock_of_a_lava_tube():
    moon, mars = pp.rock("moon"), pp.rock("mars", density=3.2)
    e, m = moon.permittivity(450e6)[0], mars.permittivity(675e6)[0]
    assert e.real == pytest.approx(1.919 ** 3) and -e.imag / e.real == pytest.approx(0.0052, abs=1e-4)
    # Perseverance's radar found 2.6 +- 0.3 dB/m at 675 MHz
    assert 8.686 * math.pi * 675e6 / 299792458.0 * math.sqrt(m.real) * -m.imag / m.real == pytest.approx(2.6, abs=0.3)
    te, tm = pg.get_material(moon.material("wall of a lava tube")).surface.ground.reflection(1e9, np.array([90.0]))
    n = np.sqrt(moon.permittivity(1e9)[0])
    assert te[0] == pytest.approx((1 - n) / (1 + n)) and abs(tm[0]) == pytest.approx(abs(te[0]))
    with pytest.raises(ValueError):
        pp.rock("earth")


def test_regolith_is_a_material_for_rays():
    assert pg.get_material("lunar-regolith") is pp.regolith("moon") and pg.get_material("martian-regolith") is pp.regolith("mars")
    sc = pg.Scene()
    sc.ground_material = pg.get_material("lunar-regolith")
    p = RayTracer(sc, max_depth=1).trace([0, 0, 10.0], [[60.0, 0, 2.0]], 2.4e9)
    te, _ = pp.lunar_soil().reflection(2.4e9, np.array([math.degrees(math.atan2(12, 60))]))
    way = math.hypot(12, 60)
    assert p.valid[0].sum() == 2 and abs(abs(p.a[0, 1, 1, 1]) / (C / 2.4e9 / (4 * math.pi * way)) / abs(te[0]) - 1) < 1e-3


def test_air_and_dust_of_mars():
    air = pp.mars_air()
    gas = air.parts[0].parts(32e9)
    assert abs(gas["carbon_dioxide"] - 1.15e8 * 32 ** 2 * (6.1 / 1013.25) ** 2 / 210 ** 5) < 1e-9 and gas["carbon_dioxide"] < 2e-5
    assert max(gas["oxygen"], gas["water"]) < 1e-6 and abs(air.loss_db(32e9) * 1000 / sum(gas.values()) - 1) < 1e-3
    assert 0.3 < air.parts[0].parts(183.31e9)["water"] < 1.5                                    # the water line
    calm, storm, dark = (pp.mars_dust(*v).loss_db(32e9) * 1000 for v in ((0.5, 1.5), (8.5, 4.1), (8.5, 4.1, 1.55 - 6.3j)))
    assert 1e-6 < calm < 4e-6 and 30 < storm / calm < 70 and 30 < dark / storm < 80
    grains = 0.5 / 11100 / (2.7 * math.pi * 1.5e-6 ** 2)                                        # small grains: absorption by their volume
    e = 1.919 ** 3.0 * (1 - 1j * 10 ** (0.038 * 19 + 0.312 * 3 - 3.26))
    k = 2 * math.pi * 32e9 / C
    absorbed = grains * 4 * math.pi * k * 1.5e-6 ** 3 * (-((e - 1) / (e + 2)).imag) * 10 / math.log(10) * 1000
    assert abs(calm / absorbed - 1) < 0.15


def test_temperatures_of_the_ground_and_the_sky():
    hour, depth, T = pp.lunar_temperature(0.0)
    assert T.shape == (24, len(depth)) and 375 < T[12, 0] < 395 and 90 < T[5, 0] < 102        # noon, and before the sun rises
    assert np.ptp(T[:, -1]) < 0.5 and 245 < T[0, -1] < 265                                     # deep down day and night are the same
    for lat, mean in ((60, (170.4, 190.9, 192.4, 195.7)), (-85, (99.4, 101.8, 103.3, 107.9)), (88, (77.5, 78.7, 80.2, 84.9))):      # after 700 lunar days in a row
        T = pp.lunar_temperature(lat)[2].mean(0)
        assert T[[0, 8, 16, 24]] == pytest.approx(mean, abs=0.15)
        k = 3.4e-3 * (1 + 2.7 * (T[22] / 350) ** 3)
        assert (T[23] - T[21]) / (depth[23] - depth[21]) == pytest.approx(0.018 / k, rel=0.03)      # the heat from inside passes
    day, night = (pp.ground_temperature(1.4e9, "moon", 0.0, h) for h in (12, 0))
    assert abs(day - night) < 12 and 230 < day < 262                                           # long waves come from there
    assert pp.ground_temperature(90e9, "moon", 0.0, 13) - pp.ground_temperature(90e9, "moon", 0.0, 5) > 50
    assert pp.ground_temperature(1.4e9, "moon", 80.0) < day - 60
    assert abs(pp.ground_temperature(8e9, "mars", surface=215.0) - 215 * (1 - ((3.6 ** 0.5 - 1) / (3.6 ** 0.5 + 1)) ** 2)) < 0.1
    assert abs(pp.sky_temperature(408e6) - 27.925) < 1e-3 and pp.sky_temperature(408e6, 90) > 50 and pp.sky_temperature(20e9) < 2.74
    half = pp.antenna_temperature(1.4e9, "moon", 0.5)
    assert abs(half - 0.5 * (day + pp.sky_temperature(1.4e9))) < 0.5


def test_the_moon_as_radio_telescopes_see_it():
    for fc, lat, hour, e in ((1.4e9, 0, 12, 90), (8.4e9, 40, 3, 50), (32e9, 70, 14, 30), (90e9, 20, 13, 70)):         # the table against the sum over the layers
        assert pp.moon_brightness(fc, lat, hour, e) == pytest.approx(pp.ground_temperature(fc, "moon", lat, hour, elevation=e), abs=5)
    r, turn = np.sqrt((np.arange(20) + 0.5) / 20)[:, None], (np.arange(40) + 0.5) / 40 * 2 * np.pi
    x, y = r * np.cos(turn), r * np.sin(turn)
    lat = np.arcsin(y)
    lon, up = np.degrees(np.arcsin(np.clip(x / np.cos(lat), -1, 1))), np.degrees(np.arccos(r)) * np.ones(40)
    # whole disc, mean over the month: Krotikov and Pelyushenko 1987 (Table 2 of arXiv:1312.5956), Zhang et al. 2012 at 1.4 GHz
    for ghz, kelvin in ((100, 210), (75, 211), (37, 214), (19, 215), (9.4, 217), (3.1, 221), (1.5, 224), (1.0, 226), (1.4, 233)):
        ours = np.mean([pp.moon_brightness(ghz * 1e9, np.degrees(lat), h + lon / 15, up).mean() for h in range(0, 24, 2)])
        assert ours == pytest.approx(kelvin, rel=0.06 if ghz == 1.4 else 0.03)


def test_the_planets_as_radio_telescopes_see_them():
    au = 1.495978707e11
    assert 176 < pp.disc_temperature("mars", 8.42e9, 1.666 * au) < pp.disc_temperature("mars", 8.42e9) < pp.disc_temperature("mars", 8.42e9, 1.381 * au) < 197
    assert pp.disc_temperature("venus", 8.42e9) == pytest.approx(625, abs=1) and pp.disc_temperature("jupiter", 93.3e9) == 173.5
    assert pp.disc_temperature("mars", 32e9, np.array([1.4, 1.6]) * au).shape == (2,)
    with pytest.raises(ValueError, match="no measured temperature"):
        pp.disc_temperature("moon", 8.42e9)


def test_satellites_around_the_moon_and_mars():
    assert abs(orbit_period(altitude_m=100e3, body="moon") / 60 - 117.8) < 0.3                 # the command modules of Apollo took two hours
    assert abs(orbit_period(semi_major_axis_m=20428e3, body="mars") - pp.MARS.day) < 60       # a stationary orbit
    c = Constellation.custom(altitude_m=17038e3, body="mars")
    lat, lon, alt = c.ground_track(np.linspace(0, 86400, 9))
    assert np.ptp(np.unwrap(np.radians(lon[0]))) < 0.01 and np.allclose(alt, 17038e3, rtol=1e-4)
    w = Constellation.walker_delta(400e3, 60.0, 3, 4, body="mars")
    assert w.n_sat == 12 and np.allclose(w.altitude, 400e3) and abs(np.linalg.norm(w.eci(0.0)[0, 0]) - pp.MARS.radius - 400e3) < 1
    with pytest.raises(ValueError):
        w + Constellation.custom(altitude_m=400e3)
    r = lunar_relays()
    assert [round(t / 3600, 1) for t in r.orbit_period()] == [30.0, 24.0, 13.2, 6.0] and np.all(r.altitude - r.semi_major_axis * r.eccentricity > 600e3)
    v = r.ue_perspective(-89.45, -137.3, times=np.arange(0, 10 * 86400, 1800.0))
    assert v["visible"].any(0).mean() > 0.95 and v["visible"][:3].mean() > 0.6                 # made for the south pole
    assert lunar_relays(["LNSS"]).n_sat == 1


def test_the_sky_over_flat_ground():
    """Pattern of an antenna 2 m above flat ground: direct and mirrored wave."""
    soil = fw.LayeredGround([(3.0 - 0.02j, None)])
    w = fw.TerrainWave(np.array([-20.0, 3000.0]), np.zeros(2), 1e9, 2.0, ground=soil, detail=0.2, length=3000.0)
    el = np.array([1.0, 3.0, 10.0, 30.0, 60.0, 80.0])
    te, tm = soil.reflection(1e9, el)
    turn = np.exp(-2j * 2 * np.pi * 1e9 / C * 2.0 * np.sin(np.radians(el)))
    for pol, r in (("vertical", tm), ("horizontal", te)):
        assert np.max(np.abs(np.abs(w.sky(el, pol)) - np.abs(1 + r * turn))) < 0.02
    far = w.beyond(1e6 * np.cos(np.radians(el)), 1e6 * np.sin(np.radians(el)))
    assert np.max(np.abs(np.abs(far[0]) - np.abs(1 + tm * turn))) < 0.02


def test_a_relay_satellite_over_hills():
    from test_landscape import hills, on, total
    ter = hills(rms=8.0, scale=120.0, size=2400.0, step=8.0)
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    tx = on(ter, [-1100, 300, 60.0])[0]
    rx = on(ter, [900, -200, 2.0], [1000, 500, 2], [600, 900, 2], [700, 0, 2])
    a, b = (RayTracer(sc, terrain_waves=dict(afar=v)).trace(tx, rx, 1e9) for v in (False, True))
    assert a.los().tolist() == b.los().tolist() == [True, False, False, True]
    for i in range(4):
        free = C / 1e9 / (4 * np.pi * np.linalg.norm(rx[i] - tx))
        assert abs(abs(total(a, i)[0, 0]) - abs(total(b, i)[0, 0])) < 0.02 * free             # solved from either end
        assert np.allclose(a.delay[i, a.valid[i]], b.delay[i, b.valid[i]], atol=1e-11)
        assert np.allclose(a.dod[i, a.valid[i]], b.dod[i, b.valid[i]], atol=2e-3) and np.allclose(a.doa[i, a.valid[i]], b.doa[i, b.valid[i]], atol=2e-3)
    away = 5e6 * np.array([math.cos(0.3), math.sin(0.3), 0.02])
    p = RayTracer(sc, terrain_waves=True).trace(away, rx, 2.2e9)
    free = C / 2.2e9 / (4 * np.pi * 5e6)
    level = np.array([20 * np.log10(abs(total(p, i)[0, 0]) / free) for i in range(4)])
    assert p.kind[p.los(), 0].tolist() == [KIND_LOS] * int(p.los().sum()) and np.all(level < 7) and (level[~p.los()] < -5).all()


def test_satellites_rise_and_set():
    x = np.arange(-3000, 3001, 50.0)
    X, Y = np.meshgrid(x, x)
    ter = Terrain(x, x, -(X ** 2 + Y ** 2) / (2 * R), curve=R, material="lunar-regolith")       # a smooth moon
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    rx = np.array([[0.0, 0, 2.0], [0, 0, 100.0]])
    c = lunar_relays(["LCRNS"])
    t = np.arange(0, 30 * 3600, 7200.0)
    pos = ecef_to_enu(c.ecef(t), -89.45, -137.3, 0.0, R)[0]
    el = np.degrees(np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1)))
    rt = RayTracer(sc, terrain_waves=True)
    seen = np.array([rt.trace(p, rx, 3e8).valid.any(1) for p in pos])
    assert 0.5 < seen[:, 0].mean() < 0.95 and np.array_equal(seen[np.abs(el) > 0.5, 0], el[np.abs(el) > 0.5] > 0)
    low = 5e6 * np.array([math.cos(math.radians(0.4)), 0.0, -math.sin(math.radians(0.4))])        # from a tower the horizon is 0.6 degrees lower
    assert rt.trace(low, rx, 3e8).valid.any(1).tolist() == [False, True]


def test_dust_by_mass_and_the_whole_air():
    # JPL Publication 02-5: 0.4 g/m3 over 10 km at 32 GHz with 1.55 - 6.3j gives some dB; basalt takes 50 times less
    lossy, basalt = (pp.dust_cloud(0.4, e).loss_db(32e9) * 1e4 for e in (1.55 - 6.3j, None))
    assert 3 < lossy < 5 and 40 < lossy / basalt < 70
    storm = pp.mars_zenith_loss_db(32e9, optical_depth=8.5, radius_um=4.1)
    assert 1e-5 < storm["gas"] < 1e-3 and 5e-4 < storm["dust"] < 2e-3
    assert pp.mars_zenith_loss_db(32e9, 30)["gas"] == pytest.approx(2 * pp.mars_zenith_loss_db(32e9)["gas"])


def test_clouds_and_snow_of_mars():
    q = pp.mars_clouds(32e9, water_ice=5, snow=1, frost=1)
    assert q["water_ice"] == pytest.approx(6.5e-6, rel=0.02) and q["snow"] == pytest.approx(5.4e-4, rel=0.02)     # small spheres by hand: 3 k V Im((e - 1) / (e + 2))
    assert q["frost"] == pytest.approx(20 * math.log10(math.e) * math.pi * 32e9 / C * math.sqrt(2.26) * 0.005, rel=1e-4)
    low = pp.mars_clouds(32e9, elevation_deg=30)
    assert low["snow"] == pytest.approx(2 * q["snow"]) and low["frost"] == 0


def test_carbon_monoxide_on_mars():
    # peak of the line at 115.27 GHz from the rate at which the molecule radiates: A = 7.203e-8 per s (Leiden database), g = 3 and 1
    h, k, T, nu = 6.62607015e-34, 1.380649e-23, 210.0, 115.2712e9
    share = 1 / sum((2 * J + 1) * math.exp(-h * 57.636e9 * J * (J + 1) / (k * T)) for J in range(50))
    strength = (C / nu) ** 2 / (8 * math.pi) * 3 * 7.203e-8 * share * (1 - math.exp(-h * nu / (k * T)))
    wide = 2.9e6 * 6.1 * (296 / T) ** 0.75
    peak = 4342.9 * 610 * 580e-6 / (k * T) * strength / (math.pi * wide)
    at = pp.mars_air().parts[0].parts
    assert at(nu)["carbon_monoxide"] == pytest.approx(peak, rel=0.02)
    assert at(230.538e9)["carbon_monoxide"] > 1 > 1e3 * at(240e9)["carbon_monoxide"] and at(32e9)["carbon_monoxide"] < 1e-8
    assert 1.9 < pp.mars_zenith_loss_db(150e9, height=-4500)["gas"] / pp.mars_zenith_loss_db(150e9, height=-600)["gas"] < 2.2     # carbon dioxide: the square of the pressure


def test_pressure_on_mars():
    # Curiosity in Gale crater measured about 7.3 to 9.3 hPa over the year, InSight about 6.3 to 8 hPa
    year = [pp.mars_pressure(-4500, s) for s in range(0, 360, 5)]
    assert min(year) == pytest.approx(7.3, abs=0.3) and max(year) == pytest.approx(9.3, abs=0.3)
    assert abs(5 * int(np.argmin(year)) - 150) <= 10 and abs(5 * int(np.argmax(year)) - 255) <= 10
    assert pp.mars_pressure(-1200) == pytest.approx(6.1, abs=0.05) and pp.mars_pressure(0) == pytest.approx(5.477)
    # the mean over the year, in equal times, is the mean
    d = [pp.mars_pressure(0, s) for s in np.linspace(0, 360, 721)[:-1]]
    assert abs(np.mean(d) / 5.477 - 1) < 0.03


def test_loose_rocks_as_roughness():
    share, D = 0.19, np.linspace(0, 40, 400001)                      # Pathfinder; area by diameter, each rock half a ball
    q = 1.79 + 0.152 / share
    area = share * q * np.exp(-q * D) * D[1]
    assert pp.rock_roughness(share) == pytest.approx(math.sqrt((D ** 2 / 8 * area).sum() - (D / 3 * area).sum() ** 2), rel=1e-3)
    assert pp.rock_roughness(0) == 0 and pp.rock_roughness(0.005) < 0.002 < pp.rock_roughness(0.07) < pp.rock_roughness(0.19) == pytest.approx(0.08, abs=0.001)
    with pytest.raises(ValueError):
        pp.rock_roughness(1.2)
    # over flat ground the mirrored wave of a link at 26 GHz disappears, at 0.4 GHz it stays
    x, z = np.array([0, 100.0, 200, 300, 400]), np.zeros(5)
    for fc, least, most in ((26e9, 0.0, 0.5), (0.4e9, 0.95, 1.05)):
        swing = [np.ptp(fw.TerrainWave(x, z, fc, 10.0, ground=pp.martian_soil(), roughness=r).loss_db(np.linspace(100, 110, 200), 2.0)) for r in (0, pp.rock_roughness(0.07))]
        assert least < swing[1] / swing[0] < most


def test_the_skyline_near_a_pole_reads_past_the_polar_map(monkeypatch):
    """A ridge outside the fine map of the south pole hides more than the ground on it, as the review of our Moon paper found."""
    read = []

    def heights(source, lat, lon, cache_dir, spacing=None, inside=False, given=True):
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        read.append(source)
        z = np.where(lat > -87.0, 6000.0, 0.0)                                              # high ground begins where the polar map ends
        return np.where((source == "moon-south-5m") & (lat > -87.0) & inside, np.nan, z)
    monkeypatch.setattr(pp, "_heights", heights)
    monkeypatch.setattr(pp, "_info", lambda name: name)
    monkeypatch.setattr(pp, "_covered", lambda info, lat, lon: (np.asarray(lat) < -87.0) if info == "moon-south-5m" else np.full(np.shape(lat), info == "moon-118m"))
    up = pp.skyline("moon", -88.0, 0.0, height=2.0, azimuths=[0.0, 180.0])[1]
    d = np.radians(1.0) * pp.MOON.radius                                                       # 30 km to the north, 5 degrees of latitude to the south
    assert up[0] == pytest.approx(np.degrees(np.arctan2((pp.MOON.radius + 6000) * np.cos(d / pp.MOON.radius) - pp.MOON.radius - 2, (pp.MOON.radius + 6000) * np.sin(d / pp.MOON.radius))), abs=0.1)
    assert up[1] < 0 and set(read) >= {"moon-south-5m", "moon-118m"}


def test_the_magnetic_rock_of_mars(monkeypatch):
    # the same model in the paper on the rover Zhurong (Du et al., Nature Astronomy 2023): 81 nT there with 55 nT flat, about 300 nT at InSight
    level = lambda lat: 3393.5e3 - (3396.19e3 - 19.99e3 * np.sin(np.radians(lat)) ** 2)      # noqa: E731, the sphere of the model over height 0
    b = 1e9 * pp.mars_field(25.066, 109.925, level(25.066))
    assert np.linalg.norm(b) == pytest.approx(81, rel=0.04) and np.hypot(b[0], b[1]) == pytest.approx(55, rel=0.04)
    assert 1e9 * np.linalg.norm(pp.mars_field(4.502, 135.623, level(4.502))) == pytest.approx(300, rel=0.06)
    grid = pp.mars_field(np.array([-54.0, 40.0])[:, None], np.array([-185.0, 0.0, 175.0]), 150e3)
    assert grid.shape == (2, 3, 3) and np.allclose(grid[:, 0], grid[:, 2])
    assert np.linalg.norm(grid[0, 2]) > 6e-7 and np.linalg.norm(grid[1], axis=-1).max() < 5e-8     # strong in the south near 180 degrees, weak in the north
    assert np.allclose(pp.mars_field(-54, 175), grid[0, 2])
    # a magnet in the middle of Mars along its axis: 2 g cos and g sin
    g, h = np.zeros((2, 5, 5))
    g[1, 0] = 1e-7
    monkeypatch.setattr(pp, "_mars_rock", lambda: (3.4e6, g, h))
    r = 3396190 - 19990 * 0.25 + 2e5
    assert np.allclose(pp.mars_field(30, 77, 2e5), 1e-7 * (3.4e6 / r) ** 3 * np.array([-math.cos(math.radians(30)), 0, -2 * 0.5]), atol=1e-14)
    # a field without sources: from the difference of the potential it must have no curl; here the sum over a small closed way around a place
    monkeypatch.undo()
    lat, lon = -40.0 + 0.5 * np.array([-1, 1, 1, -1]), 170.0 + 0.5 * np.array([-1, -1, 1, 1])
    side = np.linspace(0, 1, 41)
    total = 0.0
    for i in range(4):
        j = (i + 1) % 4
        la, lo = lat[i] + (lat[j] - lat[i]) * side, lon[i] + (lon[j] - lon[i]) * side
        level_r = 3396190 - 19990 * np.sin(np.radians(la)) ** 2
        f = pp.mars_field(la, lo, 3.55e6 - level_r)                                          # all points at the same distance from the middle
        ds_ = np.stack([np.gradient(np.radians(la)) * 3.55e6, np.gradient(np.radians(lo)) * 3.55e6 * np.cos(np.radians(la))], -1)
        w = np.r_[0.5, np.ones(39), 0.5]
        total += np.sum(w * np.sum(f[:, :2] * ds_, -1))
    assert abs(total) < 1e-4 * np.linalg.norm(f, axis=-1).max() * 4 * 59e3


def test_quiet_far_side():
    from propagon.fullwave.mie import sphere_dipole
    # places: Chang'e 4, the planned radio telescope LuSEE-Night, the south pole, the middle of the near side
    assert np.allclose(pp.beyond_edge([-45.4, -23.814, -90, 0], [177.6, 182.258, 0, 0]), [44.6, 66.1, 0, -90], atol=0.1)
    assert pp.beyond_edge(-45.4, 177.6) > pp.SHIELDED_ZONE > pp.beyond_edge(-75, 132.4)
    # width of the zone with 80 dB in the simulations of arXiv:2003.03468
    for fc, height, width in ((100e3, 0, 135.7), (100e3, 50e3, 111.6), (100e3, 100e3, 101.6), (1e6, 0, 162.6), (1e6, 50e3, 136.8), (10e6, 0, 172.1)):
        edge = pp.quiet_from(fc, 80, height, permittivity=8.82 - 0.297j)                 # the ground of that study
        assert 180 - 2 * edge == pytest.approx(width, abs=2.1)
        assert pp.shielding_db(fc, edge, height, permittivity=8.82 - 0.297j) == pytest.approx(80)
    # the exact field around a ball, from a small antenna as far away as the Earth
    a, away, b = pp.MOON.radius, 384400e3, np.array([4.0, 8, 12, 16, 20, 24])
    for height in (1.0, 5e3):
        for pol, up in (("vertical", (0, 1.0, 0)), ("horizontal", (0, 0, 1.0))):
            at = np.radians(b + np.degrees(np.arccos(a / away)))
            P, S = (a + height) * np.stack([np.cos(at), np.sin(at), 0 * at], 1), np.array([away, 0.0, 0.0])
            lost = -20 * np.log10(np.linalg.norm(sphere_dipole(a, 100e3, S, P, up, 7.0 - 0.2j), axis=1) * np.linalg.norm(P - S, axis=1))
            ours = pp.shielding_db(100e3, b, height, pol=pol)
            assert np.abs(ours - lost)[(lost > 20) & (lost < 110)].max() < 6
    # nothing is lost in view; shorter waves and level ones creep less; it works for Mars too
    assert pp.shielding_db(1e6, -10) == 0 and pp.shielding_db(1e6, 5, 100e3) == 0
    assert pp.shielding_db(1e6, 5) < pp.shielding_db(1e7, 5) and pp.shielding_db(1e6, 5) < pp.shielding_db(1e6, 5, pol="horizontal")
    assert pp.shielding_db(1e6, 5) < pp.shielding_db(1e6, 5, world="mars")


def test_single_wrong_points_of_a_world_map_are_left_out(tmp_path):
    keys = {**SPHERE, 3075: 17, 3078: 0.0, 3088: 0.0}
    n, step = 720, 2 * math.pi * R / 720
    lon, lat = np.meshgrid(-180 + (np.arange(n) + 0.5) / 2, 90 - (np.arange(n // 2) + 0.5) / 2)

    def height(lat, lon):
        return 1000 * np.sin(np.radians(3 * lat)) + 500 * np.cos(np.radians(lat)) ** 2 * np.cos(np.radians(2 * lon + 30))
    good, z = height(lat, lon), height(lat, lon)
    i, j = np.array([100, 200, 200, 352, 340]), np.array([300, 0, 719, 400, 10])                # two next to each other across 180 degrees, two near the pole
    z[i, j] += np.array([8000, -3000, -3000, 5000, -700])
    f = write_map(tmp_path / "world.tif", z, -n / 2 * step, n / 4 * step, step, keys, tile=48)
    la, lo = (np.add.outer(q, np.linspace(-0.6, 0.6, 7)) for q in (lat[i, j], lon[i, j]))
    want = height(la, lo)
    assert np.abs(sample_map(f, la, lo) - want).max(1).min() > 300                              # as they stand in the file
    got = sample_map(f, la, lo, spikes=250.0)
    assert np.abs(got - want).max() < 25
    for a, b, h in zip(la.ravel(), lo.ravel(), got.ravel()):                                    # alone as with the others
        assert abs(float(sample_map(f, a, b, spikes=250.0)) - h) < 1e-2
    clean = write_map(tmp_path / "clean.tif", good, -n / 2 * step, n / 4 * step, step, keys, tile=48)
    la, lo = np.random.default_rng(0).uniform(-55, 55, 200), np.random.default_rng(1).uniform(-180, 180, 200)
    assert np.allclose(sample_map(clean, la, lo, spikes=250.0), sample_map(clean, la, lo), atol=1e-2)


def test_wrong_points_in_a_polar_map_and_places_without_data(tmp_path):
    X, Y = np.meshgrid(np.linspace(-4000, 4000, 9), np.linspace(-4000, 4000, 9))
    P = MapProjection(dict(keys=MAPS["polar"]))
    c = (np.arange(120) + 0.5) * 100 - 6000
    z = 0.1 * c[None] + 0.2 * c[::-1, None]                                                     # a slope: the correction must not touch it
    good = write_map(tmp_path / "slope.tif", z, -6000, 6000, 100, MAPS["polar"], tile=48)
    assert np.allclose(sample_map(good, *P.to_latlon(X, Y), spikes=100.0), 0.1 * X + 0.2 * Y, atol=1e-2)
    z[59:61, 79] += 900                                                                         # two wrong points at about x = 1950, y = 0
    bad = write_map(tmp_path / "wrong.tif", z, -6000, 6000, 100, MAPS["polar"], tile=48)
    here = P.to_latlon(1950.0, 0.0)
    assert float(sample_map(bad, *here)) > 1000 and abs(float(sample_map(bad, *here, spikes=100.0)) - 195) < 15
