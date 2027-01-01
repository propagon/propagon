"""Terrain: GeoTIFF reader (synthetic files), terrain grids, buildings on the ground,
ray tracing over hills and ITU-R P.526 Bullington diffraction."""
import base64
import struct
import zlib

import numpy as np
import pytest

import propagon as pg
from propagon import terrain as T
from propagon.mesh import knife_edge_loss_db


def _lzw(data):
    """LZW after section 13 of the TIFF 6.0 specification."""
    table, following, width, known, codes = {bytes([i]): i for i in range(256)}, 258, 9, b"", [(256, 9)]
    for byte in data:
        if known + bytes([byte]) in table:
            known += bytes([byte])
            continue
        codes.append((table[known], width))
        table[known + bytes([byte])], known, following = following, bytes([byte]), following + 1
        width += following in (512, 1024, 2048)                       # wider codes as soon as entry 511, 1023 or 2047 is there
        if following == 4095:                                         # full: a new table
            codes.append((256, width))
            table, following, width = {bytes([i]): i for i in range(256)}, 258, 9
    codes += [(table[known], width), (257, width)]
    bits = "".join(f"{code:0{w}b}" for code, w in codes)
    size = -(-len(bits) // 8)
    return int(bits.ljust(8 * size, "0"), 2).to_bytes(size, "big")


def _write_geotiff(path, z, lon0, lat0, step, tiled=True, predictor=3, tile=16, lzw=False):
    """Tiny little-endian GeoTIFF writer (float32, DEFLATE or LZW, PixelIsPoint) for tests."""
    h, w = z.shape
    blocks, tw, th = [], (tile if tiled else w), (tile if tiled else h)
    for ty in range(0, h, th):
        for tx in range(0, w, tw):
            b = np.zeros((th, tw), np.float32)
            part = z[ty:ty + th, tx:tx + tw]
            b[:part.shape[0], :part.shape[1]] = part
            if predictor == 3:
                raw = b.astype(">f4").view(np.uint8).reshape(th, tw, 4).transpose(0, 2, 1).reshape(th, 4 * tw)
                raw = np.diff(np.c_[np.zeros((th, 1), np.uint8), raw].astype(np.int16), axis=1).astype(np.uint8)
                data = raw.tobytes()
            else:
                data = b.astype("<f4").tobytes()
            blocks.append(_lzw(data) if lzw else zlib.compress(data))
    entries = []
    extra = bytearray()
    base = 8

    def add(tag, typ, vals):
        entries.append((tag, typ, vals))
    add(256, 3, [w]); add(257, 3, [h]); add(258, 3, [32]); add(259, 3, [5 if lzw else 8]); add(277, 3, [1])  # noqa: E702
    add(317, 3, [predictor]); add(339, 3, [3])                                                  # noqa: E702
    add(322, 3, [tw]); add(323, 3, [th])                                                        # noqa: E702
    add(324, 4, [0] * len(blocks)); add(325, 4, [len(b) for b in blocks])                       # noqa: E702
    add(33550, 12, [step, step, 0.0]); add(33922, 12, [0, 0, 0, lon0, lat0, 0.0])               # noqa: E702
    add(34735, 3, [1, 1, 0, 1, 1025, 0, 1, 2])
    entries.sort()
    n = len(entries)
    ifd_size = 2 + n * 12 + 4
    data_off = base + ifd_size
    fmt = {3: "H", 4: "I", 12: "d"}
    payload = {}
    for tag, typ, vals in entries:
        raw = struct.pack("<" + fmt[typ] * len(vals), *vals)
        if len(raw) > 4:
            payload[tag] = data_off + len(extra)
            extra += raw
    blk_off = data_off + len(extra)
    offs = np.cumsum([0] + [len(b) for b in blocks[:-1]]) + blk_off
    # rewrite tile offsets now that we know them
    for k, (tag, typ, vals) in enumerate(entries):
        if tag == 324:
            entries[k] = (tag, typ, [int(o) for o in offs])
    extra = bytearray()
    for tag, typ, vals in entries:
        raw = struct.pack("<" + fmt[typ] * len(vals), *vals)
        if len(raw) > 4:
            payload[tag] = data_off + len(extra)
            extra += raw
    out = bytearray(b"II*\0" + struct.pack("<I", base))
    out += struct.pack("<H", n)
    for tag, typ, vals in entries:
        raw = struct.pack("<" + fmt[typ] * len(vals), *vals)
        val = struct.pack("<I", payload[tag]) if len(raw) > 4 else raw.ljust(4, b"\0")
        out += struct.pack("<HHI", tag, typ, len(vals)) + val
    out += struct.pack("<I", 0) + extra
    for b in blocks:
        out += b
    path.write_bytes(bytes(out))


@pytest.mark.parametrize("tiled,predictor,lzw", [(True, 3, False), (True, 1, False), (False, 3, False), (True, 3, True), (False, 1, True)])
def test_geotiff_reader_roundtrip(tmp_path, tiled, predictor, lzw):
    rng = np.random.default_rng(0)
    z = (100 + rng.normal(0, 20, (40, 37))).astype(np.float32)
    f = tmp_path / "dem.tif"
    _write_geotiff(f, z, lon0=-88.0, lat0=42.0, step=1 / 3600, tiled=tiled, predictor=predictor, lzw=lzw)
    info = T.geotiff_info(f)
    assert (info["width"], info["height"], info["pixel_is_point"]) == (37, 40, True)
    lat, lon, zz = T.read_geotiff(f)
    assert np.array_equal(zz[::-1], z) and lat[0] < lat[-1] and lon[0] == -88.0
    lat2, lon2, z2 = T.read_geotiff(f, 42 - 30 / 3600, -88 + 5 / 3600, 42 - 10 / 3600, -88 + 20 / 3600)
    r = np.round((42 - lat2) * 3600).astype(int)
    c = np.round((lon2 + 88) * 3600).astype(int)
    assert np.array_equal(z2, z[np.ix_(r, c)])


def test_lzw_as_another_program_writes_it():
    """A strip that libtiff wrote, and long data that fill the table of codes more than once."""
    strip = base64.b85decode("fB*nsU`Q|?5(<U`Vc`gnPAV3R24i8!1PBKO1402Xuw*zN5eY>Cv2es_HyuUeF}Uo0LnD&O$3xgG9uo_O!{RY9$nbtbmPe!#DI}UuJs=Rs#F`Yoi!!8Ai6p{#N*xf1MJL"
                            "1}DIk_kD3uE3qU{=INu|{aMN+|Ry#j(-Ds@|By5Tj11}ru*>3{?U1Omaq5TIN%9S{h_!k8W6Zw#x>>rkwO>a#tc*K6ewc*trv9gm14LOCd!P$`v*CBpnz4_>fXte5Nt3kinAU"
                            "+_3QE*}$%7H4zgx*WpIQMBC)5D)")
    assert T._lzw(strip) == (np.add.outer(np.arange(16) ** 2, 3 * np.arange(20)) % 97).astype(np.uint8).tobytes()
    data = np.random.default_rng(3).integers(0, 9, 60000).astype(np.uint8).tobytes()
    assert T._lzw(_lzw(data)) == data and T._lzw(_lzw(b"a" * 9000)) == b"a" * 9000
    with pytest.raises(NotImplementedError, match="LZW"):
        T._unpack(b"", 7)


def test_terrain_grid_buildings_and_rays():
    x = np.linspace(-500, 500, 101)
    y = np.linspace(-500, 500, 101)
    X, Y = np.meshgrid(x, y)
    Z = 60 * np.exp(-((X - 0) ** 2 + (Y - 0) ** 2) / (2 * 80.0 ** 2))       # a 60 m hill at the centre
    ter = T.Terrain(x, y, Z, origin=(41.0, -87.0))
    assert ter.height(0, 0) == pytest.approx(60) and ter.height(400, 0) == pytest.approx(0, abs=0.01)
    sc = pg.Scene(origin=(41.0, -87.0))
    ter.add_to(sc, step=2)
    tx = np.array([-400, 0, 10.0])
    assert not sc.is_los(tx, [400, 0, 1.5])                                   # hidden behind the hill
    assert sc.is_los(tx, [-100, 0, ter.height(-100, 0) + 1.5])
    m = sc.los_map(tx, [-300, 300], [0], z=1.5)                               # height above terrain
    assert m.tolist() == [[1, 0]]
    # buildings sit on the ground
    doc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"height": 10},
           "geometry": {"type": "Polygon", "coordinates": [[[-87.0, 41.0], [-86.9998, 41.0], [-86.9998, 41.0002],
                                                             [-87.0, 41.0002], [-87.0, 41.0]]]}}]}
    b = pg.from_geojson(doc, origin=(41.0, -87.0), terrain=ter).buildings[0]
    assert b.base == pytest.approx(np.min(ter.height(b.footprint[:, 0], b.footprint[:, 1])))
    assert b.top - b.base == pytest.approx(10)
    # the ray tracer uses the terrain (no flat ground plane) and reflects off slopes
    rt = pg.RayTracer(sc, max_depth=1, diffraction=False)
    assert not rt.use_ground
    p = rt.trace(tx, np.array([[-200, 60, 3.0 + ter.height(-200, 60)]]), 3.5e9)
    assert p.los()[0] and np.any(p.kind[0] == pg.raytrace.KIND_REFLECTION)


def test_bullington_single_edge_and_los():
    fc = 1e9
    lam = 299792458.0 / fc
    d = np.linspace(0, 10, 101)                     # km
    h = np.zeros_like(d)
    h[50] = 60.0                                    # a 60 m ridge half way
    L = T.bullington_loss_db(d, h, 30.0, 30.0, fc, k_factor=1e9)       # flat Earth
    nu = 30.0 * np.sqrt(2 * 10e3 / (lam * 5e3 * 5e3))
    luc = float(knife_edge_loss_db(nu))
    assert L == pytest.approx(luc + (1 - np.exp(-luc / 6)) * (10 + 0.02 * 10))
    assert T.bullington_loss_db(d, np.zeros_like(d), 500.0, 500.0, fc, k_factor=1e9) == 0.0   # clear LOS
    x = np.linspace(-2000, 2000, 81)
    X, Y = np.meshgrid(x, x)
    ter = T.Terrain(x, x, 80 * np.exp(-(X ** 2 + Y ** 2) / (2 * 200.0 ** 2)))
    m = T.terrain_loss_map(ter, [-1500, 0, 20], [-1000, 1500], [0], fc=fc)
    assert m[0, 0] < 1 and m[0, 1] > 10


def test_dem_tile_names():
    t = T.dem_tiles(41.86, -87.63, 41.87, -87.62)
    assert len(t) == 1 and t[0][1].endswith("Copernicus_DSM_COG_10_N41_00_W088_00_DEM.tif")
    t = T.dem_tiles(-0.5, -0.5, 0.5, 0.5, source="glo90")
    assert len(t) == 4 and any("S01_00_W001_00" in u for _, u in t)
    assert "Copernicus" in T.ATTRIBUTION
    z = np.zeros((9, 9))
    z[4, 4] = 50
    assert T.morphological_opening(z, 3).max() == 0                      # a one-cell object is removed
