"""Waves over hills with trees and houses, against exact fields, the solver for bare hills and reciprocity."""
import struct
import zlib

import numpy as np
import pytest
from scipy.special import fresnel

from propagon import fullwave as fw
from propagon.fullwave import landcover
from propagon.geometry import SPEED_OF_LIGHT
from propagon.kernels import HAVE_NUMBA

needs_numba = pytest.mark.skipif(not HAVE_NUMBA, reason="slow without Numba")


def test_flat_metal_ground_is_a_mirror():
    fc, h1, h2 = 970e6, 10.4, 2.4
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    x, d = np.array([-100.0, 1500.0]), np.array([80.0, 200.0, 555.0, 1499.0])
    r1, r2 = np.hypot(d, h1 - h2), np.hypot(d, h1 + h2)
    for pol, sign in (("vertical", 1), ("horizontal", -1)):
        got = fw.LandWave(x, 0 * x, fc, h1, ground="itu-metal").field(d, h2, pol)
        assert np.abs(got - (1 + sign * r1 / r2 * np.exp(-1j * k * (r2 - r1)))).max() < 0.05


@needs_numba
@pytest.mark.parametrize("top", [None, 200.0])                                  # nothing may come back from above
def test_bare_hills_agree_with_terrain_wave(top):
    x = np.arange(-200.0, 4001.0, 100.0)
    z = 12 * np.sin(x / 400) + 5 * np.sin(x / 170 + 1)
    d, fine = np.arange(150.0, 3950.0, 23.0), np.arange(-200.0, 4000.1, 5.0)
    for pol in ("vertical", "horizontal"):
        other = fw.TerrainWave(x, z, 900e6, 15.0, radius=8.5e6)
        a, b = other.loss_db(d, 2.0, pol), fw.LandWave(fine, other.surface(fine), 900e6, 15.0, radius=8.5e6, top=top).loss_db(d, 2.0, pol)
        assert np.percentile(np.abs(a - b), 95) < 0.2 and np.abs(a - b).max() < 0.6


@needs_numba
def test_the_way_back_loses_the_same():
    rng = np.random.default_rng(1)
    x, end = np.arange(-200.0, 2201.0, 100.0), 2000.0
    z = np.convolve(rng.normal(0, 20, len(x) + 8), np.ones(9) / 9, "valid")
    land = [fw.Cover(s, s + 25, h, k) for s, h, k in ((400, 12, "trees"), (900, 7, "house"), (1500, 9, 0.3))]
    back = [fw.Cover(end - c.end, end - c.start, c.height, c.kind) for c in land]
    there = fw.LandWave(x, z, 900e6, 10.0, cover=land).path_gain_db(end, 3.0)[0]
    again = fw.LandWave(end - x[::-1], z[::-1], 900e6, 3.0, cover=back).path_gain_db(end, 10.0)[0]
    bare = fw.LandWave(x, z, 900e6, 10.0).path_gain_db(end, 3.0)[0]
    assert there == pytest.approx(again, abs=0.1) and there < bare - 3


def test_a_high_wood_takes_its_loss_per_metre_and_a_screen_shades():
    x = np.array([-50.0, 1200.0])
    bare = fw.LandWave(x, 0 * x, 900e6, 10.0, top=60.0)
    wood = fw.LandWave(x, 0 * x, 900e6, 10.0, top=60.0, cover=[fw.Cover(300, 340, 200.0, 0.5)])
    assert wood.loss_db(1000, 2)[0] - bare.loss_db(1000, 2)[0] == pytest.approx(20.0, abs=0.05)
    # a dark screen 8 m over the line of sight, far from the ground: Fresnel's integral
    v = 8.0 * np.sqrt(2 * 1000.0 / (SPEED_OF_LIGHT / 900e6 * 500.0 * 500.0))
    S, C = fresnel(v)
    edge = -20 * np.log10(abs((1 + 1j) / 2 * ((0.5 - C) - 1j * (0.5 - S))))
    high = fw.LandWave(np.array([-50.0, 1100.0]), np.zeros(2), 900e6, 60.0, top=140.0, cover=[fw.Cover(499.8, 500.2, 68.0, 200.0)])
    assert high.loss_db(np.linspace(960, 1040, 41), 60.0).mean() == pytest.approx(edge, abs=0.8)       # the grid blurs the edge by 1 m


def test_numpy_solver_gives_the_same(monkeypatch):
    x = np.array([-50.0, 150.0, 260.0])
    make = lambda: fw.LandWave(x, np.array([0.0, 0.0, 4.0]), 300e6, 8.0, cover=[fw.Cover(100, 110, 6.0)])   # noqa: E731
    a = make().field([90.0, 250.0], 2.0)
    monkeypatch.setattr(landcover, "HAVE_NUMBA", False)
    assert np.allclose(make().field([90.0, 250.0], 2.0), a, atol=1e-9, rtol=1e-8)


def test_cover_from_heights():
    got = fw.cover_from_heights(np.arange(8.0), [0, 1, 5.2, 4.9, 0, np.nan, 9, 9], "house")
    assert [(c.start, c.end, c.height, c.kind) for c in got] == [(1.5, 3.5, 5.0, "house"), (5.5, 7.0, 9.0, "house")]
    assert fw.Cover(0, 1, 2).loss_db_per_m(1e9) == pytest.approx(0.45)
    with pytest.raises(ValueError):
        fw.LandWave([0, 100], [0, 0], 1e9, 5.0, cover=[fw.Cover(5, 4, 3)])
    with pytest.raises(ValueError):
        fw.LandWave([0, 100], [0, 0], 1e9, 5.0).field([2.0], 1.0)


def test_tree_heights_are_read_at_their_places(tmp_path):
    """A small map in strips, as the open one is stored: 8-bit, compressed, differences along the rows."""
    from propagon.terrain import fetch_tree_heights
    lat, lon = 57.3, 9.97
    R = 6378137.0
    x, y = R * np.radians(lon), R * np.arcsinh(np.tan(np.radians(lat)))
    side, n = np.pi * R, 40
    a, b = int((side + x) / (2 * side) * 512), int((side - y) / (2 * side) * 512)
    key = "".join(str((a >> i & 1) + 2 * (b >> i & 1)) for i in range(8, -1, -1))
    z = np.random.default_rng(0).integers(0, 30, (n, n), dtype=np.uint8)
    strips = [zlib.compress(np.diff(r, prepend=np.uint8(0)).astype(np.uint8).tobytes()) for r in z]
    x0, y0 = x - 20.3, y + 20.3
    tags = [(256, 3, [n]), (257, 3, [n]), (258, 3, [8]), (259, 3, [8]), (273, 4, None), (277, 3, [1]), (278, 3, [1]),
            (279, 4, [len(s) for s in strips]), (317, 3, [2]), (339, 3, [1]), (33550, 12, [1.0, 1.0, 0.0]),
            (33922, 12, [0.0, 0.0, 0.0, x0, y0, 0.0]), (34735, 3, [1, 1, 0, 1, 1024, 0, 1, 1])]
    start = 8 + 2 + 12 * len(tags) + 4
    code = {3: "H", 4: "I", 12: "d"}
    extra = sum(struct.calcsize(code[t]) * len(v or strips) for _, t, v in tags if struct.calcsize(code[t]) * len(v or strips) > 4)
    offsets = (start + extra + np.r_[0, np.cumsum([len(s) for s in strips])[:-1]]).tolist()
    head, body, at = b"", b"", start
    for tag, t, v in tags:
        v = offsets if v is None else v
        raw = struct.pack(f"<{len(v)}{code[t]}", *v)
        if len(raw) > 4:
            head, body, at = head + struct.pack("<HHII", tag, t, len(v), at), body + raw, at + len(raw)
        else:
            head += struct.pack("<HHI", tag, t, len(v)) + raw.ljust(4, b"\0")
    (tmp_path / f"{key}.tif").write_bytes(b"II*\0" + struct.pack("<IH", 8, len(tags)) + head + b"\0" * 4 + body + b"".join(strips))
    i, j = np.array([0, 7, 39, 20]), np.array([3, 39, 0, 20])
    la = np.degrees(np.arctan(np.sinh((y0 - i - 0.5) / R)))
    lo = np.degrees((x0 + j + 0.5) / R)
    for _ in range(2):                                                                  # the second time from the cache
        assert fetch_tree_heights(la, lo, cache_dir=tmp_path / "c", url=str(tmp_path)).tolist() == z[i, j].tolist()
    assert fetch_tree_heights([0.0], [-30.0], cache_dir=tmp_path / "c", url=str(tmp_path)).tolist() == [0.0]
