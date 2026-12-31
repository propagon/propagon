"""The faster city tracing gives the paths of the plain array code, bit for bit where nothing is rounded differently."""
import zipfile

import numpy as np
import pytest

import propagon as pg
from propagon import rtcore
from propagon.atlas import Scenario, trace_scenario
from propagon.kernels import HAVE_NUMBA

BANDS = [0.7e9, 3.5e9, 28e9]
CITY = dict(max_depth=2, scattering=True, wall_model="slab", tiles_per_user=100, tile_size=4.0)


@pytest.fixture(scope="module")
def town():
    scene = pg.Scene()
    rng = np.random.default_rng(3)
    for i in range(5):
        for j in range(5):
            a, (w, d) = rng.uniform(0, np.pi / 2) * (i % 2), rng.uniform(8, 16, 2)
            box = np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
            scene.add_building(box + [45.0 * (i - 2), 45.0 * (j - 2)], rng.uniform(6, 30), material=("concrete", "itu-glass", "brick")[j % 3])
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)                # a roof of many triangles
    scene.add_building(np.c_[130 + 12 * np.cos(t), 12 * np.sin(t)], 20.0)
    scene.add_building([(125, -5), (150, -5), (150, 5), (125, 5)], 20.0)       # and one that overlaps it
    return scene


@pytest.fixture(scope="module")
def users(town):
    rng = np.random.default_rng(5)
    p = np.c_[rng.uniform(-120, 160, 900), rng.uniform(-120, 120, 900), np.full(900, 1.5)]
    return p[town.inside(p) < 0][:240]


TX = np.array([[-20.0, 22.0, 34.0], [22.5, 0.0, 9.0]])


def same(a, b):
    assert np.array_equal(a.valid, b.valid)
    for k in ("kind", "order", "faces", "interactions", "tiles", "points", "delay", "dod", "doa", "a"):
        x, y = getattr(a, k), getattr(b, k)
        if x.dtype.kind in "fc":
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-13 if k in ("dod", "doa", "points") else 0, err_msg=k)
        else:
            assert np.array_equal(x, y), k


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("kw", [CITY, dict(max_depth=3), dict(max_depth=2, refraction=True), dict(max_depth=2, diffraction_lit_region=False)])
def test_compiled_geometry_gives_the_paths_of_the_array_code(town, users, kw, monkeypatch):
    got = []
    for on in (True, False):
        monkeypatch.setattr(rtcore, "USE_KERNELS", on)
        got.append([pg.RayTracer(town, **kw).trace(t, users, 3.5e9) for t in TX])
    for a, b in zip(*got):
        assert a.valid.sum() > 300
        same(a, b)


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")
def test_kernels_answer_for_torch_on_the_cpu_in_double_precision_only():
    pytest.importorskip("torch")
    for precision, want in (("double", True), ("single", False)):
        with pg.use_backend("torch", device="cpu", precision=precision) as be:
            assert rtcore._use_kernels(be) is want


def test_a_file_of_several_carriers_and_groups_holds_the_paths_of_single_traces(town, users):
    sc = trace_scenario("t", town, {"bs": TX}, {"ue": users}, BANDS, rx_chunk=100, **CITY)
    for fc in BANDS:
        for t in range(len(TX)):
            rt = pg.RayTracer(town, **CITY)                          # keeps nothing from other carriers or groups
            for lo in range(0, len(users), 100):
                a = rt.trace(TX[t], users[lo:lo + 100], fc)
                b = sc.paths("bs", "ue", fc, t, np.arange(lo, min(lo + 100, len(users))))
                assert np.array_equal(a.valid.sum(1), b.valid.sum(1))
                np.testing.assert_allclose(a.path_gain(), b.path_gain(), rtol=1e-5)


def test_tiles_are_those_of_one_triangle_after_the_other(town):
    rt = pg.RayTracer(town, scattering=True, tile_size=3.0)
    c, area, n, mat = rt._tiles()
    at = 0
    for i, (T, m) in enumerate(zip(*town.triangles()[:2])):
        e1, e2 = T[1] - T[0], T[2] - T[0]
        nv = np.cross(e1, e2)
        A = 0.5 * np.linalg.norm(nv)
        if A < 1e-9:
            continue
        k = max(1, int(np.ceil(max(map(np.linalg.norm, (e1, e2, T[2] - T[1]))) / 3.0)))
        up = [((p + 1 / 3) / k, (q + 1 / 3) / k) for p in range(k) for q in range(k - p)]
        down = [((p + 2 / 3) / k, (q + 2 / 3) / k) for p in range(k) for q in range(k - 1 - p)]
        b = np.array(up + down)
        s = slice(at, at + k * k)
        np.testing.assert_allclose(c[s], T[0] + b[:, :1] * e1 + b[:, 1:] * e2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(area[s], A / k**2, rtol=1e-12)
        np.testing.assert_allclose(n[s], np.tile(nv / (2 * A), (k * k, 1)), rtol=0, atol=1e-15)
        assert np.all(mat[s] == m) and np.all(rt._tile_tri[s] == i)
        at += k * k
    assert at == len(c)


def test_a_scenario_file_is_a_sound_zip_file(town, users, tmp_path):
    sc = trace_scenario("t", town, {"bs": TX}, {"ue": users}, BANDS, **CITY)
    f = sc.save(tmp_path / "t.pgs")
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert names[-1] == "manifest.json" and len(set(names)) == len(names)
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist())
    with zipfile.ZipFile(f, "a") as z:                                # still open to other programs
        z.writestr("note.txt", "hello")
        assert z.testzip() is None
    back = Scenario.open(f)
    assert back.verify()
    for l in sc.links:
        for k, v in sc.link_arrays("bs", "ue", l["fc"]).items():
            assert np.array_equal(v, back.link_arrays("bs", "ue", l["fc"])[k], equal_nan=v.dtype.kind in "fc")
