"""2.13.1: perfect absorbers, shoot-and-bounce radio maps, compiled ray
queries and the image renderer."""
import numpy as np
import pytest

import propagon as pg
from propagon import radiomap as rm
from propagon import rtcore, sbr
from propagon.coverage import Site
from propagon.materials import MATERIALS


TX = [-42.0, -42.0, 10.0]           # a street crossing of city_grid(3, 3, seed=2)


@pytest.fixture(scope="module")
def city():
    return pg.city_grid(3, 3, seed=2)


# --------------------------------------------------------------------------- #
# absorber
# --------------------------------------------------------------------------- #

def test_absorber_material_exists():
    m = MATERIALS["absorber"]
    assert m.absorber and m.thickness == 0.0


def test_absorber_removes_every_path_that_touches_it(city):
    tx = np.array([-20.0, -40.0, 3.0])
    rx = np.array([[40.0, -40.0, 1.5], [10.0, -25.0, 1.5], [-45.0, 10.0, 1.5]])
    rt = pg.RayTracer(city, max_depth=2, diffraction=True, refraction=True)
    ref = rt.trace(tx, rx, 3.5e9)
    sc = pg.city_grid(3, 3, seed=2)
    sc.add_object(pg.objects.box(name="absorber wall", position=(20.0, -40.0, 0.0), length=0.5, width=10.0, height=8.0,
                                 material="absorber"))
    rt2 = pg.RayTracer(sc, max_depth=2, diffraction=True, refraction=True)
    p = rt2.trace(tx, rx, 3.5e9)
    ab = rt2._absorbing_materials()
    for i in range(len(rx)):
        for j in np.nonzero(p.valid[i])[0]:
            f = p.faces[i, j]
            it = p.interactions[i, j]
            refl = (it == 1) & (f >= 0)
            assert not np.any(ab[rt2.faces.material[f[refl]]]), "a reflection on an absorber survived"
    # the wall blocks the line of sight to the first receiver and nothing goes through it
    assert p.valid[0].sum() < ref.valid[0].sum()
    assert not np.any((p.order[0] == 0) & p.valid[0])


def test_absorber_round_trips_through_scene_files(tmp_path, city):
    sc = pg.city_grid(2, 2, seed=1)
    sc.add_object(pg.objects.box(name="kiosk", position=(0.0, 0.0, 0.0), length=2.0, width=2.0, height=3.0, material="absorber"))
    for ext in ("xml", "glb"):
        f = tmp_path / f"s.{ext}"
        pg.save_scene(sc, f, **({"fc": 3.5e9} if ext == "xml" else {}))
        back = pg.load_scene(f)
        assert any(getattr(m, "absorber", False) for m in back.materials)


# --------------------------------------------------------------------------- #
# compiled ray queries
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not sbr.HAVE_NUMBA, reason="numba not installed")
def test_kernels_match_array_traversal(city):
    rt = pg.RayTracer(city, max_depth=2)
    rt.update()
    bvh = rt.bvh
    rng = np.random.default_rng(1)
    N = 20000
    o = rng.uniform(-120, 120, (N, 3))
    o[:, 2] = rng.uniform(1, 30, N)
    d = rng.normal(size=(N, 3))
    b = o + rng.uniform(5, 200, (N, 1)) * d / np.linalg.norm(d, axis=1, keepdims=True)
    try:
        rtcore.USE_KERNELS = False
        t0, i0 = bvh.closest_hit(o, d)
        h0 = bvh.any_hit(o, b)
    finally:
        rtcore.USE_KERNELS = True
    t1, i1 = bvh.closest_hit(o, d)
    h1 = bvh.any_hit(o, b)
    assert np.array_equal(i0, i1) and np.array_equal(h0, h1)
    f = np.isfinite(t0)
    assert np.array_equal(f, np.isfinite(t1)) and np.allclose(t0[f], t1[f], rtol=0, atol=1e-9)


@pytest.mark.skipif(not sbr.HAVE_NUMBA, reason="numba not installed")
def test_mixed_paths_same_with_and_without_kernels(city):
    tx = np.array(TX)
    rx = np.array([[40.0, 25.0, 1.5], [-50.0, -30.0, 1.5], [15.0, -60.0, 1.5]])
    out = []
    for flag in (False, True):
        rtcore.USE_KERNELS = flag
        try:
            rt = pg.RayTracer(city, max_depth=2, diffraction=True, mixed=True, ground=False)
            out.append(rt.trace(tx, rx, 3.5e9))
        finally:
            rtcore.USE_KERNELS = True
    a, b = out
    assert np.array_equal(a.valid, b.valid)
    assert np.allclose(a.path_gain("V"), b.path_gain("V"), rtol=1e-9, atol=0)


# --------------------------------------------------------------------------- #
# shoot and bounce radio maps
# --------------------------------------------------------------------------- #

def _grid(city, step=6.0):
    x = np.arange(-90, 90.1, step)
    return rm.ground(x, x, 1.5, city)


@pytest.mark.skipif(not sbr.HAVE_NUMBA, reason="numba not installed")
def test_sbr_numba_equals_numpy(city):
    rt = pg.RayTracer(city, max_depth=2, ground=True, diffraction=False)
    s = _grid(city)
    a = sbr.sbr_gains(rt, Site(TX), s, 3.5e9, samples=200_000, engine="numba")
    b = sbr.sbr_gains(rt, Site(TX), s, 3.5e9, samples=200_000, engine="numpy")
    assert np.allclose(a, b, rtol=1e-9, atol=1e-30)


def test_sbr_free_space_matches_friis():
    sc = pg.Scene()
    x = np.arange(-200, 201, 20.0)
    s = rm.ground(x, x, 0.0, sc)
    rt = pg.RayTracer(sc, max_depth=0, ground=False)
    m = rm.radio_map([Site([0, 0, 30.0])], s, 3.5e9, tracer=rt, method="sbr", samples=4_000_000)
    lam = 299792458.0 / 3.5e9
    d = np.linalg.norm(s.points - [0, 0, 30.0], axis=1)
    friis = (lam / (4 * np.pi * d)) ** 2
    # isotropic, theta polarised source: the map collects both polarisations
    err = 10 * np.log10(m.path_gain[0] / friis)
    assert np.median(np.abs(err)) < 0.3


def test_sbr_close_to_exact_paths(city):
    rt = pg.RayTracer(city, max_depth=2, ground=False, diffraction=False)
    x = np.arange(-90, 90.1, 8.0)
    s = rm.ground(x, x, 1.5, city)
    s3 = rm.ground(x, x, 1.5, city, cell_samples=3)
    ex = rm.radio_map([Site(TX)], s3, 3.5e9, tracer=rt)
    sb = rm.radio_map([Site(TX)], s, 3.5e9, tracer=rt, method="sbr", samples=3_000_000)
    a, b = ex.path_gain[0], sb.path_gain[0]
    ok = s.valid & (a > 0) & (b > 0)
    d = 10 * np.log10(b[ok] / a[ok])
    assert ok.sum() > 100 and np.median(np.abs(d)) < 0.5


def test_sbr_beam_sweep_and_errors(city):
    rt = pg.RayTracer(city, max_depth=1, ground=False, diffraction=False)
    s = _grid(city, 10.0)
    ant = pg.AntennaArray(2, 2, polarization="V", element="3gpp")
    cb = np.stack([rm.steering_precoder(ant, np.array([np.cos(a), np.sin(a), 0.0]), 3.5e9)
                   for a in np.radians([-30, 0, 30])])
    m = rm.radio_map([Site(TX, antenna=ant)], s, 3.5e9, tracer=rt, precoders=[cb], method="sbr",
                     samples=300_000)
    assert m.beams[0] == 3 and m.beam_gain.shape[:2] == (1, 3)
    assert np.isfinite(m.rss_dbm).any()
    with pytest.raises(ValueError):
        rm.radio_map([Site(TX)], s, 3.5e9, tracer=rt, method="sbr", coherent=True)
    with pytest.raises(ValueError):
        rm.radio_map([Site(TX)], s, 3.5e9, tracer=rt, method="nope")


def test_sbr_on_a_mesh_surface(city):
    rt = pg.RayTracer(city, max_depth=1, ground=False, diffraction=False)
    v = np.array([[-30.0, -30, 40], [30, -30, 40], [30, 30, 40], [-30, 30, 40]])
    surf = rm.mesh(v, [[0, 1, 2], [0, 2, 3]], max_cell=10.0)
    m = rm.radio_map([Site([0, 0, 60])], surf, 3.5e9, tracer=rt, method="sbr", samples=1_000_000)
    lam = 299792458.0 / 3.5e9
    d = np.linalg.norm(surf.points - [0, 0, 60.0], axis=1)
    err = 10 * np.log10(m.path_gain[0] / (lam / (4 * np.pi * d)) ** 2)
    assert np.median(np.abs(err)) < 0.5


# --------------------------------------------------------------------------- #
# renderer
# --------------------------------------------------------------------------- #

def test_render_image_and_png(tmp_path, city):
    rt = pg.RayTracer(city, max_depth=1)
    p = rt.trace([0, 0, 25], [[40, 25, 1.5]], 3.5e9)
    f = tmp_path / "c.png"
    img = pg.render(city, paths=p, width=160, height=90, samples=1, ambient_occlusion=2, filename=str(f))
    assert img.shape == (90, 160, 3) and img.dtype == np.uint8
    data = f.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert img.std() > 5                      # not a blank frame


def test_render_radio_map_colours_the_streets(city):
    s = _grid(city, 6.0)
    m = rm.radio_map([Site(TX)], s, 3.5e9, tracer=pg.RayTracer(city, max_depth=1, diffraction=False),
                     method="sbr", samples=200_000)
    cam = pg.Camera(position=(0.0, -1.0, 400.0), look_at=(0.0, 0.0, 0.0), fov_deg=40)
    plain = pg.render(city, cam, width=120, height=120, samples=1, ambient_occlusion=0)
    mapped, info = pg.render(city, cam, radio_map=m, width=120, height=120, samples=1, ambient_occlusion=0,
                             return_info=True)
    assert np.abs(plain.astype(int) - mapped.astype(int)).sum(-1).mean() > 5
    lo, hi = info["range"]
    assert lo < hi
