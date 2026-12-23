"""Trees, forests, rain, snow, fog and air in the ray tracer (7.5)."""
import json

import numpy as np
import pytest

import propagon as pg
from propagon import dielectrics, particles, volumes
from propagon.geometry import SPEED_OF_LIGHT
from propagon.particles import Branches, Drops, Leaves, Spheroid
from propagon.pieces import Pieces
from propagon.raytrace import KIND_NAMES, RayTracer
from propagon.scene import Scene
from propagon.volumes import Fitted, Medium, Volume

FC = 28e9


def free_space(tx, rx, fc):
    return (SPEED_OF_LIGHT / fc / (4 * np.pi * np.linalg.norm(np.atleast_2d(rx) - tx, axis=1))) ** 2


def open_air():
    s = Scene()
    s.ground_plane = False
    return s


# ---------------------------------------------------------------- particles
def test_round_drop_is_the_mie_series():
    from propagon.fullwave.mie import mie_coefficients, sphere_scattering
    fc, r, eps = 38e9, 1.5e-3, complex(dielectrics.water(38e9, 15.0))
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    a = np.deg2rad([0, 40, 90, 150, 180])
    drop = Spheroid(r, 1.0, eps, fc)
    S = drop.amplitude(np.pi / 2, np.pi / 2, a)
    s1, s2 = sphere_scattering(r, fc, a, eps)
    np.testing.assert_allclose(np.abs(S[:, 0, 0]), np.abs(s1) / k, rtol=1e-9)
    np.testing.assert_allclose(np.abs(S[:, 1, 1]), np.abs(s2) / k, rtol=1e-9)
    x, y = mie_coefficients(k * r, eps)
    n = np.arange(1, len(x) + 1)
    np.testing.assert_allclose(drop.cross_sections(1.0)[0], 2 * np.pi / k ** 2 * np.sum((2 * n + 1) * (x + y).real), rtol=1e-9)


def test_flat_drop_keeps_the_power_and_is_reciprocal():
    s = Spheroid(2e-3, 0.7, 4.0, 38e9)
    for up in (0.3, 1.0, np.pi / 2):
        taken, scattered = s.cross_sections(up)
        np.testing.assert_allclose(taken, scattered, rtol=1e-8)
    A, B = s.amplitude(0.7, 1.9, 0.8)[0], s.amplitude(np.pi - 1.9, np.pi - 0.7, 0.8)[0]
    np.testing.assert_allclose(np.abs(A), np.abs(B.T), rtol=1e-8)
    lying = particles.Drops(lambda d: np.full(np.shape(d), 1e6), 60 - 30j, particles.drop_axis_ratio).optics(38e9)
    assert lying.loss_db("H") > 1.05 * lying.loss_db("V")                     # wide drops take more from the level field
    assert lying.loss_db("H", 90) == pytest.approx(lying.loss_db("V", 90), rel=1e-6)       # seen from below they are round


@pytest.mark.parametrize("tilt", (10, 45, 90))
def test_branches_without_loss_scatter_everything(tilt):
    o = Branches(0.01, 0.5, 2.0, tilt, permittivity=5.0).optics(11e9)
    assert o.albedo == pytest.approx(1.0, abs=2e-3)
    wood = Branches(0.01, 0.5, 2.0, tilt).optics(11e9)
    assert 0.3 < wood.albedo < 0.8
    twice = Branches(0.01, 0.5, 4.0, tilt).optics(11e9)
    np.testing.assert_allclose(twice.loss, 2 * wood.loss, rtol=1e-9)


def test_phase_functions_have_the_mean_one():
    for o in (volumes.oak().optics(3.5e9), volumes.rain(20).optics(60e9), volumes.fog(0.3).optics(100e9), Leaves(0.03, 2e-4, 300).optics(28e9)):
        assert particles._solid(o.angle, o.phase_function) == pytest.approx(1.0, abs=1e-6)
        assert 0 <= o.albedo <= 1 and o.extinction > 0
        assert np.all(np.abs(o.p12) <= np.sqrt(np.maximum(o.p1 * o.p2, 0)) * (1 + 1e-6) + 1e-12)


def test_rain_and_fog_against_the_itu():
    from propagon.environment import rain_loss
    for f, tol in ((28e9, 0.07), (38e9, 0.07), (60e9, 0.12), (100e9, 0.15)):
        o = volumes.rain(25, 20.0).optics(f)
        for q in "VH":
            assert 1e3 * o.loss_db(q) == pytest.approx(float(rain_loss(f, 25, 1e3, 0.0, q)), rel=tol)
    # P.840-9: 0.68 dB/km at 28 GHz and 4.89 dB/km at 100 GHz for 1 g/m3 at 0 degrees C
    assert 1e3 * volumes.fog(1.0, 0.0).loss_db(28e9) == pytest.approx(0.679, rel=0.02)
    assert 1e3 * volumes.fog(1.0, 0.0).loss_db(100e9) == pytest.approx(4.888, rel=0.02)
    assert volumes.air().loss_db(60e9) * 1e3 == pytest.approx(15, abs=2)          # the oxygen peak


def test_counted_drops():
    d, w = np.array([1.0, 2.0, 3.0]) * 1e-3, np.array([0.5, 0.5, 1.0]) * 1e-3
    n = np.array([2e6, 3e5, 2e4])                                            # per m3 and m
    water = dielectrics.water(38e9)
    counted = Drops(n, water, particles.drop_axis_ratio, classes=(d, w)).optics(38e9)
    parts = [Drops(n * (np.arange(3) == i), water, particles.drop_axis_ratio, classes=(d, w)).optics(38e9).loss for i in range(3)]
    np.testing.assert_allclose(counted.loss, sum(parts), rtol=1e-9)


# ---------------------------------------------------------------- media
def test_media_by_name():
    assert volumes.get_medium("oak").name == "oak in leaf"
    assert volumes.get_medium("London plane, out of leaf").name == "london plane, out of leaf"
    assert len(volumes.vegetation_species()) == 12
    m = volumes.vegetation("london plane")
    f = np.array([r for r in volumes.vegetation_species()["london plane"]["in leaf"]])
    k = [m.optics(x * 1e9).extinction for x in f]
    assert min(k) <= m.optics(np.sqrt(f[0] * f[1]) * 1e9).extinction <= max(k)
    with pytest.raises(ValueError, match="unknown species"):
        volumes.get_medium("oke")
    with pytest.raises(ValueError, match="was measured"):
        volumes.vegetation("ginkgo", "out of leaf").optics(1e9)


def test_media_add_up():
    a, b = volumes.rain(20), volumes.fog(0.2)
    both = (a + b).optics(38e9)
    np.testing.assert_allclose(both.loss, a.optics(38e9).loss + b.optics(38e9).loss)
    assert particles._solid(both.angle, both.phase_function) == pytest.approx(1.0, abs=1e-6)
    snow = volumes.snowfall(3, wetness=0.1).optics(38e9), volumes.snowfall(3).optics(38e9)
    assert snow[0].extinction > 3 * snow[1].extinction                        # wet snow takes much more than dry snow


# ---------------------------------------------------------------- shapes
SHAPES = {
    "ellipsoid": Volume.ellipsoid(None, (1, 2, 5), (4, 6, 5)),
    "cylinder": Volume.cylinder(None, (1, -1), 5, 2, 7),
    "cone": Volume.cone(None, (0, 1), 6, 1, 9),
    "box": Volume.box(None, (-2, -3, 1), (3, 1, 6)),
    "corner": Volume.block(None, [(-4, -4), (4, -4), (4, 0), (0, 0), (0, 4), (-4, 4)], 1, 6),
    "layer": Volume.everywhere(None, 2, 5),
}


def _inside(name, p):
    x, y, z = p.T
    return {"ellipsoid": lambda: ((x - 1) / 2) ** 2 + ((y - 2) / 3) ** 2 + ((z - 5) / 2.5) ** 2 < 1,
            "cylinder": lambda: (np.hypot(x - 1, y + 1) < 2.5) & (z > 2) & (z < 7),
            "cone": lambda: (np.hypot(x, y - 1) < 3 * (9 - z) / 8) & (z > 1) & (z < 9),
            "box": lambda: (x > -2) & (x < 3) & (y > -3) & (y < 1) & (z > 1) & (z < 6),
            "corner": lambda: (np.maximum(np.abs(x), np.abs(y)) < 4) & ~((x > 0) & (y > 0)) & (z > 1) & (z < 6),
            "layer": lambda: (z > 2) & (z < 5)}[name]()


@pytest.mark.parametrize("name", SHAPES)
def test_way_inside_a_shape(name):
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-8, 8, (2, 150, 3)) + [0, 0, 5]
    b[:20, :2] = a[:20, :2]                                                   # upright
    b[20:40, 2] = a[20:40, 2]                                                # level
    n = 4000
    t = (np.arange(n) + 0.5) / n
    count = np.array([_inside(name, p + t[:, None] * (q - p)).mean() for p, q in zip(a, b)]) * np.linalg.norm(b - a, axis=1)
    np.testing.assert_allclose(SHAPES[name].depth(a, b), count, atol=0.012)
    if name != "layer":
        v, f = SHAPES[name].mesh(96)
        tri = v[f]
        volume = np.einsum("fi,fi->f", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6     # closed, with the normals outwards
        box = rng.uniform(-8, 8, (400_000, 3)) + [0, 0, 5]
        assert volume == pytest.approx(_inside(name, box).mean() * 16 ** 3, rel=0.03)


def test_many_pieces_at_once():
    rng = np.random.default_rng(1)
    many = [Volume.ellipsoid(None, rng.uniform(0, 60, 3), rng.uniform(1, 8, 3)) for _ in range(120)] + [Volume.everywhere(None, 10, 12)]
    a, b = rng.uniform(0, 60, (2, 300, 3))
    one = sum(v.depth(a, b) for v in many)
    P = Pieces([p for v in many for p in v.pieces])
    np.testing.assert_allclose(P.depth(a, b), one, atol=1e-9)
    far = 5e5                                                                 # map coordinates of a city
    P = Pieces([p for v in many for p in v.pieces], np.full((121, 3), [far, far, 0.0]))
    np.testing.assert_allclose(P.depth(a + [far, far, 0], b + [far, far, 0]), one, atol=1e-5)


# ---------------------------------------------------------------- in the ray tracer
def test_direct_wave_through_a_crown():
    s = open_air()
    s.add_volume(Volume.box(Medium("m", Fitted(0.5, 0.0, 0.5, 40)), (10, -5, 90), (14, 5, 110)))
    p = RayTracer(s, max_depth=0).trace((0, 0, 100), [[30, 0, 100], [30, 8.0, 100], [12, 0, 100]], FC)
    loss = 10 * np.log10(p.path_gain()[:, 0] / free_space(np.array([0, 0, 100]), p.rx, FC))
    np.testing.assert_allclose(loss, -10 * np.log10(np.e) * 0.5 * np.array([4, 4 * np.hypot(30, 8) / 30, 2]), atol=1e-6)
    assert np.all(p.valid.sum(1) == 1)                                        # nothing is scattered


def test_rain_turns_no_level_wave_but_weakens_h_more():
    s = open_air()
    s.set_weather(rain=50)
    p = RayTracer(s, max_depth=0).trace((0, 0, 500), [[1000, 0, 500]], 38e9)
    g = 10 * np.log10(np.abs(p.a[0, 0]) ** 2 / free_space(np.array([0, 0, 500]), p.rx, 38e9))
    o = volumes.rain(50).optics(38e9)
    assert -g[0, 0] == pytest.approx(1000 * o.loss_db("V"), rel=1e-6) and -g[1, 1] == pytest.approx(1000 * o.loss_db("H"), rel=1e-6)
    assert -g[1, 1] > -g[0, 0] + 1
    assert abs(p.a[0, 0, 0, 1]) < 1e-6 * abs(p.a[0, 0, 0, 0])
    s.set_weather()
    assert not s.volumes


@pytest.mark.parametrize("kappa", (0.05, 0.6))
def test_power_is_kept(kappa):
    n, R, c = 200, 400.0, np.array([0, 0, 1000.0])
    q = np.arange(n) + 0.5
    z, ph = 1 - 2 * q / n, np.pi * (1 + 5 ** 0.5) * q
    G = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
    s = open_air()
    s.add_volume(Volume.ellipsoid(Medium("m", Fitted(kappa, 1.0, 0.5, 60)), c, 6.0))
    p = RayTracer(s, max_depth=0, volume_walks=3000, volume_rays=32).trace(c, c + R * G, 10e9)
    g = np.where(p.valid, p.path_gain(), 0)
    assert g.sum(1).mean() / free_space(c, c + R * G, 10e9)[0] == pytest.approx(1.0, abs=0.04)
    assert g[p.kind == 0].mean() / free_space(c, c + R * G, 10e9)[0] == pytest.approx(np.exp(-3 * kappa), rel=1e-6)


def test_random_walks_against_the_forest_model_of_the_itu():
    k, w, a, b, beam = 0.498, 0.5, 0.25, 40.0, 40.0
    D, depth = 1500.0, np.array([2.0, 5.0, 9.0])
    s = open_air()
    s.add_volume(Volume.box(Medium("m", Fitted(k, w, a, b)), (0, -40, 960), (30, 40, 1040)))
    level = []
    for seed in range(3):
        rx = np.concatenate([np.c_[np.full(5, d), np.linspace(-9, 9, 5), 1000 + np.linspace(-6, 6, 5)] for d in depth])
        p = RayTracer(s, max_depth=0, volume_walks=5000, volume_rays=200, seed=seed).trace((-D, 0, 1000), rx, FC)
        angle = np.arccos(np.clip(p.doa @ np.array([-1.0, 0, 0]), -1, 1))
        g = (np.where(p.valid, p.path_gain(), 0) * np.exp(-(angle / (0.6 * np.deg2rad(beam))) ** 2)).sum(1)
        level.append((g / free_space(np.array([-D, 0, 1000]), rx, FC)).reshape(3, 5).mean(1))
    got = -10 * np.log10(np.mean(level, 0))
    np.testing.assert_allclose(got, volumes.ret_loss(depth, k, w, a, b, beam), atol=0.9)
    assert np.all(got < 10 * np.log10(np.e) * k * depth)                       # more arrives than the direct wave alone


def test_rays_and_seeds():
    s = open_air()
    s.add_volume(Volume.ellipsoid(volumes.vegetation("london plane"), (15, 0, 100), 6.0), name="crown")
    rx = [[30, 0, 100], [28, 9, 101]]
    make = lambda **k: RayTracer(s, max_depth=0, **k).trace((0, 0, 100), rx, 5e9)     # noqa: E731
    a, b, c = make(), make(), make(seed=5)
    np.testing.assert_array_equal(a.a, b.a)
    assert not np.array_equal(a.a[a.kind == 10], c.a[c.kind == 10])
    assert np.all(a.valid.sum(1) <= 49) and np.all((a.kind == 10).sum(1) > 20)
    power = lambda p: np.where(p.kind == 10, p.path_gain(), 0).sum(1)     # noqa: E731
    np.testing.assert_allclose(power(make(volume_rays=400)), power(a), rtol=0.1)         # thinning keeps the power of these walks
    np.testing.assert_allclose(power(make(volume_walks=20000)), power(a), rtol=0.25)
    assert KIND_NAMES[10] == "volume"
    v = a.kind == 10
    order = a.order[v]
    first = a.points[v][:, 0]
    assert np.all(order >= 1) and np.all(Volume.ellipsoid(None, (15, 0, 100), 6.001).depth(first, first + [0, 0, 1e-3]) > 0)
    # the length of a path is the way through its points when no point was left out
    one = v & (a.order == 1)
    i, j = np.nonzero(one)
    way = np.linalg.norm(a.points[i, j, 0] - a.tx, axis=1) + np.linalg.norm(a.rx[i] - a.points[i, j, 0], axis=1)
    np.testing.assert_allclose(a.delay[i, j] * SPEED_OF_LIGHT, way, rtol=1e-9)
    assert make(volume_rays=0).valid.sum() == 2


def test_trees_in_a_scene():
    s = Scene()
    oak = s.add_tree((10, 0), height=8, width=5, name="oak", wind=3)
    s.add_tree((20, 3), height=9, width=3, crown_base=1, medium="korean pine", shape="cone", trunk_radius=0)
    s.add_forest([(40, -10), (60, -10), (60, 10), (40, 10)], height=12, medium="common lime")
    assert set(s.volumes) == {"oak", "tree 1", "forest 2"} and set(s.pillars) == {"oak trunk"}
    assert oak.moving and oak.depth([0, 0, 5], [20, 0, 5])[0] == pytest.approx(5, abs=0.05)
    with pytest.raises(ValueError, match="already has"):
        s.add_tree((0, 0), name="oak")
    with pytest.raises(ValueError, match="shape is"):
        s.add_tree((0, 0), shape="cube")
    with pytest.raises(TypeError):
        s.add_volume("oak")
    data = pg.viewer.scene_data(s, receivers=[[0, 0, 1]])
    assert {"oak", "oak trunk", "forest 2"} <= {m["name"] for m in data["meshes"]}
    json.dumps(data)
    s.remove("oak", "forest 2")
    assert set(s.volumes) == {"tree 1"} and not s.pillars


def test_a_trunk_stops_scattered_waves():
    s = open_air()
    s.add_volume(Volume.ellipsoid(Medium("m", Fitted(0.2, 0.9, 0.0, 40)), (10, 0, 100), 3.0))
    rx = [[20.0, 0, 100]]
    free = RayTracer(s, max_depth=0).trace((0, 6, 100), rx, FC)
    s.add_pillar("mast", (15, 0), 0.9, 200, 0)
    p = RayTracer(s, max_depth=0).trace((0, 6, 100), rx, FC)
    power = [np.where(q.kind == 10, q.path_gain(), 0).sum() for q in (free, p)]
    assert power[1] < 0.6 * power[0]


def test_wind_moves_the_leaves_and_keeps_them_in_place():
    s = Scene()
    tree = s.add_tree((15, 0), height=8, width=5, wind=6.0, trunk_radius=0)
    rt = RayTracer(s, max_depth=0)
    t = np.linspace(0, 4e-3, 9)
    S = rt.trace_series((0, 0, 4), [[30, 0, 4]], FC, t, rx_velocity=(0, 1.5, 0))
    assert tree.time == 0 and np.all(tree.shift == 0)
    same = []                                                                 # paths come sorted by delay: sort them by their first leaf
    for p in S:
        keep = np.nonzero(p.kind[0] == 10)[0]
        same.append(keep[np.lexsort(np.nan_to_num(p.points[0, keep]).reshape(len(keep), -1).T)])
    np.testing.assert_array_equal(S[0].points[0, same[0]], S[8].points[0, same[8]])
    phase = np.unwrap(np.array([-2 * np.pi * FC * p.delay[0, k] for p, k in zip(S, same)]), axis=0)
    slope = np.polyfit(t, phase, 1)[0] / (2 * np.pi)
    middle = S[4].doppler[0, same[4]]
    np.testing.assert_allclose(slope, middle, atol=0.4)                       # Hz; the shifts reach tens of Hz
    assert np.ptp(middle) > 5
    s.volumes["tree 0"].wind = np.asarray(0.0)
    still = rt.trace_series((0, 0, 4), [[30, 0, 4]], FC, [0.0, 1.0])
    np.testing.assert_allclose(still[0].a, still[1].a)
    np.testing.assert_allclose(still[0].doppler[still[0].valid], 0, atol=1e-9)


def test_falling_rain_has_doppler():
    s = open_air()
    s.set_weather(rain=80, scatter=True)
    p = RayTracer(s, max_depth=0).trace((0, 0, 500), [[20, 0, 480.0]], 60e9)
    p = RayTracer(s, max_depth=0).trace_series((0, 0, 500), [[20, 0, 480.0]], 60e9, [0.0])[0]
    d = p.doppler[p.kind == 10]
    assert len(d) > 10 and np.abs(d).max() > 100
    assert p.sway is not None


def test_no_scattering_when_asked():
    s = open_air()
    s.add_volume(Volume.box(volumes.oak(), (5, -3, 90), (8, 3, 110), scatter=False))
    p = RayTracer(s, max_depth=0).trace((0, 0, 100), [[20, 0, 100]], 3.5e9)
    assert p.valid.sum() == 1


def test_walls_hide_leaves():
    s = open_air()
    s.add_volume(Volume.ellipsoid(Medium("m", Fitted(0.3, 0.9, 0.0, 40)), (20, 12, 5), 4.0))
    rx = [[40, 0, 5.0]]
    seen = RayTracer(s, max_depth=0, diffraction=False).trace((0, 0, 5), rx, FC)
    s.add_building([(30, 1), (31, 1), (31, 14), (30, 14)], 30)                 # between the leaves and the receiver
    p = RayTracer(s, max_depth=0, diffraction=False).trace((0, 0, 5), rx, FC)
    power = [np.where(q.kind == 10, q.path_gain(), 0).sum() for q in (seen, p)]
    assert power[0] > 0 and power[1] < 0.05 * power[0]
