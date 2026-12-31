"""8.0: waves over terrain inside the ray tracer."""
import numpy as np
import pytest

import propagon as pg
import propagon.fullwave as fw
from propagon import atlas, planets
from propagon.fullwave import landscape
from propagon.raytrace import KIND_DIFFRACTION, KIND_LOS, KIND_REFLECTION, RayTracer
from propagon.terrain import Terrain

C = 299792458.0
TERRAIN = landscape.KIND_TERRAIN


def total(p, i=0):
    """Sum of all paths ``(2, 2)`` with their phases."""
    v = p.valid[i]
    return (p.a[i, v] * np.exp(-2j * np.pi * p.fc * p.delay[i, v])[:, None, None]).sum(0)


def hills(rms=5.0, scale=70.0, size=360.0, step=4.0, seed=3):
    rng = np.random.default_rng(seed)
    n = int(size / step) + 1
    x = np.arange(n) * step - size / 2
    k = np.fft.fftfreq(n, step) * 2 * np.pi
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(k[None] ** 2 + k[:, None] ** 2) * scale ** 2 / 8)).real
    return Terrain(x, x, z * rms / z.std())


def on(ter, *places):
    p = np.array(places, float)
    p[:, 2] += ter.height(p[:, 0], p[:, 1])
    return p


def test_flat_ground_gives_the_direct_and_the_mirrored_path():
    x = np.arange(-60, 1041, 10.0)
    ter = Terrain(x, x[:14], np.zeros((14, len(x))))
    bare, plane = pg.Scene(), pg.Scene()
    ter.add_to(bare, mesh=False)
    plane.ground_material = pg.get_material(ter.material)
    tx, rx = np.array([0, 0, 10.0]), np.array([[d, 0, 1.5] for d in (8.0, 20, 50, 100, 300, 1000)])
    p = RayTracer(bare, terrain_waves=True).trace(tx, rx, 2.4e9)
    q = RayTracer(plane, max_depth=1).trace(tx, rx, 2.4e9)
    for i in range(len(rx)):
        free = C / 2.4e9 / (4 * np.pi * np.linalg.norm(rx[i] - tx))
        assert np.max(np.abs(total(p, i) - total(q, i))) < 0.02 * free                          # field, both polarizations
    near, far = p.valid[2], p.valid[5]
    assert p.kind[2, near].tolist() == [KIND_LOS, TERRAIN] and p.kind[5, far].tolist() == [KIND_LOS]      # one path far away
    assert np.allclose(p.delay[2, near], q.delay[2, q.valid[2]], atol=2e-12)
    assert np.allclose(p.dod[2, near], q.dod[2, q.valid[2]], atol=0.02) and np.allclose(p.doa[2, near], q.doa[2, q.valid[2]], atol=0.02)
    assert p.los().all()
    with pytest.raises(ValueError):
        RayTracer(bare).trace(tx, rx, 2.4e9)                                                    # nothing to reflect rays
    with pytest.raises(ValueError):
        RayTracer(bare, terrain_waves=True).trace([0, 0, -1.0], rx, 2.4e9)


def test_there_and_back_over_hills():
    ter = hills()
    sc = pg.Scene()
    ter.add_to(sc)
    rt = RayTracer(sc, terrain_waves=True, max_depth=1)
    pts = on(ter, [-150, -120, 3], [140, 60, 2], [-20, 130, 4], [30, -10, 2.5], [160, 150, 2.0])
    hidden = 0
    for a in range(2):
        p = rt.trace(pts[a], pts[a + 1:], 1e9)
        for j, b in enumerate(range(a + 1, len(pts))):
            back = rt.trace(pts[b], pts[a:a + 1], 1e9)
            there = np.diag(total(p, j))
            free = C / 1e9 / (4 * np.pi * np.linalg.norm(pts[a] - pts[b]))
            deep = np.min(np.abs(there)) / free < 10 ** (-1.8)
            assert np.max(np.abs(np.abs(there / np.diag(total(back))) - 1)) < (0.12 if deep else 0.02)
            assert abs(p.delay[j, 0] - back.delay[0, 0]) < 6e-11
            assert np.allclose(p.dod[j, 0], back.doa[0, 0], atol=2e-3)
            hidden += not p.los()[j]
            assert set(p.kind[j, p.valid[j]]) <= {KIND_LOS, TERRAIN}                              # no rays from triangles
    assert hidden >= 2


def test_buildings_block_and_reflect():
    ter = hills(rms=1.0)
    tx, rx = on(ter, [-120, 0, 8.0])[0], on(ter, [60, 0, 1.5], [-50, -10, 1.5], [70, 100, 1.5])
    free, built = pg.Scene(), pg.Scene()
    for s in (free, built):
        ter.add_to(s)
    built.add_building([(-5, -15), (5, -15), (5, 15), (-5, 15)], height=9, base=float(ter.height(0, 0)) - 2)
    a, b = (RayTracer(s, terrain_waves=True).trace(tx, rx, 2.4e9) for s in (free, built))
    assert a.los().tolist() == [True] * 3 and b.los().tolist() == [False, True, True]
    assert set(b.kind[0, b.valid[0]]) == {KIND_DIFFRACTION}                                      # only over the roof and around the corners
    assert KIND_REFLECTION in b.kind[1, b.valid[1]]                                              # off the wall
    v = np.isin(b.kind[1], (KIND_LOS, TERRAIN)) & b.valid[1]
    assert np.allclose(b.a[1, v], a.a[1, a.valid[1]], atol=0)                                         # the rest is as before


def test_buildings_on_terrain_without_triangles():
    """More edges than faces: a path around a corner must not be looked up among the faces."""
    ter = hills(rms=1.0)
    tx, rx = on(ter, [-120, 0, 8.0])[0], on(ter, [60, 0, 1.5], [-50, -10, 1.5], [70, 100, 1.5])
    got = []
    for mesh in (False, True):
        s = pg.Scene()
        ter.add_to(s, mesh=mesh)
        s.add_building([(-5, -15), (5, -15), (5, 15), (-5, 15)], height=9, base=float(ter.height(0, 0)) - 2)
        got.append(RayTracer(s, terrain_waves=True).trace(tx, rx, 2.4e9))
    a, b = got
    assert KIND_DIFFRACTION in a.kind[0, a.valid[0]] and a.los().tolist() == b.los().tolist() == [False, True, True]
    assert np.allclose(a.gain_db(), b.gain_db(), atol=0.5)


def test_a_scenario_file_keeps_the_curve_of_the_world(tmp_path):
    """On the Moon the ground hides a mast 5 km away; the traces of a loaded file must say so, too."""
    x = np.arange(-20, 6021, 20.0)
    ter = Terrain(x, x[:3], np.zeros((3, len(x))), radius=1737400.0)
    s = pg.Scene()
    ter.add_to(s, mesh=False)
    tx, rx = [[0, 0, 2.0]], [[1000, 0, 2.0], [5800, 0, 2.0]]
    scen = atlas.trace_scenario("moon", s, {"mast": np.array(tx)}, {"users": np.array(rx)}, [4e8], terrain_waves=True)
    file = atlas.load(scen.save(tmp_path / "moon.pgs"))
    back = file.scene()
    assert file.tracer["terrain_waves"] == {}
    assert (back.terrain.radius, back.terrain.curve, back.terrain_mesh) == (1737400.0, None, False)
    before = scen.paths("mast", "users", 4e8, 0)
    assert np.allclose(file.retrace(4e8).paths("mast", "users", 4e8, 0).gain_db(), before.gain_db(), atol=0.01)
    a, b = (RayTracer(q, terrain_waves=True).trace(tx[0], rx, 4e8) for q in (s, back))
    assert a.los().tolist() == b.los().tolist() == [True, False] and np.allclose(a.gain_db(), b.gain_db(), atol=0.01)


def test_maps_share_slices():
    ter = hills()
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    rt = RayTracer(sc, terrain_waves=True)
    tx = on(ter, [0, 0, 6.0])[0]
    g = np.arange(-160, 161, 20.0)
    m = rt.coverage(tx, g, g, 1.5, 1e9)
    few = len(rt._hills.waves)
    assert np.isfinite(m["gain_db"]).all() and few < 80 and rt._side is None
    assert 0.1 < np.mean(m["los"]) < 0.95
    # each receiver on its own line gives nearly the same powers
    x, y = np.meshgrid(g[::4], g[::4])
    p = rt.trace(tx, on(ter, *np.c_[x.ravel(), y.ravel(), np.full(x.size, 1.5)]), 1e9)
    d = p.gain_db() - m["gain_db"][::4, ::4].ravel()
    assert abs(np.median(d)) < 1 and np.mean(np.abs(d) < 5) > 0.75
    c = pg.coverage_map(np.array([[0, 0, 6.0]]), g, g, fc=1e9, scene=sc, heights="terrain", terrain_waves=True)
    assert np.allclose(c.gain_db[0], m["gain_db"])
    s = RayTracer(sc, terrain_waves=dict(average=30.0)).coverage(tx, g, g, 1.5, 1e9)
    d = s["gain_db"] - m["gain_db"]
    assert 0.1 < np.std(d) < 6 and abs(np.median(d)) < 2


def test_a_whole_band_and_moving_receivers():
    ter = hills()
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    rt = RayTracer(sc, terrain_waves=True)
    tx, rx = on(ter, [-150, -120, 3.0])[0], on(ter, [30, -10, 2.5], [-110, -60, 2.0])
    band = rt.trace_band(tx, rx, (0.98e9, 1.02e9))
    f = np.array([0.985e9, 1.013e9])
    H = band.response(f)
    for n, fc in enumerate(f):
        p = rt.trace(tx, rx, fc)
        for i in range(2):
            want = total(p, i)
            assert abs(H[i, n, 0, 0] - want[0, 0]) < 0.03 * abs(want[0, 0])
    q = rt.trace(tx, rx, 1e9, rx_velocity=(10.0, 0, 0))
    v = q.valid[0]
    assert np.allclose(q.doppler[0, v], 10.0 * q.doa[0, v, 0] * 1e9 / C)


def test_layers_and_roughness():
    ground = fw.LayeredGround([(3.0 - 0.01j, 0.2), (7.0 - 0.1j, None)])
    ground.material("test layers over rock")
    x = np.arange(-40, 201, 10.0)
    ter = Terrain(x, x[:9], np.zeros((9, len(x))), material="test layers over rock")
    a, b = pg.Scene(), pg.Scene()
    ter.add_to(a, mesh=False)
    b.ground_material = pg.get_material("test layers over rock")
    tx, rx = np.array([0, 0, 6.0]), np.array([[12.0, 0, 3.0], [60, 0, 2.0]])
    p, q = RayTracer(a, terrain_waves=True).trace(tx, rx, 1e9), RayTracer(b, max_depth=1).trace(tx, rx, 1e9)
    for i in range(2):
        assert np.max(np.abs(total(p, i) - total(q, i))) < 0.03 * np.abs(total(q, i)).max()       # flat ground: rays use the layers too
    rough = RayTracer(a, terrain_waves=True, roughness=0.05).trace(tx, rx, 1e9)
    up = 9.0 / np.hypot(9.0, 12.0)
    weak = np.exp(-2 * (2 * np.pi * 1e9 / C * 0.05 * up) ** 2)
    assert np.allclose(np.abs(rough.a[0, 1, 1, 1] / p.a[0, 1, 1, 1]), weak, rtol=0.05)


def test_a_round_world_in_both_frames():
    """Heights above the level surface with a radius, or bent down into straight coordinates."""
    R = planets.MOON.radius
    x = np.arange(-60, 9001, 20.0)
    z = 12 * np.sin(x / 330.0) + 6 * np.sin(x / 140.0 + 1)
    a = R + z
    ang = x / R
    flat = fw.TerrainWave(a * np.sin(ang), a * np.cos(ang) - R, 3e8, 8.0, detail=0.15)
    ball = fw.TerrainWave(x, z, 3e8, 8.0, radius=R, detail=0.15)
    d = np.array([500.0, 2000, 4000, 7000, 8800])
    f, b = flat.field(d, 2.0), ball.field(d, 2.0)
    assert np.all(np.abs(20 * np.log10(np.abs(f / b))) < 0.35)
    ter = Terrain(x, x[:7] - x[3], np.tile(z, (7, 1)), radius=R)
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    rx = np.array([[7000.0, 0, float(ter.height(7000.0, 0)) + 2]])
    p = RayTracer(sc, terrain_waves=dict(detail=0.15)).trace([0, 0, float(ter.height(0, 0)) + 8], rx, 3e8)
    assert abs(20 * np.log10(np.abs(p.a[0, 0, 0, 0]) / np.abs(b[3]) / (C / 3e8 / (4 * np.pi * 7000)))) < 0.1


def test_people_and_trees_stand_on_the_hills():
    ter = hills(rms=1.0)
    tx, rx = on(ter, [-60, 0, 1.1])[0], on(ter, [-30, 0, 1.1])
    sc = pg.Scene()
    ter.add_to(sc, mesh=False)
    before = RayTracer(sc, terrain_waves=True).trace(tx, rx, 5e9)
    person = sc.add_person(position=(-31.0, 0.0), heading=90)
    assert abs(person.extent()[2] - ter.height(-31.0, 0.0)) < 0.1                              # feet on the ground
    after = RayTracer(sc, terrain_waves=True).trace(tx, rx, 5e9)
    assert 5 < before.gain_db()[0] - after.gain_db()[0] < 30
    sc.remove(person)
    sc.add_tree((-45.0, 0.0), height=8.0, crown_base=0.5)
    assert RayTracer(sc, terrain_waves=True, volume_rays=0).trace(tx, rx, 5e9).gain_db()[0] < before.gain_db()[0] - 3


def test_a_satellite_behind_a_hill_that_rises_to_the_edge_of_the_map():
    # the wave must not pass below the open end of the hill
    x = np.arange(-3000.0, 3001.0, 20.0)
    fc, el, loss = 2.6e9, np.radians(2.0), []
    for last in (3000.0, 6000.0):                                                  # the same hill, once with its level top on the map
        y = np.arange(-3000.0, last + 1, 20.0)
        t = Terrain(y, x, np.broadcast_to(0.2 * np.clip(y - 1500, 0, 1500), (len(x), len(y))).copy(), curve=1737400.0, material="lunar-regolith")
        s = pg.Scene()
        t.add_to(s, mesh=False)
        sat, rx = 1e7 * np.array([np.cos(el), 0.0, np.sin(el)]), np.array([[0.0, 0.0, 1.5]])
        p = pg.RayTracer(s, terrain_waves=True).trace(sat, rx, fc)
        g = 0.5 * np.sum(np.abs(p.a[0][p.valid[0]]) ** 2)
        loss.append(-10 * np.log10(g * (4 * np.pi * np.linalg.norm(sat - rx[0]) * fc / 299792458.0) ** 2))
    v = (np.arctan(298.5 / 3000) - el) * np.sqrt(2 * 3000 * fc / 299792458.0)
    assert loss[0] > 6.9 + 20 * np.log10(np.hypot(v - 0.1, 1) + v - 0.1) - 3       # at least a single sharp edge, ITU-R P.526
    assert loss[0] == pytest.approx(loss[1], abs=3)
