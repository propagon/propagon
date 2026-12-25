"""Things that once went wrong silently where parts of the ray tracer meet: maps, files, edges of the scene, motion."""
import dataclasses
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon.hybrid import HybridModel
from propagon.objects import SceneObject
from propagon.radiomap import ground, radio_map
from propagon.raytrace import RayTracer
from propagon.scene import Scene, from_geojson, from_osm
from propagon.terrain import Terrain

BLOCK = [[0, 0], [20, 0], [20, 10], [0, 10]]
F = 3.5e9


def _hill(height=0.0, half=60.0):
    x = np.arange(-half, half + 1, 10.0)
    return Terrain(x, x, np.full((len(x), len(x)), float(height)))


def test_the_rim_of_a_terrain_does_not_diffract():
    s = Scene()
    _hill(5.0).add_to(s)
    assert not len(RayTracer(s).edges.length)
    s.add_building(BLOCK, height=10, base=5.0)
    assert len(RayTracer(s).edges.length) == 8                      # four corners, four roof edges


def test_raised_buildings_have_an_underside():
    s = Scene()
    s.add_building(BLOCK, height=3, base=20)
    rt = RayTracer(s, max_depth=1, ground=False, refraction=True, wall_model="slab", diffraction=False)
    p = rt.trace([10, 5, 5], [[10, 5, 21.5], [12, 5, 2.0]], F)
    assert p.transmissions[0][p.valid[0]].min() == 1                # into the room only through its floor
    up = p.points[1, :, 0, 2][p.valid[1] & (p.order[1] == 1)]
    assert np.isclose(up, 20.0).any() and len(rt.edges.length) == 12
    d = np.sqrt(2.0 ** 2 + (15.0 + 18.0) ** 2) / 299792458.0        # image at the underside
    assert np.min(np.abs(p.delay[1][p.valid[1]] - d)) < 1e-15


def test_no_underside_on_the_ground_or_on_another_building():
    s = Scene()
    s.add_building(BLOCK, height=30, base=20)                       # the upper part first
    s.add_building(BLOCK, height=20)
    assert not s._raised_buildings().any()
    s.add_building([[0, 0], [50, 0], [50, 10], [0, 10]], height=3, base=50)            # rests on it with one end
    assert s._raised_buildings().tolist() == [False, False, True]
    e = RayTracer(s).edges
    low = np.isclose(e.p0[:, 2], 50) & np.isclose(e.e[:, 2], 0) & (e.building == 2)
    assert 0 < low.sum() < 4
    t = Scene()
    _hill(5.0).add_to(t)
    t.add_building(BLOCK, height=10, base=5.0)
    assert not t._raised_buildings().any()


def test_underside_of_an_object_comes_and_goes():
    s = Scene()
    o = s.add_object(SceneObject("box", footprint=BLOCK, height=2, position=(0, 0, 0)))
    n = s.n_triangles
    o.position = (0, 0, 30)
    assert s.n_triangles == n + 2 and len(RayTracer(s).edges.length) == 12
    o.orientation = (0, 10, 0)
    assert s.n_triangles == n + 2
    o.orientation, o.position = (0, 0, 0), (0, 0, 0)
    assert s.n_triangles == n


def test_materials_with_the_same_name_stay_apart():
    mine = dataclasses.replace(pg.get_material("concrete"), a=30.0)
    s = Scene()
    s.add_building(BLOCK, height=10, material="concrete")
    s.add_building([[30, 0], [40, 0], [40, 10], [30, 10]], height=10, material=mine)
    assert [m.a for m in s.materials if m.name == "concrete"] == [pg.get_material("concrete").a, 30.0]
    s.materials[0] = dataclasses.replace(s.materials[0], a=9.0)     # calibration writes here
    assert s._mat("concrete") == 0 and s._mat(mine) == 1


def test_height_of_the_ground_counts_in_every_map():
    x = np.array([30.0, 60.0])
    out = []
    for z in (0.0, 100.0):
        s = Scene(ground_z=z)
        s.add_building(BLOCK, height=10, base=z)
        tx = [-20.0, 5.0, z + 25.0]
        out.append([RayTracer(s).coverage(tx, x, x, fc=F)["gain_db"], s.los_map(tx, x, x),
                    pg.coverage_map([tx], x, x, fc=F, scene=s).gain_db,
                    pg.coverage_map([[-20.0, 5.0, 25.0]], x, x, fc=F, scene=s, heights="terrain").gain_db,
                    pg.coverage_map([tx], x, x, fc=F, scene=s, method="3gpp").gain_db,
                    radio_map([tx], ground(x, x, scene=s), F, scene=s).path_gain])
    for a, b in zip(*out):
        assert np.all(np.isfinite(a)) and np.allclose(a, b, rtol=1e-6, atol=0)


@pytest.mark.parametrize("heights", ["absolute", "terrain"])
def test_3gpp_coverage_counts_antenna_heights_from_the_ground(heights):
    x = np.array([500.0, 1000.0])
    gain = []
    for h in (0.0, 80.0):
        s = Scene()
        _hill(h, 1100.0).add_to(s)
        tx = [[0.0, 0.0, 25.0 + (h if heights == "absolute" else 0.0)]]
        gain.append(pg.coverage_map(tx, x, x, fc=F, scene=s, method="3gpp", heights=heights).gain_db)
    assert np.allclose(*gain, atol=1e-9)


def test_hybrid_channels_keep_the_movement():
    s = Scene()
    s.add_building(BLOCK, height=20)
    s.add_object(SceneObject("van", footprint=[[-2, -1], [2, -1], [2, 1], [-2, 1]], height=2, position=(20, -30, 0),
                             velocity=(15, 0, 0)))
    p = RayTracer(s).trace([-30, -10, 10], [[40, -12, 1.5]], F, rx_velocity=[10, 0, 0])
    h = HybridModel(seed=1).apply(p, scene=s)
    i = h.valid[0] & (h.kind[0] == 0)
    assert h.doppler[0, i][0] == pytest.approx(p.doppler[0, p.kind[0] == 0][0], abs=1e-9)
    most = 25.0 * F / 299792458.0
    assert np.ptp(h.doppler[h.valid]) > 20 and np.all(np.abs(h.doppler[h.valid]) < 2 * most)
    assert np.allclose(h.rx_velocity, p.rx_velocity)


def test_fast_maps_say_what_they_leave_out_and_obey_los():
    s = Scene()
    s.add_building([[-20, 20], [40, 20], [40, 30], [-20, 30]], height=30, material="itu-metal")
    x = np.arange(5, 26, 4.0)
    surf = ground(x, np.arange(-10, 11, 4.0), 1.5, scene=s)
    rt = RayTracer(s, los=False, max_depth=1, diffraction=False, ground=False)
    ref = np.nanmean(radio_map([[-10, 0, 10.0]], surf, F, tracer=rt).path_gain)
    for engine in ("numpy", "auto"):
        fast = radio_map([[-10, 0, 10.0]], surf, F, tracer=rt, method="sbr", samples=400_000, engine=engine)
        assert abs(10 * np.log10(np.nanmean(fast.path_gain) / ref)) < 0.3
    s.add_forest([[-5, -20], [0, -20], [0, 15], [-5, 15]], 10)
    with pytest.warns(UserWarning, match="trees and weather"):
        radio_map([[-10, 0, 10.0]], surf, F, tracer=RayTracer(s), method="sbr", samples=1000)


def test_files_keep_absorbers_and_layers_and_say_what_they_drop():
    from propagon.atlas.format import material_from_record, material_record, scene_arrays, scene_from_arrays
    board = pg.Material("my board", 2.7, 0, 0.01, 0.8)
    wall = pg.Material("my wall", 1, 0, 0, 0, layers=((board, 0.012), ("air" if "air" in pg.MATERIALS else "concrete", 0.05)))
    back = material_from_record(material_record(wall))
    assert back.layers[0][0].a == 2.7 and back.permittivity(F, warn=False) == wall.permittivity(F, warn=False)
    assert material_from_record(material_record(pg.Material("my foam", 1, 0, 0, 0, absorber=True))).absorber
    s = Scene()
    s.add_building(BLOCK, height=10, material="concrete")
    s.add_building([[30, 0], [40, 0], [40, 10], [30, 10]], height=10,
                   material=dataclasses.replace(pg.get_material("concrete"), a=30.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arr, man = scene_arrays(s)
    man = dict(man, _has_mesh=False)
    b = scene_from_arrays(arr.__getitem__, man).buildings
    assert [q.material.a for q in b] == [pg.get_material("concrete").a, 30.0]
    s.add_person("p", (5, 20))
    with pytest.warns(UserWarning, match="people"):
        scene_arrays(s)


def test_building_mapped_twice_and_missing_heights():
    osm = """<osm><node id="1" lat="50" lon="8"/><node id="2" lat="50" lon="8.0003"/><node id="3" lat="50.0002" lon="8.0003"/>
    <node id="4" lat="50.0002" lon="8"/><way id="9"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/><tag k="height" v="17"/></way><relation id="7"><member type="way" ref="9" role="outer"/>
    <tag k="type" v="multipolygon"/><tag k="building" v="office"/></relation></osm>"""
    s = from_osm(osm)
    assert s.n_buildings == 1 and s.buildings[0].height == 17 and not s.buildings[0].assumed_height
    ring = [[8, 50], [8.0003, 50], [8.0003, 50.0002], [8, 50.0002], [8, 50]]
    feats = [dict(type="Feature", properties=p, geometry=dict(type="Polygon", coordinates=[ring]))
             for p in ({}, {"height": 10}, {"num_floors": 4})]
    with pytest.warns(UserWarning, match="1 of 3 buildings have no height"):
        g = from_geojson(dict(type="FeatureCollection", features=feats))
    assert [b.height_source for b in g.buildings] == ["assumed", "height", "levels"] and s.buildings[0].height_source == "height"
    from propagon.atlas.city import height_sources
    from propagon.atlas.format import scene_arrays, scene_from_arrays
    arr, man = scene_arrays(g)
    back = scene_from_arrays(arr.__getitem__, man)
    assert [b.assumed_height for b in back.buildings] == [True, False, False]
    assert height_sources(back) == {"assumed": 0.3333, "height": 0.3333, "levels": 0.3333}


def test_radar_sees_a_turning_target_and_leaves_the_scene_as_it_was():
    from propagon.radar import radar_echoes
    s = Scene()
    foot = [[0, -1], [6, -1], [6, 1], [0, 1]]
    s.add_object(SceneObject("o", footprint=foot, height=1.5, position=(20, 0, 0), orientation=(90, 0, 0),
                             angular_velocity=(0, 0, 1.0)))
    s.add_object(SceneObject("far", footprint=foot, height=1.5, position=(500, 0, 0)))
    rt = RayTracer(s, max_depth=0, ground=False)
    a = radar_echoes(rt, [0, 0, 1.0], [[0, 0.01, 1.0]], "o", 10e9)
    assert list(s.objects) == ["o", "far"]
    s.step(1e-4)
    b = radar_echoes(rt, [0, 0, 1.0], [[0, 0.01, 1.0]], "o", 10e9)
    moved = -(b.delay[0, 0] - a.delay[0, 0]) / 1e-4 * 10e9
    assert abs(moved) > 50 and a.doppler[0, 0] == pytest.approx(moved, rel=1e-3)


def test_leaves_do_not_fall_with_the_rain():
    from propagon.volumes import _motion, oak, rain
    both = oak(density=1e-3) + rain(50)

    class V:
        medium, wind, time, shift, velocity = both, np.zeros(3), 0.5, np.zeros(3), np.zeros(3)

    class Pack:
        volumes = [V]
    noise = np.random.default_rng(0).random((4000, 7))
    _, speed = _motion(Pack, np.zeros(4000, int), noise, 28e9)
    falls = speed[:, 2] < 0
    s = [m.optics(28e9).scatter for m in (oak(density=1e-3), rain(50))]
    assert falls.mean() == pytest.approx(s[1] / sum(s), abs=0.03) and speed[falls, 2].min() < -5


def test_traffic_stands_on_the_ground():
    from propagon.atlas.format import DeviceSet
    from propagon.atlas.special import add_traffic
    x = np.arange(-200, 201, 10.0)
    s = Scene()
    ter = Terrain(x, x, np.tile(30 + 0.1 * x, (len(x), 1)))
    ter.add_to(s)
    q = np.linspace(-150, 150, 40)
    cars = add_traffic(s, DeviceSet("route", np.c_[q, 0 * q, ter.height(q, 0 * q) + 1.5]), n=6)
    assert cars and all(abs(o.position[2] - ter.height(o.position[0], o.position[1])) < 1e-6 for o in cars)


def test_warnings_for_what_rays_leave_out():
    s = Scene()
    s.add_building(BLOCK, height=10, material=pg.Material("ferrite", 10, 0, 0.1, 0, permeability=5.0))
    with pytest.warns(UserWarning, match="ferrite"):
        RayTracer(s)
    pytest.importorskip("torch")
    from propagon.difftrace import DiffTracer
    t = Scene()
    t.add_building(BLOCK, height=10, material=dataclasses.replace(pg.get_material("concrete"), name="blocks", surface=object()))
    with pytest.warns(UserWarning, match="inner structure"):
        DiffTracer(RayTracer(t), F)
