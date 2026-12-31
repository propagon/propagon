"""Scene files (2.9): Mitsuba XML and glTF in and out, the 3D viewer."""
import json

import numpy as np
import pytest

import propagon as pg
from propagon import sceneio


def _sorted_tris(scene):
    t = np.round(scene.triangles()[0].reshape(-1, 9), 3)
    return t[np.lexsort(t.T[::-1])]


def _city():
    sc = pg.city_grid(3, 3, seed=2, material="itu-brick")
    sc.add_object(pg.objects.car(name="car 1", position=(10.0, 3.5, 0.0), orientation=(20.0, 0, 0)))
    sc.add_object(pg.objects.bus(name="bus", position=(-20.0, -3.5, 0.0)))
    return sc


@pytest.mark.parametrize("ext", ["xml", "glb", "gltf"])
def test_round_trip(tmp_path, ext):
    sc = _city()
    kw = dict(fc=3.5e9) if ext == "xml" else {}
    path = pg.save_scene(sc, tmp_path / f"city.{ext}", **kw)
    back = pg.load_scene(path, objects=lambda n: n.startswith(("car", "bus")))
    assert np.array_equal(_sorted_tris(sc), _sorted_tris(back))
    assert {m.name for m in back.materials} == {"itu-brick", "itu-metal"}
    assert len(back.objects) == 2
    # the written ground square became the ground plane again
    assert back.ground_plane and back.ground_z == pytest.approx(0.0)
    assert back.import_report["ground"]["shape"] == "ground"
    # the paths are the same
    rx = [[40.0, 60.0, 1.5], [-40.0, 40.0, 1.5], [0.0, -40.0, 1.5]]
    p0 = pg.RayTracer(sc, max_depth=2).trace([40, 0, 25], rx, 3.5e9)
    p1 = pg.RayTracer(back, max_depth=2).trace([40, 0, 25], rx, 3.5e9)
    assert p0.valid.sum() > 5
    assert np.allclose(np.sort(p0.delay[p0.valid]), np.sort(p1.delay[p1.valid]), atol=1e-12)


def test_mitsuba_primitives_transforms_and_materials(tmp_path):
    (tmp_path / "meshes").mkdir()
    sceneio._write_ply(tmp_path / "meshes" / "tri.ply", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    (tmp_path / "s.xml").write_text("""<scene version="3.0.0">
  <default name="h" value="2"/>
  <bsdf type="itu-radio-material" id="glass"><string name="type" value="glass"/>
    <float name="thickness" value="0.02"/></bsdf>
  <bsdf type="twosided" id="mat-itu_wood"><bsdf type="diffuse"/></bsdf>
  <bsdf type="radio-material" id="custom"><float name="relative_permittivity" value="4.5"/>
    <float name="conductivity" value="0.02"/><float name="thickness" value="0.3"/>
    <float name="scattering_coefficient" value="0.4"/></bsdf>
  <shape type="rectangle" id="floor">
    <transform name="to_world"><scale value="100"/></transform><ref id="custom"/></shape>
  <shape type="cube" id="box">
    <transform name="to_world"><scale x="2" y="1" z="$h"/><rotate z="1" angle="90"/>
      <translate x="10" y="0" z="2"/></transform>
    <ref id="glass"/></shape>
  <shape type="ply" id="mesh-tri"><string name="filename" value="meshes/tri.ply"/>
    <transform name="to_world"><translate value="0 0 5"/></transform><ref id="mat-itu_wood"/></shape>
  <shape type="sphere" id="ball"><float name="radius" value="0.5"/><point name="center" x="0" y="20" z="3"/>
    <bsdf type="diffuse"/></shape>
  <shape type="shapegroup" id="ignored"/>
</scene>""")
    sc = pg.load_scene(tmp_path / "s.xml")
    names = {m.name for m in sc.materials}
    assert "itu-glass 0.02 m" in names and "itu-wood" in names
    assert sc.ground_material.name == "custom" and sc.ground_material.relative_permittivity(1e9) == 4.5
    assert sc.import_report["scattering_coefficient"] == {"custom": 0.4}
    assert "ignored (type shapegroup)" in sc.import_report["skipped"]
    assert "ball" in sc.import_report["unmatched"]
    lo, hi = sc.bounds()
    # the cube: 4 x 2 x 4 m, turned by 90 degrees, centred at (10, 0, 2)
    tris, mats, kinds, blk = sc.triangles()
    box = tris[[sc.materials[m].name == "itu-glass 0.02 m" for m in mats]].reshape(-1, 3)
    assert np.allclose(box.min(0), [9, -2, 0]) and np.allclose(box.max(0), [11, 2, 4])
    assert np.allclose(hi[2], 5.0)
    # ground="keep": the floor stays a mesh and there is no plane
    keep = pg.load_scene(tmp_path / "s.xml", ground="keep")
    assert not keep.ground_plane and len(keep.triangles()[0]) == len(sc.triangles()[0]) + 2


def test_no_ground_shape_means_no_plane(tmp_path):
    sc = pg.Scene()
    sc.add_mesh(*pg.mesh.icosphere(1, radius=2.0, center=(0, 0, 5)), material="itu-metal", name="ball")
    sc.ground_plane = False
    pg.save_scene(sc, tmp_path / "b.xml")
    back = pg.load_scene(tmp_path / "b.xml")
    assert not back.ground_plane
    assert not pg.RayTracer(back).use_ground


def test_gltf_node_transforms_and_y_up(tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 0, -1]], "<f4")       # Y-up: the triangle lies on the floor
    f = np.array([0, 1, 2], "<u4")
    blob = v.tobytes() + f.tobytes()
    import base64
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"name": "parent", "translation": [0, 3, 0], "children": [1]},
                   {"name": "Concrete wall", "mesh": 0, "scale": [2, 2, 2]}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
         "materials": [{"name": "Concrete_rough"}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                       {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                         {"buffer": 0, "byteOffset": 36, "byteLength": 12}],
         "buffers": [{"byteLength": 48, "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}
    (tmp_path / "t.gltf").write_text(json.dumps(g))
    sc = pg.load_scene(tmp_path / "t.gltf", ground="keep")
    t = sc.triangles()[0][0]
    assert np.allclose(sorted(map(tuple, np.round(t, 6))), sorted([(0, 0, 3), (2, 0, 3), (0, 2, 3)]))
    assert sc.materials[0].name == "itu-concrete"


def test_viewer_page(tmp_path):
    sc = _city()
    rt = pg.RayTracer(sc, max_depth=2)
    p = rt.trace([40, 0, 25], [[40.0, 60.0, 1.5], [-40.0, 40.0, 1.5]], 3.5e9)
    surf = pg.radiomap.ground(np.arange(-60, 61, 6.0), np.arange(-60, 61, 6.0), scene=sc)
    rm = pg.radio_map([[40, 0, 25]], surf, 3.5e9, scene=sc, max_depth=1, diffraction=False)
    v = pg.show(sc, paths=p, radio_map=rm, title="test", filename=tmp_path / "v.html")
    html = (tmp_path / "v.html").read_text()
    assert "PropagonViewer" in html and html.startswith("<!DOCTYPE html>")
    d = v.data
    assert {m["kind"] for m in d["meshes"]} == {"building", "object", "ground"}
    assert d["paths"]["count"] == int(p.valid.sum())
    assert d["map"]["legend"]["label"].startswith("Received power")
    assert len(d["tx"]) == 2 and len(d["rx"]) == 2          # the paths' TX and the map's site
    assert "<iframe" in v._repr_html_()


def test_mitsuba_material_ids_do_not_use_reserved_names(tmp_path):
    """Sionna RT refuses a radio-material called mat-concrete, mat-glass, ... (3.2)."""
    sc = pg.Scene(ground_material="medium-dry-ground")
    sc.add_building([[0, 0], [10, 0], [10, 10], [0, 10]], 12.0, material="concrete", roof_material="itu-metal")
    xml = pg.save_scene(sc, tmp_path / "scene.xml", fc=3.5e9).read_text()
    assert 'id="mat-concrete"' not in xml and 'id="mat-propagon-concrete"' in xml
    assert 'id="mat-itu-metal"' in xml
    back = pg.load_scene(tmp_path / "scene.xml")
    eps = {round(m.relative_permittivity(3.5e9), 3) for m in back.materials}
    assert round(pg.get_material("concrete").relative_permittivity(3.5e9), 3) in eps


def test_terrain_without_triangles_is_drawn_and_exported(tmp_path):
    """A terrain for ``terrain_waves`` alone has no triangles in the scene; the view and the files show its hills."""
    x = np.arange(-100, 101, 10.0)
    z = 20 * np.exp(-(x[None] ** 2 + x[:, None] ** 2) / 2000)
    s = pg.Scene()
    pg.terrain.Terrain(x, x, z).add_to(s, mesh=False)
    s.add_building([(40, -5), (50, -5), (50, 5), (40, 5)], 10)
    m = {q["name"]: q for q in pg.sceneio.scene_meshes(s)}["terrain"]
    assert m["vertices"][:, 2].max() == pytest.approx(20) and len(m["faces"]) == 800
    assert "terrain" in [q["name"] for q in pg.viewer.scene_data(s)["meshes"]]
    back = pg.sceneio.load_gltf(pg.sceneio.save_gltf(s, tmp_path / "hill.glb"), ground="keep")
    assert back.bounds()[1][2] == pytest.approx(20, abs=1e-3)
    before = pg.Scene()
    pg.terrain.Terrain(x, x, z).add_to(before)                        # with triangles nothing is added twice
    assert sum(len(q["faces"]) for q in pg.sceneio.scene_meshes(before) if q["kind"] == "mesh") == 800


def test_a_view_without_any_path():
    p = pg.RayTracer(pg.city_grid(2, 2), max_depth=1).trace([0, 0, 25], [[30, 30, 1.5]], 3.5e9)
    assert pg.viewer.scene_data(paths=p, max_paths=0)["paths"] is None
