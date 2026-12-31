"""Files of other programs, saved materials and setup files: what went wrong in 9.0.0."""
import json
import struct
import warnings
from dataclasses import replace

import numpy as np
import pytest

import propagon as pg
from propagon import config as pc
from propagon.materials import MATERIALS, Material, get_material, layered_material, material_from_dict, material_to_dict
from propagon.scene import Scene, polygon_faces, read_obj, read_ply
from propagon.sceneio import load_scene, save_scene

L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]           # 3 m²; its triangles from one corner cover 4


def area(v, f):
    t = np.asarray(v)[np.asarray(f)]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()


def normal(v, f):
    t = np.asarray(v, float)[np.asarray(f)]
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


# --------------------------------------------------------------------------- #
# polygons
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("plane", [lambda x, y: (x, y, 5), lambda x, y: (5, x, y), lambda x, y: (y, 5, x), lambda x, y: (x, x, y)])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("first", range(6))
def test_polygon_with_a_notch(plane, turned, first):
    p = L_SHAPE[first:] + L_SHAPE[:first]
    v = np.array([plane(*q) for q in (p[::-1] if turned else p)], float)
    f = polygon_faces(v, range(6))
    whole = 3 * np.linalg.norm(np.subtract(plane(1, 0), plane(0, 0))) * np.linalg.norm(np.subtract(plane(0, 1), plane(0, 0)))
    assert len(f) == 4 and area(v, f) == pytest.approx(whole)
    want = np.cross(np.subtract(plane(1, 0), plane(0, 0)), np.subtract(plane(0, 1), plane(0, 0))) * (-1 if turned else 1)
    assert (normal(v, f) @ want > 0).all()                          # every triangle looks the way the polygon does


def test_obj_polygon_mark_and_continued_line(tmp_path):
    v = "".join(f"v {x} 0 {y}\n" for x, y in L_SHAPE)
    (tmp_path / "wall.obj").write_text("\ufeff" + v + "f 1 2 3 \\\n4 5 6\n", encoding="utf-8")
    assert area(*read_obj(tmp_path / "wall.obj")) == pytest.approx(3)


def test_ply_other_properties(tmp_path):
    pts = np.array([(x, y, 0) for x, y in L_SHAPE], float)
    head = ("ply\nformat {} 1.0\nelement vertex 6\nproperty float nx\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty uchar flags\nproperty list uchar float texcoord\nproperty list uchar int vertex_indices\nend_header\n")
    (tmp_path / "a.ply").write_text(head.format("ascii") + "".join(f"9 {x:g} {y:g} {z:g}\n" for x, y, z in pts)
                                    + "7 4 0.5 0.5 1 1 6 0 1 2 3 4 5\n")
    (tmp_path / "b.ply").write_bytes(head.format("binary_little_endian").encode()
                                     + b"".join(struct.pack("<4f", 9, *p) for p in pts)
                                     + struct.pack("<BB4fB6i", 7, 4, 0.5, 0.5, 1, 1, 6, 0, 1, 2, 3, 4, 5))
    for name in ("a.ply", "b.ply"):
        v, f = read_ply(tmp_path / name)
        np.testing.assert_allclose(v, pts)
        assert len(f) == 4 and area(v, f) == pytest.approx(3)


# --------------------------------------------------------------------------- #
# materials in files
# --------------------------------------------------------------------------- #
def special_walls():
    core = Material("my-foam", 1.1, 0.0, 0.0001, 0.0)                # not registered
    return [layered_material("my-sandwich", [("concrete", 0.05), (core, 0.1), ("itu-glass", 0.01)], register=False),
            Material("my-ferrite", 10.0, 0.1, 0.5, 0.2, (2.0, 30.0), thickness=0.01, permeability=50.0,
                     bands=((9.0, 0.0, 0.4, 0.0, 30.0, 90.0),)),
            replace(MATERIALS["absorber"], name="my-absorber")]


@pytest.mark.parametrize("m", special_walls(), ids=lambda m: m.name)
def test_material_as_json(m):
    r = material_from_dict(json.loads(json.dumps(material_to_dict(m))))
    assert (r.name, r.absorber, r.permeability, r.bands, r.f_range_ghz) == (m.name, m.absorber, m.permeability, m.bands, m.f_range_ghz)
    assert r.transmission_loss_db(3.5e9) == pytest.approx(m.transmission_loss_db(3.5e9), abs=1e-12)


def walls(*materials):
    s = Scene()
    for k, m in enumerate(materials):
        s.add_mesh(np.array([(5 * k, 0, 0), (5 * k, 4, 0), (5 * k, 4, 3), (5 * k, 0, 3)], float), [(0, 1, 2), (0, 2, 3)],
                   material=m, name=f"wall {k}")
    return s


@pytest.mark.parametrize("ext", [".glb", ".gltf"])
def test_gltf_keeps_every_value(tmp_path, ext):
    ms = special_walls()
    back = {m.name: m for m in load_scene(save_scene(walls(*ms), tmp_path / f"s{ext}"), ground="keep").materials}
    for m in ms:
        r = back[m.name]
        assert (r.absorber, r.permeability, r.bands, len(r.layers)) == (m.absorber, m.permeability, m.bands, len(m.layers))
        assert r.transmission_loss_db(3.5e9) == pytest.approx(m.transmission_loss_db(3.5e9), abs=1e-9)


def test_mitsuba_says_what_it_loses_and_keeps_names_apart(tmp_path):
    ms = [replace(MATERIALS["concrete"], name=n, a=a) for n, a in (("wall a", 3.0), ("wall_a", 7.0))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = save_scene(walls(*ms), tmp_path / "s.xml", fc=3.5e9)
    assert sorted(m.a for m in load_scene(p).materials) == [3.0, 7.0]
    with pytest.warns(UserWarning, match="layers"):
        save_scene(walls(special_walls()[0]), tmp_path / "t.xml", fc=3.5e9)
    with pytest.warns(UserWarning, match="permeability"):
        save_scene(walls(special_walls()[1]), tmp_path / "u.xml", fc=3.5e9)


def gltf(tmp_path, values, ctype, extra=None, **accessor):
    import base64
    raw = np.asarray(values).tobytes()
    g = dict(asset=dict(version="2.0"), scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
             meshes=[dict(primitives=[dict(attributes=dict(POSITION=0))])],
             accessors=[dict(bufferView=0, componentType=ctype, count=len(values), type="VEC3", **accessor)],
             bufferViews=[dict(buffer=0, byteLength=len(raw))],
             buffers=[dict(byteLength=len(raw), uri="data:;base64," + base64.b64encode(raw).decode())], **(extra or {}))
    (tmp_path / "m.gltf").write_text(json.dumps(g))
    return tmp_path / "m.gltf"


def test_gltf_integers_and_compression(tmp_path):
    v = np.array([(0, 0, 0), (32767, 0, 0), (0, 32767, -32767)], "<i2")
    s = load_scene(gltf(tmp_path, v, 5122, dict(extensionsRequired=["KHR_mesh_quantization"]), normalized=True), ground="keep", z_up=True)
    np.testing.assert_allclose(np.ptp(s.triangles()[0].reshape(-1, 3), 0), 1)
    with pytest.raises(ValueError, match="KHR_draco_mesh_compression"):
        load_scene(gltf(tmp_path, v, 5122, dict(extensionsRequired=["KHR_draco_mesh_compression"])))


def test_two_sites_with_a_material_of_one_name():
    from propagon.twin import SiteModel

    def site(a):
        s = walls(Material("test-own-wall", a, 0.0, 0.01, 0.0))
        d = SiteModel.from_scene(s).to_dict()
        return json.loads(json.dumps(d))
    d3, d9 = site(3.0), site(9.0)
    for k in [k for k in MATERIALS if k.startswith("test-own-wall")]:           # as in a new session
        del MATERIALS[k]
    got = []
    for d in (d3, d9, d3):
        s = SiteModel.from_dict(d)
        got.append(get_material(next(iter(s.things["mesh"].values()))["material"]).a)
    assert got == [3.0, 9.0, 3.0]


# --------------------------------------------------------------------------- #
# setup files
# --------------------------------------------------------------------------- #
SETUP = {"simulation": {"model": "raytrace", "fc": 3.5e9}, "scene": {"city_grid": {"n_x": 2, "n_y": 2}},
         "transmitters": [{"position": [40, -40, 10]}], "receivers": {"positions": [[40, 80, 1.5]]}}


def test_misspelled_settings(tmp_path, capsys):
    bad = json.loads(json.dumps(SETUP))
    bad["simulation"]["frequency"] = 5e9
    bad["raytrace"] = {"max_dept": 1}
    bad["scene"]["city_grid"]["blok"] = 3
    with pytest.warns(UserWarning, match="simulation.frequency"):
        pc.load_config(json.loads(json.dumps(bad)))
    (tmp_path / "s.json").write_text(json.dumps(bad))
    assert pc.main(["check", str(tmp_path / "s.json")]) == 1
    out = capsys.readouterr().out
    assert "simulation.frequency" in out and "max_depth?" in out and "block?" in out
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.load_config(pc.EXAMPLE)
        pc.load_config(SETUP)


def test_setup_check_finds_more(tmp_path, capsys):
    with pytest.raises(ValueError, match="receiver"):
        pc.load_config(dict(SETUP, receivers={"positions": [[1, 2]]}))
    with pytest.raises(FileNotFoundError):
        pc.load_config(str(tmp_path / "none.toml"))
    (tmp_path / "s.json").write_text(json.dumps(dict(SETUP, scene={"mesh": "none.obj"})))
    assert pc.main(["check", str(tmp_path / "s.json")]) == 1 and "none.obj" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pc.main(["dataset", "csi", "-n", "0"])
    with pytest.raises(SystemExit):
        pc.main(["dataset", "csi", "--out", str(tmp_path / "none" / "x.npz")])


def test_setup_text(tmp_path):
    cfg = pc.load_config(dict(SETUP, output={"dir": "Büro 办公室 🗼 \"x\"\n\x7f"}))
    assert pc.load_config(pc.to_toml(cfg)) == cfg
    pc.save_config(cfg, tmp_path / "s.toml")
    raw = (tmp_path / "s.toml").read_bytes()
    raw.decode("utf-8")
    (tmp_path / "s.toml").write_bytes(b"\xef\xbb\xbf" + raw)         # as Notepad may save it
    assert pc.load_config(tmp_path / "s.toml") == cfg


def test_results_as_json_and_csv(tmp_path):
    def strict(x):
        raise AssertionError(f"{x} is not JSON")
    far = dict(SETUP, receivers={"positions": [[-40, 80, 1.5]]}, raytrace={"max_depth": 0, "diffraction": False},
               output={"dir": "a", "formats": ["json"]})
    pc.run_config(far, base_dir=str(tmp_path))
    s = json.loads((tmp_path / "a" / "summary.json").read_text(encoding="utf-8"), parse_constant=strict)
    assert s["links"][0]["gain_db"] is None
    stat = {"simulation": {"model": "3gpp"}, "transmitters": SETUP["transmitters"],
            "receivers": {"positions": [[40, 80, 1.5], [90, 9, 1.5]]}, "output": {"dir": "b", "formats": ["csv"]}}
    pc.run_config(stat, base_dir=str(tmp_path))
    rows = (tmp_path / "b" / "links.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[0].startswith("tx,rx,state,loss_db")
    cov = {"simulation": {"model": "coverage"}, "transmitters": SETUP["transmitters"],
           "receivers": {"grid": {"x": [-50, 50, 3], "y": [-50, 50, 4]}}, "output": {"dir": "c", "formats": ["csv"]}}
    pc.run_config(cov, base_dir=str(tmp_path))
    assert len((tmp_path / "c" / "coverage.csv").read_text().splitlines()) == 13


def test_each_result_is_computed_once_per_transmitter(monkeypatch):
    """The time of a run grew with the square of the number of receivers."""
    from propagon.raytrace import Paths
    cfg = dict(SETUP, transmitters=[{"position": [40, -40, 10]}, {"position": [-40, 40, 10]}],
               receivers={"grid": {"x": [-60, 60, 7], "y": [-60, 60, 6], "z": 1.5}}, raytrace={"max_depth": 1})
    calls = []
    for name in ("gain_db", "los", "delay_spread"):
        monkeypatch.setattr(Paths, name, lambda self, *a, _n=name, _f=getattr(Paths, name), **kw: calls.append(_n) or _f(self, *a, **kw))
    res = pc.run_config(cfg, write=False)
    assert all(calls.count(n) == 2 for n in ("gain_db", "los", "delay_spread"))
    links = res["summary"]["links"]
    assert [(x["tx"], x["rx"]) for x in links] == [(k, i) for k in range(2) for i in range(42)]
    for name, want in (("gain_db", lambda p: p.gain_db()), ("n_paths", lambda p: p.n_paths), ("los", lambda p: p.los()),
                       ("delay_spread_ns", lambda p: p.delay_spread() * 1e9)):
        np.testing.assert_array_equal([x[name] for x in links], np.concatenate([want(p) for p in res["paths"]]))
    assert {type(x) for x in links[0].values()} == {int, float, bool}


# --------------------------------------------------------------------------- #
# traffic and recordings
# --------------------------------------------------------------------------- #
def test_sumo_vehicle_and_person_with_one_id(tmp_path):
    from propagon.multimodal import read_sumo_fcd
    p = tmp_path / "fcd.xml"
    p.write_text('<fcd-export><timestep time="0"><vehicle id="0" x="1" y="2" angle="90" speed="5" type="car"/>'
                 '<vehicle id="1" x="9" y="2" angle="90" speed="5" type="car"/>'
                 '<person id="0" x="50" y="60" angle="0" speed="1" type="ped"/></timestep></fcd-export>')
    t = read_sumo_fcd(p)
    assert t.names == ["0", "1", "person 0"] and t.kinds[2] == "pedestrian"
    np.testing.assert_allclose(t.position[0, 2, :2], (50, 60))


def test_recording_in_a_loop_leaves_its_reports_alone():
    from propagon.twin import Replay, Report
    items = [Report(0.0, "a", {"x": -80}), Report(1.0, "a", {"x": -81})]
    r = Replay(items, loop=True)
    assert [len(r.poll(t)) for t in (0.5, 1.0, 1.5, 2.5)] == [1, 1, 1, 1]
    assert [x.time for x in items] == [0.0, 1.0]


def test_data_files_are_read_as_utf8():
    """Windows in Chinese or Japanese reads text files in another encoding unless told."""
    import ast
    from pathlib import Path
    wrong = []
    for f in Path(pg.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "read_text" and not n.args \
                    and not any(k.arg == "encoding" for k in n.keywords):
                wrong.append(f"{f.name}:{n.lineno}")
    assert not wrong


def test_same_seed_with_every_numpy(monkeypatch):
    """NumPy 2 prints its numbers in another way, and seeds are made from what is printed."""
    from propagon import random_fields as rf
    key = ("a", np.float64(1.5), (np.float64(-0.1),), [np.int64(3), None], {"k": np.bool_(True)}, 2.5)
    want = "('a', np.float64(1.5), (np.float64(-0.1),), [np.int64(3), None], {'k': np.True_}, 2.5)"
    assert rf.key_text(key) == want
    if int(np.__version__.split(".")[0]) >= 2:                       # as if this were the older one
        with np.printoptions(legacy="1.25"):
            monkeypatch.setattr(rf.np, "__version__", "1.26.4")
            assert rf.key_text(key) == want


def test_a_drop_of_one_seed():
    s = pg.Simulation("UMi", fc=28e9, seed=1)
    c = s.run(pg.Transmitter(position=np.array([0, 0, 10.0])), pg.Receiver(position=np.array([50.0, 20, 1.5])))
    np.testing.assert_allclose(np.sort(np.abs(c.coeff).ravel())[-2:], [7.61971822e-07, 1.18004219e-05], rtol=1e-6)


def test_site_from_a_scene_keeps_every_object():
    from propagon.objects import SceneObject
    from propagon.twin import SiteModel
    s = pg.Scene()
    s.add_object(SceneObject("box", footprint=[[0, 0], [4, 0], [4, 2], [0, 2]], height=1.5, base=0.5, scale=2.0,
                             position=(5, 5, 1), orientation=(90, 0, 0)))          # its position is a corner
    tip = dict(vertices=[[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0], [0, 0, 2]], faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    s.add_object(SceneObject("tent", position=(-8, 5, 0), **tip))
    s.add_object(SceneObject("cart", position=(-8, 25, 0), velocity=(3, 0, 0), **tip))
    site = SiteModel.from_scene(s)
    assert list(site.things["object"]) == ["box", "cart"] and list(site.things["mesh"]) == ["tent"]
    assert site.things["object"]["cart"]["velocity"] == [3, 0, 0]
    for q in ("box", "cart"):
        a, b = (z.objects[q].world_triangles().reshape(-1, 3) for z in (s, site.scene))
        np.testing.assert_allclose([a.min(0), a.max(0)], [b.min(0), b.max(0)], atol=1e-9)
    np.testing.assert_allclose(np.array(site.things["mesh"]["tent"]["vertices"]).max(0), [-6, 6, 2])
