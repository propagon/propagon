"""Site-specific scenes: geometry, OpenStreetMap import, meshes, map-based LOS."""
import json
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
from propagon import scene as S
from propagon.materials import MATERIALS, get_material

OSM = Path(__file__).parent / "data" / "west_oakland.osm.bz2"


def test_materials_table_7_6_8_1():
    c = get_material("Concrete")
    assert c.permittivity(10e9).real == pytest.approx(5.31)
    sigma = 0.0326 * 10 ** 0.8095
    assert c.permittivity(10e9).imag == pytest.approx(-sigma / (2 * np.pi * 10e9 * 8.854187817e-12))
    assert MATERIALS["medium-dry-ground"].relative_permittivity(5e9) == pytest.approx(15 * 5 ** -0.1)
    with pytest.warns(UserWarning):
        MATERIALS["brick"].permittivity(28e9)
    with pytest.raises(KeyError):
        get_material("unobtainium")


def test_triangulation_concave():
    L = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], float)
    tris = S.triangulate(S.clean_polygon(L))
    def tri_area(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
    area = sum(tri_area(L[i], L[j], L[k]) for i, j, k in tris)
    assert len(tris) == 4 and area == pytest.approx(64.0)


def test_building_triangles_closed_and_cast():
    s = pg.Scene()
    s.add_building([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], height=20)
    assert s.n_triangles == 8 + 2
    t, i = s.cast([[5, 5, 100]], [[0, 0, -1]])          # hits the roof at z = 20
    assert t[0] == pytest.approx(80.0) and i[0] >= 0
    t, _ = s.cast([[-10, 5, 5]], [[1, 0, 0]])             # hits the west wall
    assert t[0] == pytest.approx(10.0)
    t, i = s.cast([[-10, 5, 25]], [[1, 0, 0]])            # above the roof: miss
    assert np.isinf(t[0]) and i[0] == -1


def test_los_and_inside():
    s = pg.city_grid(3, 3, block=60, street=20, height=30, seed=None)
    assert s.n_buildings == 9
    assert s.is_los([-40, -120, 1.5], [-40, 120, 1.5])        # along a street
    assert not s.is_los([-40, -120, 1.5], [40, 120, 1.5])     # through blocks
    assert s.is_los([0, 0, 200], [0, 40, 1.5])                # over the roof into the street
    assert not s.is_los([0, 0, 100], [0, 40, 1.5])            # clips the roof
    los = s.is_los([-40, -120, 1.5], np.array([[-40, 0, 1.5], [-45, 100, 1.5], [40, -40, 1.5]]))
    assert los.tolist() == [True, True, False]
    assert s.inside([0, 0, 10])[0] == 4 and s.inside([-40, 0, 10])[0] == -1
    assert s.depth_inside([0, 0, 10]) == pytest.approx(30.0)
    m = s.los_map([-40, -120, 10], np.linspace(-100, 100, 21), np.linspace(-100, 100, 21))
    assert set(np.unique(m)) == {-1, 0, 1}


def test_brute_force_agreement():
    s = pg.city_grid(4, 4, seed=3)
    rng = np.random.default_rng(1)
    a = rng.uniform(-150, 150, (300, 3)); a[:, 2] = rng.uniform(1, 50, 300)
    b = rng.uniform(-150, 150, (300, 3)); b[:, 2] = 1.5
    fast = s.is_los(a, b)
    tris = s.triangles()[0]
    slow = []
    for p, q in zip(a, b):
        hit = False
        for t in tris:
            e1, e2 = t[1] - t[0], t[2] - t[0]
            d = q - p
            h = np.cross(d, e2); det = e1 @ h
            if abs(det) < 1e-14:
                continue
            f = 1 / det; sv = p - t[0]; u = f * (sv @ h); qv = np.cross(sv, e1); v = f * (d @ qv)
            tt = f * (e2 @ qv)
            if u >= 0 and v >= 0 and u + v <= 1 and 1e-6 < tt < 1 - 1e-6:
                hit = True
                break
        slow.append(not hit)
    assert (fast == np.array(slow)).mean() > 0.995


def test_from_osm_xml():
    s = pg.from_osm(OSM)
    assert s.n_buildings == 23 and s.origin is not None
    lo, hi = s.bounds()
    assert np.all(hi[:2] - lo[:2] < 600)
    assert S.building_height({"building:levels": "3", "roof:levels": "1"}) == (12.0, 0.0)
    assert S.building_height({"height": "40 ft"})[0] == pytest.approx(12.192)
    assert S.building_height({"height": "30", "min_height": "10"}) == (20.0, 10.0)
    assert S.building_height({}, default_height=7) == (7.0, 0.0)


def test_from_overpass_json_geometry():
    lat0, lon0 = 48.1, 11.5
    ring = [(lat0, lon0), (lat0, lon0 + 0.0003), (lat0 + 0.0002, lon0 + 0.0003), (lat0 + 0.0002, lon0), (lat0, lon0)]
    doc = {"elements": [{"type": "way", "id": 1, "tags": {"building": "yes", "height": "25",
                                                          "building:material": "brick"},
                         "geometry": [{"lat": a, "lon": b} for a, b in ring]}]}
    s = pg.from_osm(json.dumps(doc), origin=(lat0, lon0))
    b = s.buildings[0]
    assert b.height == 25 and get_material(b.material).name == "brick"
    w = b.footprint[:, 0].max() - b.footprint[:, 0].min()
    h = b.footprint[:, 1].max() - b.footprint[:, 1].min()
    assert w == pytest.approx(0.0003 * np.pi / 180 * 6378137 * np.cos(np.radians(lat0)), rel=3e-3)
    assert h == pytest.approx(0.0002 * np.pi / 180 * 6367000, rel=3e-3)
    lat, lon = S.latlon_from_enu(*S.enu_from_latlon(lat0 + 1e-3, lon0 - 2e-3, (lat0, lon0)), (lat0, lon0))
    assert lat == pytest.approx(lat0 + 1e-3) and lon == pytest.approx(lon0 - 2e-3)
    assert "around:300" in S.overpass_query(lat0, lon0, 300)


def test_obj_and_ply_roundtrip(tmp_path):
    s = pg.city_grid(2, 2, seed=0)
    s.to_obj(tmp_path / "c.obj")
    m = pg.from_mesh(tmp_path / "c.obj")
    assert m.n_triangles == s.n_triangles
    v, f = S.read_obj(tmp_path / "c.obj")
    ply = ["ply", "format ascii 1.0", f"element vertex {len(v)}", "property float x", "property float y",
           "property float z", f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    ply += [f"{a} {b} {c}" for a, b, c in v] + [f"3 {a} {b} {c}" for a, b, c in f]
    (tmp_path / "c.ply").write_text("\n".join(ply) + "\n")
    p = pg.from_mesh(tmp_path / "c.ply")
    rng = np.random.default_rng(0)
    a = rng.uniform(-100, 100, (100, 3)); b = rng.uniform(-100, 100, (100, 3))
    assert np.array_equal(s.is_los(a, b), p.is_los(a, b))
    # binary little-endian
    head = "\n".join(ply[:2]).replace("ascii", "binary_little_endian") + "\n" + "\n".join(ply[2:9]) + "\n"
    body = np.asarray(v, "<f4").tobytes() + b"".join(
        np.array([3], "u1").tobytes() + np.asarray(t, "<i4").tobytes() for t in f)
    (tmp_path / "b.ply").write_bytes(head.encode() + body)
    vb, fb = S.read_ply(tmp_path / "b.ply")
    assert np.allclose(vb, v, atol=1e-3) and np.array_equal(fb, f)


def test_simulation_uses_scene_los_and_indoor():
    s = pg.city_grid(3, 3, block=60, street=20, height=30, seed=None)
    sim = pg.Simulation("UMi", 28e9, seed=1, scene=s)
    bs = pg.Transmitter([-40, -120, 10])
    street = sim.large_scale(bs, pg.Receiver(pg.Track.static([-40, 100, 1.5])))
    behind = sim.large_scale(bs, pg.Receiver(pg.Track.static([40, 100, 1.5])))
    inside = sim.large_scale(bs, pg.Receiver(pg.Track.static([0, 20, 1.5])))
    assert street["state"] == "LOS" and behind["state"] == "NLOS" and inside["state"] == "O2I"
    assert inside["d2d_in"] == pytest.approx(10.0)
    ch = sim.run(bs, pg.Receiver(pg.Track.static([-40, 100, 1.5])))
    assert ch.los
