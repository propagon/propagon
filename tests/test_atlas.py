"""Propagon Atlas: scenario files (2.10), generator (2.11), dataset tools (2.12), city pipeline (2.13)."""
import json
import warnings
import zipfile

import numpy as np
import pytest

import propagon as pg
from propagon import atlas
from propagon.raytrace import RayTracer

warnings.filterwarnings("ignore", message=".*extrapolated.*")


@pytest.fixture(scope="module")
def scen(tmp_path_factory):
    sc = pg.city_grid(2, 2, block=40.0, street=20.0, seed=1) if "seed" in pg.city_grid.__code__.co_varnames \
        else pg.city_grid(2, 2, block=40.0, street=20.0)
    sc.add_object(pg.objects.car(position=(5.0, -30.0, 0.0), velocity=(10.0, 0, 0)))
    bs = np.array([[-45.0, -45.0, 60.0], [45.0, 45.0, 55.0]])
    g = atlas.user_grid(sc, 50.0, spacing=10.0)
    s = atlas.trace_scenario("unit", sc, {"bs": atlas.DeviceSet("bs", bs, "bs")}, {"grid": g, "bs": atlas.DeviceSet("bs", bs, "bs")},
                             [3.5e9, 28e9], pairs=[("bs", "grid"), ("bs", "bs")], max_depth=2, scattering=False,
                             meta=dict(city="Test"))
    path = s.save(tmp_path_factory.mktemp("atlas") / "unit")
    return s, path


def test_round_trip_and_exact_retrace(scen):
    s, path = scen
    assert path.endswith(".pgs")
    s2 = atlas.load(path)
    assert s2.carriers == [3.5e9, 28e9]
    assert s2.summary()["n_paths"] == s.summary()["n_paths"]
    for fc in s2.carriers:
        a, b = s.paths("bs", "grid", fc, 1), s2.paths("bs", "grid", fc, 1)
        np.testing.assert_allclose(a.gain_db(), b.gain_db(), rtol=1e-5)
        np.testing.assert_allclose(a.delay[a.valid], b.delay[b.valid])
    # the rebuilt scene and stored tracer settings give the same paths
    sc2 = s2.scene()
    assert sc2.n_buildings == s.scene().n_buildings and sc2.n_triangles == s.scene().n_triangles
    assert list(sc2.objects) == list(s.scene().objects)
    fresh = s2.make_tracer().trace(s2.tx_sets["bs"].positions[0], s2.rx_sets["grid"].positions, 28e9)
    stored = s2.paths("bs", "grid", 28e9, 0)
    np.testing.assert_allclose(fresh.gain_db(), stored.gain_db(), rtol=1e-4)
    assert s2.verify()


def test_manifest_mesh_and_checksums(scen, tmp_path):
    s, path = scen
    with zipfile.ZipFile(path) as z:
        man = json.loads(z.read("manifest.json"))
        assert man["format"] == "propagon-scenario" and man["meta"]["city"] == "Test"
        assert set(man["checksums"]) == {n[:-4] for n in z.namelist() if n.endswith(".npy")}
        names = z.namelist()
    m = atlas.load(path).mesh()
    assert m["faces"].max() < len(m["vertices"]) and len(m["kind"]) == len(m["faces"])
    assert set(np.unique(m["kind"])) <= {0, 1, 2, 3, 4} and 4 in m["kind"]          # walls, roofs, the car
    # damage one array: reading it must fail
    bad = tmp_path / "bad.pgs"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in names:
            data = zin.read(n)
            if n.endswith("delay.npy"):
                data = data[:-8] + b"\x00" * 8
            zout.writestr(n, data)
    s3 = atlas.load(bad)
    with pytest.raises(IOError):
        s3.verify()


def test_bs_to_bs_has_no_self_link(scen):
    s, _ = scen
    p = s.paths("bs", "bs", 28e9, 0)
    assert p.n_paths[0] == 0 and p.n_paths[1] > 0


def test_retrace_matches_trace_scenario(scen):
    # retrace at a new carrier: the same links as trace_scenario (no BS self link), no warnings
    s, path = scen
    s2 = atlas.load(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s2.retrace(28e9)
    for ts, rs in (("bs", "grid"), ("bs", "bs")):
        a, b = s.paths(ts, rs, 28e9, 0), s2.paths(ts, rs, 28e9, 0)
        np.testing.assert_array_equal(a.n_paths, b.n_paths)
        np.testing.assert_allclose(a.gain_db(), b.gain_db(), rtol=1e-4)
    assert s2.paths("bs", "bs", 28e9, 0).n_paths[0] == 0


def test_generator_matches_to_channel(scen):
    s, _ = scen
    P = dict(scenario=dict(tx_set="bs", rx_set="grid", carrier=28e9),
             tx_array=dict(rows=2, cols=2, polarization="X", element="3gpp", orientation=[45, 10, 0]),
             rx_array=dict(rows=1, cols=2), ofdm=dict(subcarriers=8, spacing=240e3, excess_delay=False))
    ds = atlas.generate(s, P)
    assert ds.H.shape == (2, len(s.rx_sets["grid"]), 2, 8, 8)
    p = s.paths("bs", "grid", 28e9, 1)
    r = int(np.nonzero(p.n_paths)[0][3])
    ch = p.to_channel(pg.AntennaArray(2, 2, "X", "3gpp"), pg.AntennaArray(1, 2), tx_orientation=(45, 10, 0),
                      rx_index=[r])[0]
    f = atlas.generator.subcarrier_offsets(ds.params["ofdm"])
    ref = np.moveaxis(ch.frequency_response(1.0, carriers=f, excess_delay=False)[0], 0, -1)
    np.testing.assert_allclose(ds.H[1, r], ref, atol=1e-6 * np.abs(ref).max())
    # deterministic
    np.testing.assert_array_equal(atlas.generate(s, P).H, ds.H)


def test_dataset_tools(scen, tmp_path):
    s, _ = scen
    ds = atlas.generate(s, dict(scenario=dict(carrier=3.5e9), ofdm=dict(subcarriers=4)))
    assert ds.rx_set == "grid"
    assert ds.sample(5).n_rx == 5 and ds.sample(5, "random", seed=3).n_rx == 5
    assert ds.sample(5, weight="power").n_rx == 5
    lo = ds.filter_paths(kinds=["LOS"])
    assert set(np.unique(lo.paths["kind"])) <= {0} and lo.n_paths.max() <= 1
    assert ds.filter_paths(max_order=1).paths["order"].max() <= 1
    assert ds.filter_paths(max_paths=2).n_paths.max() <= 2
    half = ds.within(x=(0, 100))
    assert np.all(half.rx_positions[:, 0] >= 0)
    m = atlas.merge(ds.select(np.arange(4)), ds.select(np.arange(4, ds.n_rx)))
    np.testing.assert_allclose(m.H, ds.H)
    assert ds.grid_select(step=2).n_rx < ds.n_rx
    assert ds.gain_map().shape == tuple(ds.grid["shape"])
    ts = ds.with_velocity(rx_velocity=(0, 20, 0)).time_series([0.0, 5e-4])
    assert ts.H.shape[0] == 2
    np.testing.assert_allclose(ts.H[0], ds.H, atol=1e-6 * np.abs(ds.H).max())
    st = ds.stats()
    assert 0 <= st["los_share"] <= 1 and st["n_rx"] == ds.n_rx
    f = ds.save(tmp_path / "d")
    d2 = atlas.load_dataset(f)
    np.testing.assert_array_equal(d2.H, ds.H)


def test_ground_from_dsm_and_base_stations():
    from propagon.terrain import Terrain
    x = np.arange(-200, 201, 10.0)
    X, Y = np.meshgrid(x, x)
    z = 0.02 * X                                           # an 8 m slope
    fp = np.array([[-20, -20], [20, -20], [20, 20], [-20, 20]], float)
    z_dsm = z + np.where((np.abs(X) <= 30) & (np.abs(Y) <= 30), 40.0, 0.0)     # a building in the surface model
    g = atlas.city.ground_from_dsm(Terrain(x, x, z_dsm), [fp], open_m=30.0, flat_m=1.0)
    assert g is not None and np.abs(g.z - z).max() < 1.5
    assert atlas.city.ground_from_dsm(Terrain(x, x, z_dsm * 0), [fp]) is None   # flat
    sc = pg.city_grid(3, 3)
    bs = atlas.place_base_stations(sc, 2)
    assert bs.shape == (2, 3) and np.linalg.norm(bs[0, :2] - bs[1, :2]) > 20
    tops = np.array([b.top for b in sc.buildings])
    assert np.min(np.abs(tops + 3.0 - bs[0, 2])) < 1e-6          # a roof mast (poles fill up the rest)
    assert np.all(sc.inside(bs) < 0)
    grid = atlas.user_grid(sc, 100.0, 10.0)
    assert np.all(sc.inside(grid.positions) < 0) and grid.grid["shape"] == [21, 21]


def test_roofs_of_equal_height_are_picked_in_map_order():
    # most roofs at the same 10 m: which of them get a mast must not depend on how the computer sorts equal values
    sc = pg.city_grid(10, 10, height=10.0)
    sc.set_building_heights({i: 11.0 + 0.5 * i for i in range(0, 100, 5)})
    bs = atlas.place_base_stations(sc, 3)
    assert np.allclose(bs, [[-90.707, 10.707, 31.5], [170.707, 10.707, 51.5], [-170.707, -170.707, 13.0]], atol=1e-3)


def test_city_scenario_on_given_scene(tmp_path):
    sc = pg.city_grid(2, 2)
    s = atlas.city_scenario("tiny", 41.0, -87.0, 60.0, carriers=[3.5e9], n_bs=2, grid_spacing=15.0, scene=sc,
                            tracer=dict(scattering=False), out=str(tmp_path / "tiny.pgs"))
    assert s.meta["setup"]["n_bs"] == 2 and ("bs", "bs") in {(l["tx_set"], l["rx_set"]) for l in s.links}
    idx = atlas.build_cities([dict(name="tiny2", lat=41.0, lon=-87.0, city="T", scene=sc)], str(tmp_path),
                             log=lambda m: None, radius_m=60.0, carriers=[3.5e9], n_bs=1, grid_spacing=20.0,
                             tracer=dict(scattering=False))
    e = idx["scenarios"]["tiny2"]
    assert e["city"] == "T" and len(e["sha256"]) == 64 and e["bytes"] > 0


def test_library_search_and_download(tmp_path, monkeypatch):
    import functools
    import http.server
    import threading
    from propagon.atlas import library
    sc = pg.city_grid(2, 2)
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    atlas.build_cities([dict(name="lib-a", lat=10.0, lon=20.0, city="Alpha", country="X", continent="Africa",
                             environment="urban", scene=sc),
                        dict(name="lib-b", lat=50.0, lon=8.0, city="Beta", country="Y", continent="Europe",
                             environment="dense-urban", scene=sc)],
                       str(srv_dir), log=lambda m: None, radius_m=60.0, carriers=[3.5e9, 28e9], n_bs=1,
                       grid_spacing=20.0, tracer=dict(scattering=False))
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    doc = atlas.make_library_index([srv_dir / "index.json"], "test-lib", base, out=tmp_path / "idx.json")
    assert doc["n_scenarios"] == 2
    monkeypatch.setenv(library.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.setattr(library, "_bundled_indexes", lambda: [doc])
    monkeypatch.setattr(library, "_INDEX", None)
    assert [r["name"] for r in atlas.search(continent="europe")] == ["lib-b"]
    assert [r["name"] for r in atlas.search(near=(10.1, 20.1, 50))] == ["lib-a"]
    assert atlas.search(carrier=28) and not atlas.search(carrier=60)
    assert [r["name"] for r in atlas.search("alpha")] == ["lib-a"]
    s = atlas.load("lib-a")                                   # downloads, checks, opens
    assert s.carriers == [3.5e9, 28e9]
    p = library.download("lib-a")                             # cached
    assert p.endswith("lib-a.pgs")
    with pytest.raises(KeyError):
        atlas.load("lib-zzz")
    httpd.shutdown()


def test_newer_library_takes_a_place_and_the_older_stays_reachable(tmp_path, monkeypatch):
    from propagon.atlas import library

    def doc(lib, names, base):
        return dict(library=lib, base_url=base, scenarios={n: dict(file=f"{n}.pgs", bytes=1, sha256="0" * 64,
                                                                   city="C", country="X", continent="Europe",
                                                                   environment="urban", lat=1.0, lon=2.0)
                                                           for n in names})
    old, new, newest = doc("t-2", ["x", "y"], "http://old"), doc("t-3", ["x"], "http://new"), doc("t-10", ["z"], "http://z")
    monkeypatch.setenv(library.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.setattr(library, "_bundled_indexes", lambda: [old, new, newest])
    monkeypatch.setattr(library, "_INDEX", None)
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "index.json").write_text(json.dumps(old))     # an index fetched earlier: still older
    idx = library.library_index()
    assert idx["scenarios"]["x"]["library"] == "t-3" and idx["scenarios"]["y"]["library"] == "t-2"
    assert sorted(idx["by_library"]) == ["t-10", "t-2", "t-3"]
    assert library.scenario_url("x") == "http://new/x.pgs"                 # the newest library that holds it
    assert library.scenario_url("x", library="t-2") == library.scenario_url("t-2/x") == "http://old/x.pgs"
    assert sorted(r["name"] for r in atlas.search(library="t-2")) == ["x", "y"]   # an older library stays whole
    assert sorted((r["name"], r["library"]) for r in atlas.search()) == [("x", "t-3"), ("y", "t-2"), ("z", "t-10")]
    assert library.is_library_name("t-2/x") and library.is_library_name("x")
    assert not library.is_library_name("nowhere/x") and not library.is_library_name("t-2/x.pgs")
    with pytest.raises(KeyError):
        library.scenario_url("y", library="t-3")
    with pytest.raises(KeyError):
        library.scenario_url("x", library="t-9")
    assert library._order("atlas-10") > library._order("atlas-2")


def test_special_scenes_and_variants():
    off = atlas.office_scene()
    assert off.n_buildings == 0 and off.n_triangles > 200       # walls are single sheets, not houses
    aps = atlas.special.ceiling_grid(120, 50, 3, xs=np.arange(-55, 60, 20.0), ys=[-13.5, 0, 13.5], scene=off)
    assert not np.any(atlas.special._occupied(off, aps.positions))
    fac = atlas.factory_scene(clutter_density=0.3)
    assert fac.n_buildings > 40
    sat = atlas.satellites(41.0, elevations=(90.0, 30.0), altitude_km=600)
    np.testing.assert_allclose(sat.positions[0], [0, 0, 600e3], atol=1e-6)
    el = np.degrees(np.arctan2(sat.positions[1, 2], np.hypot(*sat.positions[1, :2])))
    assert 25 < el < 30                                    # Earth curvature lowers the local elevation
    sc = pg.city_grid(3, 3)
    r = atlas.free_route(sc, 100.0)
    assert len(r) > 50 and np.all(sc.inside(r.positions) < 0) and np.all(np.diff(r.times) > 0)
    cars = atlas.add_traffic(sc, r, n=4)
    assert len(sc.objects) == len(cars) > 0
    g = atlas.aerial_grids(sc, 100.0, heights=(50.0,))
    assert list(g) == ["uav50"] and np.allclose(g["uav50"].positions[:, 2], 50.0)
    s = atlas.city_scenario("v", 41.0, -87.0, 80.0, carriers=[28e9], n_bs=1, grid_spacing=20.0, scene=pg.city_grid(2, 2),
                            tracer=dict(scattering=False), variants=("vehicle", "satellite"))
    assert {"route", "grid"} <= set(s.rx_sets) and "sat" in s.tx_sets
    p = s.paths("bs", "route", 28e9)
    assert np.abs(p.doppler[p.valid]).max() > 100        # 50 km/h at 28 GHz: up to 1.3 kHz


def test_bundled_library_1_index():
    from propagon.atlas import library
    hits = atlas.search(library="atlas-1")
    assert len(hits) == 100
    conts = {h["continent"] for h in hits}
    assert len(conts) == 6
    for h in hits:
        assert len(h["sha256"]) == 64 and h["bytes"] > 0
        assert h["carriers_ghz"] == [3.5, 7.0, 15.0, 28.0, 60.0, 140.0]
    url = library.scenario_url("chicago-loop", library="atlas-1")
    assert url.endswith("/atlas-1/chicago-loop.pgs") and library.scenario_url("atlas-1/chicago-loop") == url
    assert len(atlas.search(city="Chicago", carrier=28e9, library="atlas-1")) == 2


def test_bundled_library_2_index():
    """Library 2: 508 places in 136 countries, next to library 1 without a clash of names."""
    from propagon.atlas import library
    idx = library.library_index()
    libs = {d["library"]: d for d in idx["libraries"]}
    assert set(libs) >= {"atlas-1", "atlas-2"} and len(idx["libraries"]) == len(libs)
    lib2 = libs["atlas-2"]
    assert lib2["doi"] == "10.5281/zenodo.25550774" and lib2["license"] == "ODbL-1.0"
    assert lib2["base_url"].endswith("/releases/download/atlas-2")
    hits = atlas.search(library="atlas-2")
    assert len(hits) == lib2["n_scenarios"] == 508
    assert sum(h["bytes"] for h in hits) == lib2["total_bytes"]
    assert len({h["country"] for h in hits}) == 136
    assert {h["continent"] for h in hits} == {"Africa", "Asia", "Europe", "North America", "Oceania", "South America"}
    assert {h["environment"] for h in hits} == {"dense-urban", "urban", "suburban", "rural"}
    for h in hits:
        assert len(h["sha256"]) == 64 and h["bytes"] > 0
        assert h["carriers_ghz"] == [3.5, 7.0, 15.0, 28.0, 60.0, 140.0]
        assert h["n_buildings"] >= 10 and h["los_share"]["28GHz"] < 0.95, h["name"]   # no place on empty ground
    assert len(atlas.search(library="atlas-1")) == 100            # nothing of library 1 was replaced
    assert library.scenario_url("macau", library="atlas-2").endswith("/atlas-2/macau.pgs")
    assert {h["library"] for h in atlas.search(city="Chicago", library=["atlas-1", "atlas-2"])} == {"atlas-1", "atlas-2"}
    rural = atlas.search(library="atlas-2", environment="rural", continent="South America")
    assert rural and all(h["environment"] == "rural" for h in rural)


def test_bundled_library_3_index():
    """Library 3: all 608 places made again with 9.3.0, under their names; the earlier files stay reachable."""
    from propagon.atlas import library
    idx = library.library_index()
    lib3 = {d["library"]: d for d in idx["libraries"]}["atlas-3"]
    assert lib3["doi"] == "10.5281/zenodo.25701175" and lib3["license"] == "ODbL-1.0"
    assert lib3["built_with"] == "propagon 9.3.0" and lib3["base_url"].endswith("/releases/download/atlas-3")
    hits = atlas.search(library="atlas-3")
    assert len(hits) == lib3["n_scenarios"] == 608 and sum(h["bytes"] for h in hits) == lib3["total_bytes"]
    assert len({h["country"] for h in hits}) == 145
    old = {**idx["by_library"]["atlas-1"], **idx["by_library"]["atlas-2"]}
    assert {h["name"] for h in hits} == set(old)
    for h in hits:
        e = old[h["name"]]
        assert (h["city"], h["country"], h["lat"], h["lon"]) == (e["city"], e["country"], e["lat"], e["lon"])
        assert h["sha256"] != e["sha256"] and sum(h["height_sources"].values()) == pytest.approx(1.0, abs=0.01)
        assert h["carriers_ghz"] == [3.5, 7.0, 15.0, 28.0, 60.0, 140.0]
    assert idx["scenarios"]["havana"]["library"] == "atlas-3"           # a bare name is the remade place
    assert library.scenario_url("havana").endswith("/atlas-3/havana.pgs")
    assert library.scenario_url("atlas-2/havana").endswith("/atlas-2/havana.pgs")
    assert len(atlas.search(library="atlas-2")) == 508 and len(atlas.search(library="atlas-1")) == 100


def test_city_scene_from_openstreetmap_tiles(tmp_path, monkeypatch):
    """--source osm: buildings come from the cached tiles and stand on the cleaned terrain."""
    from propagon import scene as S
    from propagon import terrain as T
    lat0, lon0 = 10.0, 20.0
    dlat, dlon = 1.0 / 111_000.0, 1.0 / (111_000.0 * np.cos(np.radians(lat0)))
    els = []
    for k, (ex, ny) in enumerate([(-60, -40), (30, 20), (70, -80)]):
        ring = [(ex, ny), (ex + 25, ny), (ex + 25, ny + 20), (ex, ny + 20), (ex, ny)]
        els.append({"type": "way", "id": 100 + k, "tags": {"building": "yes", "height": "15"},
                    "geometry": [{"lat": lat0 + y * dlat, "lon": lon0 + x * dlon} for x, y in ring]})
    s, w, n, e = atlas.city.bbox_around(lat0, lon0, 120.0)
    for t in S.osm_tiles(s, w, n, e):
        (tmp_path / f"osm_{t[0]:+.6f}_{t[1]:+.6f}_0.01.json").write_text(json.dumps({"elements": els}))
    monkeypatch.setattr(S, "OVERPASS_URL", "http://invalid.invalid/")

    def slope(south, west, north, east, origin=None, spacing=10.0, material=None):
        x = np.arange(-450, 451, spacing)
        return T.Terrain(x, x, np.tile(0.05 * x, (len(x), 1)), origin=origin, material=material)

    monkeypatch.setattr(T, "fetch_dem", slope)
    flat, attrib = atlas.city.city_scene(lat0, lon0, 120.0, source="osm", terrain=False, cache_dir=tmp_path)
    assert flat.n_buildings == 3 and all(b.base == 0 for b in flat.buildings)
    assert any("OpenStreetMap" in a for a in attrib)
    hilly, attrib = atlas.city.city_scene(lat0, lon0, 120.0, source="osm", terrain=True, cache_dir=tmp_path)
    assert hilly.n_buildings == 3 and hilly.terrain is not None
    bases = sorted((float(np.mean(b.footprint[:, 0])), b.base) for b in hilly.buildings)
    assert bases[0][1] < bases[-1][1] - 3.0           # the ground rises 5 m per 100 m east
    for x, base in bases:
        assert abs(base - 0.05 * x) < 2.0


def test_snap_to_buildings_and_empty_square(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    near = rng.normal([900.0, 400.0], 60.0, (50, 2))      # a built-up block 1 km away
    far = rng.normal([-1500.0, 0.0], 60.0, (30, 2))       # a smaller one further away
    r = atlas.snap_to_buildings(10.0, 20.0, centres=np.vstack([near, far]))
    assert r["n_before"] == 0 and r["n_buildings"] >= 20 and 700 < r["moved_m"] < 1200
    from propagon import scene as S
    x, y = S.enu_from_latlon(r["lat"], r["lon"], (10.0, 20.0))
    assert np.hypot(x - 900.0, y - 400.0) < 150.0
    stay = atlas.snap_to_buildings(10.0, 20.0, centres=rng.normal(0.0, 50.0, (40, 2)))
    assert stay["moved_m"] == 0.0 and (stay["lat"], stay["lon"]) == (10.0, 20.0)
    with pytest.raises(ValueError):
        atlas.snap_to_buildings(10.0, 20.0, centres=np.zeros((0, 2)))
    # OpenStreetMap centres come from one 'out center' query
    els = [{"type": "way", "id": i, "center": {"lat": 10.0 + 0.004, "lon": 20.0 + 0.0001 * i}} for i in range(25)]
    monkeypatch.setattr(S, "overpass_post", lambda q, **kw: json.dumps({"elements": els}))
    c = atlas.building_centres(10.0, 20.0, 1000.0, source="osm")
    assert c.shape == (25, 2) and np.allclose(c[:, 1], 0.004 * 110_600, rtol=0.01)
    # a square with no buildings (they are 350 m away) is an error, not an empty scenario
    lat0, lon0 = 10.0, 20.0
    dlat, dlon = 1.0 / 111_000.0, 1.0 / (111_000.0 * np.cos(np.radians(lat0)))
    ring = [(350, 0), (370, 0), (370, 20), (350, 20), (350, 0)]
    doc = {"elements": [{"type": "way", "id": 1, "tags": {"building": "yes"},
                         "geometry": [{"lat": lat0 + y * dlat, "lon": lon0 + x * dlon} for x, y in ring]}]}
    for t in S.osm_tiles(*atlas.city.bbox_around(lat0, lon0, 120.0)):
        (tmp_path / f"osm_{t[0]:+.6f}_{t[1]:+.6f}_0.01.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no buildings"):
        atlas.city.city_scene(lat0, lon0, 120.0, source="osm", terrain=False, cache_dir=tmp_path)


def test_changed_orientation_is_used(scen):
    """with_params(orientation=...) kept the old orientation, so the channels did not change."""
    s, _ = scen
    P = dict(scenario=dict(carrier=28e9, tx_index=[0, 1]), ofdm=dict(subcarriers=4))
    arr = dict(rows=2, cols=2, element="3gpp")
    ds = atlas.generate(s, dict(P, tx_array=dict(arr, orientation=[0, 0, 0])))
    want = atlas.generate(s, dict(P, tx_array=dict(arr, orientation=[90, 10, 0])))
    turned = ds.with_params(tx_array=dict(orientation=[90, 10, 0]))
    np.testing.assert_array_equal(turned.H, want.H)
    assert not np.allclose(turned.H, ds.H)
    with pytest.raises(ValueError, match="stored"):
        ds.with_params(tx_array=dict(orientation="stored"))


def test_time_series_select_and_merge(scen):
    """select and merge took the instants of a time series for transmitters."""
    s, _ = scen
    ds = atlas.generate(s, dict(scenario=dict(carrier=3.5e9, rx_index={"stop": 10}), ofdm=dict(subcarriers=4)))
    ts = ds.with_velocity(rx_velocity=(0, 20, 0)).time_series([0.0, 1e-3, 2e-3])
    np.testing.assert_array_equal(ts.select(rx=[2, 5, 7], tx=[1]).H, ts.H[:, 1:2][:, :, [2, 5, 7]])
    both = atlas.merge(ts.select(rx=np.arange(4)), ts.select(rx=np.arange(4, 10)))
    np.testing.assert_array_equal(both.H, ts.H)
    faster = ts.with_velocity(rx_velocity=(0, 40, 0))          # the channels follow the new velocity
    np.testing.assert_allclose(faster.H[1], ts.H[2], atol=2e-3 * np.abs(ts.H).max())
    with pytest.raises(ValueError, match="instants"):
        atlas.merge(ts.select(rx=[0]), ts.time_series([0.0, 1.0, 2.0]).select(rx=[1]))
    # other parameters or fewer paths: still a time series
    for other in (ts.with_params(ofdm=dict(subcarriers=2)), ts.filter_paths(max_order=1)):
        assert other.H.shape[:3] == ts.H.shape[:3]
        np.testing.assert_allclose(other.select(rx=[3]).H, other.H[:, :, 3:4])
    np.testing.assert_allclose(ts.with_params(tx_array=dict(orientation=np.array([30.0, 0, 0]))).H,
                               ts.with_params(tx_array=dict(orientation=[30, 0, 0])).H)


def test_parameter_file_and_array_kind(scen, tmp_path):
    """TOML files were read as simulation setups and rejected; ``kind`` got the default rows and columns."""
    s, _ = scen
    f = tmp_path / "p.toml"
    f.write_text('[scenario]\ncarrier = 28e9\n[ofdm]\nsubcarriers = 4\n[tx_array]\nkind = "3gpp-3d"\nM = 2\nN = 2\n')
    ds = atlas.generate(s, f)
    assert ds.H.shape[3:] == (4, 4) and np.abs(ds.H).max() > 0
    np.testing.assert_array_equal(ds.H, atlas.generate(s, dict(scenario=dict(carrier=28e9), ofdm=dict(subcarriers=4),
                                                              tx_array=dict(kind="3gpp-3d", M=2, N=2))).H)


def test_merge_with_other_path_depths():
    """merge failed when the datasets held different numbers of interactions per path."""
    sc = pg.city_grid(2, 2, seed=1)
    bs, ue = np.array([[-45.0, -45, 60]]), np.array([[-45.0, 0, 1.5], [0, -45, 1.5], [0.0, 0, 1.5], [45, 0, 1.5]])
    ue = ue[sc.inside(ue) < 0]
    deep, flat = (atlas.generate(atlas.trace_scenario("t", sc, {"bs": bs}, {"ue": ue}, 3.5e9, max_depth=d, scattering=False),
                                 dict(ofdm=dict(subcarriers=4))) for d in (2, 1))
    m = atlas.merge(deep, flat)
    np.testing.assert_array_equal(m._recompute().H, np.concatenate([deep.H, flat.H], axis=1))


def test_look_at_a_target(scen):
    s, _ = scen
    arr = dict(rows=2, cols=2, element="3gpp")
    ds = atlas.generate(s, dict(scenario=dict(carrier=28e9, tx_index=[0, 1]), ofdm=dict(subcarriers=4), tx_array=dict(arr, orientation=[0, 0, 0])))
    centre = ds.with_params(tx_array=dict(orientation="toward_center"))
    np.testing.assert_allclose(centre.tx_orientations, ds.look_at(ds.rx_positions.mean(0)).tx_orientations)
    # an array that looks at a user in line of sight serves it better than one that looks away
    tx, rx = np.argwhere(ds.los)[0]
    link = ds.filter_paths(kinds=["LOS"]).select(rx=[rx], tx=[tx])
    behind = 2 * link.tx_positions[0] - link.rx_positions[0]
    at, away = link.look_at(link.rx_positions[0]), link.look_at(behind)
    assert np.sum(np.abs(at.H) ** 2) > 100 * np.sum(np.abs(away.H) ** 2)
    broadside = atlas.generator.make_array(dict(arr), 28e9).field_gcs(np.array([[1.0, 0, 0]]), (0, 0, 0))
    gain = np.sum(np.abs(at.H[0, 0, 0, :, 0]) ** 2) / (np.sum(np.abs(link.paths["a"][0]) ** 2) / 2)
    assert gain == pytest.approx(np.sum(np.abs(np.array(broadside)) ** 2), rel=0.05)


def test_path_tracks_late_power_and_csv(tmp_path):
    """A route past a single building: the direct path lives all the way, the wall reflection lives between two points."""
    sc = pg.Scene()
    sc.add_building([[-10.0, 10], [10, 10], [10, 30], [-10, 30]], 20.0)
    route = np.c_[np.linspace(-40, 40, 81), np.zeros(81), np.full(81, 1.5)]
    s = atlas.trace_scenario("street", sc, {"bs": np.array([[0.0, -20.0, 5.0]])}, {"ue": route}, 3.5e9, max_depth=1,
                             diffraction=False, scattering=False)
    ds = atlas.generate(s, dict(ofdm=dict(subcarriers=16, bandwidth=20e6)))
    tr = ds.path_tracks()
    kind = ds.paths["kind"][tr["rows"]]
    assert len(tr["first"]) == 3                                 # direct, ground and wall
    height = ds.paths["points"][tr["rows"], 0, 2]
    los, wall = tr["track"][kind == 0][0], tr["track"][(kind == 1) & (height > 0.1)][0]
    assert tr["length_m"][los] == pytest.approx(80.0)
    # image source at y = 40: the wall |x| <= 10 at y = 10 is seen from |x| <= 40 / 3
    assert tr["length_m"][wall] == pytest.approx(26.0, abs=1.01)
    late = ds.late_power()
    assert late.shape == (1, 81) and np.all(late == 0)
    g = 10 ** (ds.gain_db[0, 40] / 10)
    direct = 0.5 * np.sum(np.abs(ds.paths["a"][tr["rows"][(tr["receiver"] == 40) & (kind == 0)]]) ** 2)
    assert ds.late_power(1e-9)[0, 40] == pytest.approx(1 - direct / g)
    table = np.genfromtxt(ds.to_csv(tmp_path / "d.csv"), delimiter=",", names=True)
    np.testing.assert_allclose(table["path_gain_db"], ds.gain_db[0], atol=1e-3)
    assert "latitude" not in table.dtype.names
    s.meta["origin"] = [41.88, -87.63]                         # a place on the map: its coordinates come along
    there = atlas.load_dataset(atlas.generate(s, dict(ofdm=dict(subcarriers=2))).select(rx=[0, 80]).save(tmp_path / "there"))
    table = np.genfromtxt(there.to_csv(tmp_path / "there.csv"), delimiter=",", names=True)
    x, y = pg.scene.enu_from_latlon(table["latitude"], table["longitude"], (41.88, -87.63))
    np.testing.assert_allclose(np.c_[x, y], route[[0, 80], :2], atol=0.02)
    stats = s.scene_stats()
    assert stats["volume_m3"] == pytest.approx(8000) and stats["height_m"]["max"] == 20


def test_search_by_transmitters_and_size():
    every = atlas.search()
    assert len(atlas.search(min_transmitters=3, bs_to_bs=True)) == len(every) > 0
    assert not atlas.search(min_transmitters=4) and not atlas.search(bs_to_bs=False)
    small = atlas.search(max_bytes=40e6)
    assert 0 < len(small) < len(every) and all(e["bytes"] <= 40e6 for e in small)


def test_user_choice_and_field_of_view(scen):
    s, _ = scen
    ds = atlas.generate(s, dict(scenario=dict(carrier=3.5e9), ofdm=dict(subcarriers=4, bandwidth=20e6)))
    # users
    act = ds.active()
    assert 0 < act.n_rx and np.all(act.n_paths.max(0) >= 1)
    g = act.gain_db.max(0)
    cov = act.coverage(min_gain_db=float(np.median(g)))
    np.testing.assert_array_equal(cov.rx_index, act.rx_index[g >= np.median(g)])
    np.testing.assert_array_equal(act.coverage(min_snr_db=float(np.median(g)) + 124).rx_index, cov.rx_index)
    a, b = ds.rx_positions[0], ds.rx_positions[-1]
    near = ds.along([a, b], width=6.0)
    along = (near.rx_positions - a)[:, :2] @ (b - a)[:2]
    assert near.n_rx >= 2 and np.all(np.diff(along) >= 0)
    # field of view at the transmitter and at the receiver
    for key, d in (("tx_fov", "dod"), ("rx_fov", "doa")):
        half = ds.filter_paths(**{key: [0, 180, 0, 180]})
        assert np.all(half.paths[d][:, 0] >= -1e-9)
        assert len(half.paths["order"]) == np.count_nonzero(ds.paths[d][:, 0] >= 0)


def test_arrays_by_kind_file_and_object(scen, tmp_path):
    s, _ = scen
    P = dict(scenario=dict(carrier=28e9, rx_index={"stop": 8}), ofdm=dict(subcarriers=4, excess_delay=False))
    arr = pg.arrayant.generate("3gpp-3d", M=2, N=2, fc=28e9, pol=2, tilt_deg=6)
    kind = atlas.generate(s, P, tx_array=dict(kind="3gpp-3d", M=2, N=2, pol=2, tilt_deg=6, orientation=[45, 0, 0]))
    assert kind.H.shape == (2, 8, 1, arr.n_ports, 4) and np.abs(kind.H).max() > 0
    # the same channel as the stored paths with that array
    r = int(np.argmax(kind.gain_db[1]))
    ch = s.paths("bs", "grid", 28e9, 1).to_channel(arr, pg.AntennaArray(1, 1), tx_orientation=(45, 0, 0), rx_index=[r])[0]
    f = atlas.generator.subcarrier_offsets(kind.params["ofdm"])
    ref = np.moveaxis(ch.frequency_response(1.0, carriers=f, excess_delay=False)[0], 0, -1)
    np.testing.assert_allclose(kind.H[1, r], ref, atol=1e-6 * np.abs(ref).max())
    obj = atlas.generate(s, P, tx_array=dict(array=arr, orientation=[45, 0, 0]))
    np.testing.assert_array_equal(obj.H, kind.H)
    pg.arrayant.write_qdant(tmp_path / "a.xml", [pg.arrayant.generate("dipole", fc=28e9), arr])
    file = atlas.generate(s, P, tx_array=dict(file=str(tmp_path / "a.xml"), number=1, orientation=[45, 0, 0]))
    np.testing.assert_allclose(file.H, kind.H, atol=1e-3 * np.abs(kind.H).max())
    # swapping arrays keeps the orientation; the array table can be the object itself
    plain = atlas.generate(s, P, tx_array=dict(rows=2, orientation=[45, 0, 0]))
    np.testing.assert_array_equal(plain.with_params(tx_array=arr).H, kind.H)
    np.testing.assert_array_equal(kind.with_params(tx_array=dict(tilt_deg=6)).H, kind.H)
    # a file of the dataset names the object, and says so when the channels are computed again
    back = atlas.load_dataset(obj.save(tmp_path / "d"))
    np.testing.assert_array_equal(back.H, obj.H)
    with pytest.raises(ValueError, match="pass the array again"):
        back.with_params(ofdm=dict(subcarriers=8))
    np.testing.assert_array_equal(back.with_params(tx_array=arr).H, obj.H)


def test_merge_warns_about_other_places():
    sc = pg.city_grid(2, 2, seed=1)
    ue = np.array([[-45.0, 0, 1.5], [0, -45, 1.5]])
    a, b = (atlas.generate(atlas.trace_scenario("t", sc, {"bs": [[-45.0 + dx, -45, 60]]}, {"ue": ue}, 3.5e9, max_depth=1, scattering=False),
                           dict(ofdm=dict(subcarriers=4))) for dx in (0, 1))
    with pytest.warns(UserWarning, match="different places"):
        assert atlas.merge(a, b).n_rx == 4


def test_object_velocities_and_names(tmp_path):
    from propagon import objects as O
    bs, ue = [[-30.0, -8, 10]], [[30.0, 0, 1.5], [-30, 2, 1.5], [0, 6, 1.5], [5, -20, 1.5]]

    def trace(velocity):
        sc = pg.city_grid(2, 2, seed=1)
        sc.add_object(O.bus(position=(0, -3, 0), velocity=velocity))
        sc.add_object(O.car(position=(20, 3, 0), velocity=(-8, 0, 0)))
        return atlas.trace_scenario("t", sc, {"bs": bs}, {"ue": ue}, 3.5e9, max_depth=2)
    s, fresh = trace((10, 0, 0)), trace((0, 5, 1))
    old = s.link_arrays("bs", "ue", 3.5e9)["doppler"].copy()
    s = atlas.load(s.save(tmp_path / "old.pgs")).set_object_velocities({"bus": (0, 5, 1)})
    new = s.link_arrays("bs", "ue", 3.5e9)["doppler"]
    np.testing.assert_allclose(new, fresh.link_arrays("bs", "ue", 3.5e9)["doppler"], atol=1e-3)
    assert np.abs(new - old).max() > 10                       # Hz
    again = atlas.load(s.save(tmp_path / "new.pgs"))
    assert again.scene().objects["bus"].velocity.tolist() == [0, 5, 1]
    np.testing.assert_array_equal(again.link_arrays("bs", "ue", 3.5e9)["doppler"], new)
    with pytest.raises(KeyError, match="this scene has: bus, car"):
        s.set_object_velocities({"tram": (1, 0, 0)})
    # what each path touches: exactly the paths on the bus changed their Doppler shift
    f = s.link_arrays("bs", "ue", 3.5e9)
    touched = [s.objects_at(p[:n]) for p, n in zip(f["points"], f["order"])]
    np.testing.assert_array_equal(["bus" in t for t in touched], np.abs(new - old) > 1e-3)
    assert all(all(t) for t in touched)                        # every point lies on something
    assert {n.split()[0] for t in touched for n in t} == {"bus", "car", "block", "ground"}
    assert s.objects_at([[0, 0, 200]]) == [""]


def test_tensors_and_plots(scen):
    s, _ = scen
    ds = atlas.generate(s, dict(scenario=dict(carrier=3.5e9), ofdm=dict(subcarriers=4))).active()
    # the paths of one user
    user = int(np.argmax(ds.n_paths[0]))
    rows = ds.link_paths(user)
    assert len(rows) == ds.n_paths[0, user] and rows[0]["gain_db"] == max(q["gain_db"] for q in rows)
    assert 10 * np.log10(sum(10 ** (q["gain_db"] / 10) for q in rows)) == pytest.approx(ds.gain_db[0, user])
    assert [rows[0][k] for k in ("aod", "zod", "aoa", "zoa")] == pytest.approx(
        [getattr(ds, k)[0, user] for k in ("aod", "zod", "aoa", "zoa")])
    for q in rows:                                             # the points explain the delay
        line = np.r_[ds.tx_positions[:1], q["points"], ds.rx_positions[[user]]]
        assert np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / 0.299792458 == pytest.approx(q["delay_ns"], abs=0.01)
        assert len(q["points"]) == q["order"] and (q["kind"] == "LOS") == (q["order"] == 0)
    # any quantity as a map
    row, col = ds.grid_rc()
    np.testing.assert_array_equal(ds.gain_map(0, "n_paths")[row, col], ds.n_paths[0])
    np.testing.assert_array_equal(ds.gain_map(values=np.arange(ds.n_rx))[row, col], np.arange(ds.n_rx))
    with pytest.raises(ValueError, match="one entry"):
        ds.gain_map(values=[1.0, 2.0])
    try:
        import torch  # noqa: F401
        np.testing.assert_array_equal(ds.to_torch().numpy(), ds.H)
    except ImportError:
        pass
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    tx, rx = np.argwhere(ds.n_paths > 0)[0]
    for draw in (lambda ax: ds.plot_coverage(ax=ax), lambda ax: ds.plot_coverage(1, ax, "delay_spread"),
                 lambda ax: ds.select(rx=[0, 1, 2]).plot_coverage(ax=ax, values=[1, 2, 3], label="user"), lambda ax: ds.plot_rays(rx, tx, ax=ax), lambda ax: ds.plot_pdp(rx, tx, ax=ax)):
        fig, ax = plt.subplots()
        draw(ax)
        assert ax.has_data()
        plt.close(fig)


def test_retrace_library_tool(scen, tmp_path):
    # tools/retrace_library.py: same code -> the same paths; the file says it was traced again; a second run resumes
    import importlib
    import os
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    rl = importlib.import_module("retrace_library")
    s, path = scen
    entry = dict(s.summary(), file=os.path.basename(path), bytes=os.path.getsize(path), sha256=rl.sha256_file(path),
                 city="Test", seconds=1.0)
    entry.pop("materials", None)
    idx = tmp_path / "library_unit.json"
    idx.write_text(json.dumps(dict(library="unit", title="Unit", base_url="https://example.invalid/unit", doi="x",
                                   n_scenarios=1, scenarios={"unit": entry})))
    out, lib = tmp_path / "out", tmp_path / "library_new.json"
    args = ["--index", str(idx), "--find", os.path.dirname(path), "--out", str(out), "--workers", "1",
            "--library-index", str(lib), "--base-url", "https://example.invalid/unit-2"]
    assert rl.main(args) == 0
    new = json.loads((out / "index.json").read_text())["scenarios"]["unit"]
    report = json.loads((out / "retrace_report.json").read_text())["unit"]
    assert set(report) == {"bs->grid@3.5GHz", "bs->grid@28GHz", "bs->bs@3.5GHz", "bs->bs@28GHz"}
    for r in report.values():
        assert r["lost"] == r["gained"] == 0
        assert r["in_view"]["max_abs_db"] < 1e-6 and r["not_in_view"]["max_abs_db"] < 1e-6
    assert report["bs->grid@28GHz"]["in_view"]["links"] > 0
    s2 = atlas.load(str(out / "unit.pgs"))
    assert s2.meta["retraced"]["previous_sha256"] == entry["sha256"]
    assert s2.meta["retraced"]["by"] == f"propagon {pg.__version__}"
    assert new["sha256"] == rl.sha256_file(out / "unit.pgs") and new["n_paths"] == entry["n_paths"]
    assert new["city"] == "Test" and new["los_share"]["28GHz"] == pytest.approx(atlas.city._los_share(s, 28e9))
    doc = json.loads(lib.read_text())
    assert doc["base_url"] == "https://example.invalid/unit-2" and doc["doi"] == "x"
    assert doc["scenarios"]["unit"]["sha256"] == new["sha256"] and doc["built_with"] == f"propagon {pg.__version__}"
    assert rl.main(args) == 0                                  # resumes: nothing left to trace
    assert "0 to trace again, 1 done" in (out / "retrace.log").read_text()


def test_scene_without_ground_and_own_terrain_material_come_back(tmp_path):
    from dataclasses import replace

    from propagon.materials import get_material
    from propagon.terrain import Terrain
    s = pg.Scene()
    s.ground_plane = False
    s.add_building([[20, -10], [30, -10], [30, 10], [20, 10]], height=12)
    kw = dict(max_depth=1, diffraction=False)
    sc = atlas.trace_scenario("x", s, {"bs": [[0, 0, 10.0]]}, {"ue": [[10, 5, 1.5]]}, [3.5e9], **kw)
    back = atlas.load(sc.save(tmp_path / "x.pgs")).scene()
    n = [RayTracer(q, **kw).trace([0, 0, 10.0], [[10, 5, 1.5]], 3.5e9).n_paths[0] for q in (s, back)]
    assert back.ground_plane is False and n[0] == n[1] == 2           # not a third one off a ground that is not there
    own = replace(get_material("medium-dry-ground"), a=30.0)
    s = pg.Scene()
    Terrain(np.arange(3) * 50.0, np.arange(3) * 50.0, np.zeros((3, 3)), material=own).add_to(s)
    sc = atlas.Scenario("t")
    sc.set_scene(s)
    assert get_material(atlas.load(sc.save(tmp_path / "t.pgs")).scene().terrain.material).a == 30.0


def test_retrace_keeps_the_groups_and_tells_the_settings(monkeypatch):
    from propagon.atlas import format as F
    s = pg.city_grid(2, 2)
    sc = atlas.trace_scenario("x", s, {"bs": [[0, 0, 25.0]]}, {"ue": [[3.0 * k, 0, 1.5] for k in range(5)]}, [3.5e9, 28e9],
                              max_depth=2, scattering=False, rx_chunk=2)
    seen, trace = [], RayTracer.trace

    def spy(self, tx, rx, *a, **k):
        seen.append(len(rx))
        return trace(self, tx, rx, *a, **k)
    monkeypatch.setattr(RayTracer, "trace", spy)
    sc.retrace(3.5e9)
    assert seen == [2, 2, 1]
    with pytest.warns(UserWarning, match="1 links keep"):
        sc.retrace(3.5e9, max_depth=1)
    assert sc.tracer["max_depth"] == 2
    sc.retrace([3.5e9, 28e9], max_depth=1)
    assert sc.tracer == F.tracer_settings(RayTracer(s, max_depth=1, scattering=False))


def test_no_base_station_inside_a_taller_building():
    s = pg.Scene()
    s.add_building([[-10, -10], [10, -10], [10, 10], [-10, 10]], height=30)      # the best roof by its height
    s.add_building([[-14, -14], [14, -14], [14, 14], [-14, 14]], height=60)      # but this one stands around it
    s.add_building([[60, 60], [70, 60], [70, 70], [60, 70]], height=20)
    s.add_building([[-90, -90], [-70, -90], [-70, -70], [-90, -70]], height=20)
    p = atlas.place_base_stations(s, 2)
    assert np.all(s.inside(p) < 0) and len(p) == 2


@pytest.mark.parametrize("material", ["itu-plasterboard", "itu-glass", "itu-concrete"])
def test_indoor_wall_counts_once(material):
    from propagon.atlas.special import _slab
    from propagon.materials import get_material
    s = pg.Scene()
    _slab(s, 0, -20, 0, 20, 0, 3, material)
    kw = dict(max_depth=0, diffraction=False, ground=False, refraction=True)
    g = [RayTracer(q, **kw).trace([-5, 0, 1.5], [[5, 0, 1.5]], 3.5e9).gain_db()[0] for q in (pg.Scene(), s)]
    assert g[0] - g[1] == pytest.approx(get_material(material).transmission_loss_db(3.5e9), abs=0.01)


def test_indoor_devices_keep_off_the_walls():
    s = atlas.office_scene()
    p = atlas.special.floor_grid(s, 120, 50, spacing=1.0, margin=1.0).positions      # rows and columns on walls
    assert not np.any(np.isclose(p[:, 0] % 10, 0) & (np.abs(p[:, 1]) > 2.1))        # walls between rooms every 10 m
    ap = atlas.special.ceiling_grid(120, 50, 3, xs=[-50.0], ys=[13.5], scene=s).positions
    assert ap[0, 0] == -48.5
