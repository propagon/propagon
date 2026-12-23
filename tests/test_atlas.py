"""Propagon Atlas: scenario files (2.10), generator (2.11), dataset tools (2.12), city pipeline (2.13)."""
import json
import warnings
import zipfile

import numpy as np
import pytest

import propagon as pg
from propagon import atlas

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


def test_special_scenes_and_variants():
    off = atlas.office_scene()
    assert off.n_buildings > 50 and off.n_triangles > off.n_buildings
    aps = atlas.special.ceiling_grid(120, 50, 3, xs=np.arange(-55, 60, 20.0), ys=[-13.5, 0, 13.5], scene=off)
    assert np.all(off.inside(aps.positions) < 0)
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
    assert library.scenario_url("chicago-loop").endswith("/atlas-1/chicago-loop.pgs")
    assert len(atlas.search(city="Chicago", carrier=28e9)) == 2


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
