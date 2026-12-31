"""Satellites over real places: propagon.atlas.sky, and the ray tracer with far transmitters."""
import json

import numpy as np
import pytest

from propagon import Constellation, RayTracer, atlas
from propagon.atlas import library
from propagon.atlas.sky import SKYLINE, sky_satellites
from propagon.geometry import SPEED_OF_LIGHT
from propagon.scene import Building, Scene


def block(gap=17.0, size=30.0, heights=(20.0, 12.0, 25.0, 9.0)):
    """Four buildings around a crossing."""
    s = Scene(origin=(40.0, 10.0))
    for i, h in enumerate(heights):
        x, y = (1 if i % 2 else -1) * (gap + size) / 2, (1 if i // 2 else -1) * (gap + size) / 2
        k = size / 2
        s.add_building(Building(np.array([[x - k, y - k], [x + k, y - k], [x + k, y + k], [x - k, y + k]]), h, 0.0, "itu-concrete"))
    return s


@pytest.fixture(scope="module")
def sky(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("sky") / "crossing-sky.pgs")
    atlas.city_sky("crossing-sky", 40.0, 10.0, scene=block(), n_users=12, radius_m=40.0, elevations=(20, 45, 70), n_azimuth=8,
                   carriers=(2e9, 20e9), tracer=dict(tiles_per_user=30, n_rays=4000), attribution=["test"], out=path)
    return atlas.Sky.open(path)


def test_far_transmitter_finds_double_reflections():
    # a satellite's rays go at the scene: the same double reflections as with every pair of faces tried
    import propagon.raytrace as rt
    s = block()
    sat = sky_satellites([25.0], [30.0]).positions[0]
    rx = np.array([[0.0, y, 1.5] for y in np.linspace(-30, 30, 25)])
    kw = dict(max_depth=2, diffraction=False, n_rays=40000)
    every = RayTracer(s, **kw).trace(sat, rx, 2e9)
    before = rt.ALL_PAIRS
    try:
        rt.ALL_PAIRS = 0                                    # rays only
        rays = RayTracer(s, **kw).trace(sat, rx, 2e9)
    finally:
        rt.ALL_PAIRS = before
    wall_wall = [int((p.valid & (p.order == 2) & np.all(p.faces[..., :2] >= 0, -1)).sum()) for p in (every, rays)]
    assert wall_wall[0] == wall_wall[1] > 0


def test_skyline_agrees_with_traced_line_of_sight(sky):
    traced = sky._others(2e9)[3]
    assert np.mean(sky.los(sky.azimuth, sky.elevation).T != traced) < 0.01
    assert 0.1 < traced.mean() < 0.95
    u = np.array([[0.0, 0.0, 1.5]])                         # between a 20 m block and its neighbours, seen along a street
    top = atlas.skyline(RayTracer(block()), u)[0]
    assert top[0] == top[90] == 0.0
    corner = np.degrees(np.arctan2(20.0 - 1.5, np.hypot(8.5, 8.5)))
    assert abs(top[225] - corner) < 0.2


def test_sky_file_is_a_scenario_file(sky, tmp_path):
    sc = atlas.load(sky.scenario._path)
    assert sc.verify() and sc.scene().n_buildings == 4 and SKYLINE in sc._names()
    assert sc.paths("sky", "street", 2e9, 0).n_rx == 12
    with pytest.raises(ValueError, match="not a sky file"):
        atlas.Sky(atlas.Scenario("x"))


def test_a_traced_direction_comes_back(sky):
    # the satellite of a stored direction, at the stored distance: the stored paths
    d = 9
    f = sky.fly(dict(position=sky.sky.positions[d], velocity=(100.0, 0.0, 0.0)), 2e9, gas=False)
    assert np.all(f.direction[:, 0] == d)
    p = sky.scenario.paths("sky", "street", 2e9, d)
    ok = np.isfinite(p.gain_db())
    pw = 10 * np.log10(np.maximum((0.5 * np.abs(p.a) ** 2 * p.valid[..., None, None]).sum((1, 2, 3)), 1e-40))     # both polarizations
    assert np.allclose(f.gain_db[ok, 0], pw[ok], atol=1e-3)
    q = f.paths(0)
    assert np.allclose(q.gain_db()[ok], p.gain_db()[ok], atol=1e-3)
    assert np.allclose(q.delay_spread()[ok], p.delay_spread()[ok], atol=2e-11)


def test_flight_matches_a_new_trace(sky):
    # line of sight, distance, delay and Doppler of a satellite in a direction that was not traced
    sat = sky_satellites([100.0], [52.0], altitude_km=1200.0).positions[0]
    vel = np.array([3000.0, -6000.0, 500.0])
    f = sky.fly(dict(position=sat, velocity=vel), 20e9, gas=False)
    p = sky.scenario.make_tracer().trace(sat, sky.street.positions, 20e9, tx_velocity=vel)
    q = f.paths(0)
    assert np.array_equal(p.los(), f.los[:, 0]) and p.los().any()
    for i in np.flatnonzero(p.los()):
        a, b = (x.kind[i] == 0 for x in (p, q))
        a, b = a & p.valid[i], b & q.valid[i]
        assert np.allclose(p.a[i][a], q.a[i][b], rtol=1e-9) and np.allclose(p.delay[i][a], q.delay[i][b], atol=1e-15)
        assert np.allclose(p.doppler[i][a], q.doppler[i][b], atol=1e-3) and np.allclose(p.doa[i][a], q.doa[i][b])
        assert abs(f.doppler_hz[i, 0] - p.doppler[i][a][0]) < 1e-3
    see = f.los[:, 0]
    assert np.max(np.abs(p.gain_db()[see] - f.gain_db[see, 0])) < 1.5
    H = q.to_channel()
    assert len(H) == len(sky.street)


def test_constellation_pass(sky):
    con = atlas.example_constellation("leo-550")
    assert con.n_sat == 1584 and np.allclose(con.altitude, 550e3)
    f = sky.fly(con, 2e9, times=np.arange(0, 600, 10.0))
    up = f.satellite >= 0
    assert up.mean() > 0.9 and f.handovers() >= 1 and np.all(f.elevation[up] >= 10)
    v = con.ue_perspective(sky.lat, sky.lon, 0.0, f.times)
    k, j = f.satellite[up], np.flatnonzero(up)
    assert np.allclose(f.doppler_hz[0, up], -v["radial_velocity"][k, j] * 2e9 / SPEED_OF_LIGHT, atol=5.0)
    assert np.all(f.air_db > 0) and np.all(np.isfinite(f.gain_db[:, up][f.los[:, up]]))
    geo = sky.fly(Constellation.gso(1, sky.lon), 20e9)
    assert abs(geo.delay_s[0, 0] * SPEED_OF_LIGHT / 1e3 - 37_600) < 500 and abs(geo.doppler_hz[0, 0]) < 1
    none = sky.fly(Constellation.gso(1, sky.lon + 180), 20e9)
    assert none.satellite[0] == -1 and np.all(none.gain_db == -np.inf) and not none.los.any()
    with pytest.raises(ValueError, match="no satellite in view"):
        none.paths(0)
    with pytest.raises(ValueError, match="leo-550"):
        atlas.example_constellation("leo-1")


def test_satellite_library_stays_apart_from_the_cities(monkeypatch):
    docs = [dict(library="atlas-3", scenarios={"x": dict(city="X", carriers_ghz=[3.5])}),
            dict(library="sat-1", kind="satellite", scenarios={"x-sky": dict(city="X", kind="satellite", carriers_ghz=[2.0])})]
    monkeypatch.setattr(library, "_INDEX", None)
    monkeypatch.setattr(library, "_bundled_indexes", lambda: docs)
    assert [r["name"] for r in atlas.search(city="X")] == ["x"]
    assert [r["name"] for r in atlas.search(city="X", satellite=True)] == ["x-sky"] == [r["name"] for r in atlas.search(library="sat-1")]
    assert library.is_library_name("x-sky") and library._entry("x-sky")[1]["library"] == "sat-1"


def test_refresh_asks_for_the_index_of_the_cities(monkeypatch, tmp_path):
    docs = [dict(library="atlas-3", index_url=(tmp_path / "cities.json").as_uri(), scenarios={}),
            dict(library="sat-1", kind="satellite", index_url=(tmp_path / "missing.json").as_uri(), scenarios={})]
    (tmp_path / "cities.json").write_text(json.dumps(dict(library="atlas-4", scenarios={"y": dict(city="Y")})))
    monkeypatch.setenv(library.ENV_CACHE, str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(library, "_INDEX", None)
    monkeypatch.setattr(library, "_bundled_indexes", lambda: docs)
    assert "y" in library.library_index(refresh=True)["scenarios"]
    monkeypatch.setattr(library, "_INDEX", None)


def test_bundled_satellite_library_index():
    lib = {d["library"]: d for d in library.library_index()["libraries"]}["sat-1"]
    assert lib["license"] == "ODbL-1.0" and lib["doi"] == "10.5281/zenodo.25839807" and lib["base_url"].endswith("/releases/download/sat-1") and lib["attribution"]
    hits = atlas.search(satellite=True)
    assert len(hits) == lib["n_scenarios"] > 90 and sum(h["bytes"] for h in hits) == lib["total_bytes"]
    for h in hits:
        assert len(h["sha256"]) == 64 and h["bytes"] > 0 and h["carriers_ghz"] == [2.0, 20.0, 30.0]
        los = [h["los_by_elevation"][k] for k in ("10", "50", "90")]
        assert los[0] < los[1] < los[2], h["name"]
        assert los[2] == 1.0 or h["name"] == "katowice-sky"     # there, two users stand under a raised part of a building
    assert len(atlas.search()) == 608                       # the cities are still found as before


def test_place_list():
    from importlib import resources
    p = json.loads(resources.files("propagon.atlas").joinpath("data/sky_places.json").read_text(encoding="utf-8"))
    assert len(p) > 90 and {e["environment"] for e in p.values()} == {"dense-urban", "urban", "suburban", "rural"}
    assert set(p) <= set(library.library_index()["by_library"]["atlas-3"])
