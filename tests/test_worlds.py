"""Places on the Moon and Mars (propagon.atlas.worlds) and echoes of hills as paths (propagon.fullwave.slopes)."""
import json
from pathlib import Path

import numpy as np
import pytest

from propagon import RayTracer, atlas, surface
from propagon import planets as pp
from propagon.atlas import library, worlds
from propagon.atlas.sky import SKYLINE, sky_satellites
from propagon.geometry import SPEED_OF_LIGHT
from propagon.orbit import lunar_relays
from propagon.raytrace import KIND_SCATTERING
from propagon.scene import Scene
from propagon.terrain import Terrain

pytest.importorskip("numba")
MOON = 1737400.0


def hills(x, seed=3, high=60.0):
    """Smooth hills and one long ridge in the east."""
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(x, x)
    z = 150.0 * np.exp(-((X - 1500) / 250) ** 2)
    for _ in range(25):
        cx, cy, w = *rng.uniform(-3000, 3000, 2), rng.uniform(200, 500)
        z += high * rng.uniform(-1, 1) * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * w * w))
    return z - z[len(x) // 2, len(x) // 2]


def ground(x, z=None):
    t = Terrain(x, x, hills(x) if z is None else z, origin=(-85.0, 0.0), material="lunar-regolith", source="test", curve=MOON)
    t.info = dict(coarse="moon-59m", fine=None, shift_m=0.0, fine_share=1.0)
    return t


def over(t, **kw):
    s = Scene(origin=t.origin)
    t.add_to(s, mesh=False)
    return RayTracer(s, terrain_waves=kw, scattering_xpd=0.0)


def at(t, x, y, h):
    return np.array([x, y, float(t.height(x, y)) + h])


@pytest.fixture(scope="module")
def even():
    return ground(np.arange(-3000.0, 3001.0, 20.0))


def share(p, i, fc, scattered):
    """Power of the paths of receiver ``i`` over that in free space."""
    k = p.valid[i] & ((p.kind[i] == KIND_SCATTERING) == scattered)
    d = np.linalg.norm(p.rx[i] - p.tx)
    return 0.5 * np.sum(np.abs(p.a[i, k]) ** 2) * (4 * np.pi * d * fc / SPEED_OF_LIGHT) ** 2


def test_echo_paths_carry_what_the_pieces_of_ground_throw_back(even):
    fc, tx = 2.6e9, at(even, 0, 0, 10.0)
    rx = np.array([at(even, *q, 1.5) for q in ((700, 300), (-900, 500), (400, -1100))])
    p = over(even, echoes=200).trace(tx, rx, fc)
    for i, q in enumerate(((700, 300), (-900, 500), (400, -1100))):
        e = surface.echoes(even, (0, 0, 10.0), (*q, 1.5), fc, direct=False)
        assert abs(10 * np.log10(share(p, i, fc, True) / e.power.sum())) < 1.0
        k = p.valid[i] & (p.kind[i] == KIND_SCATTERING)
        w, late = np.sum(np.abs(p.a[i, k]) ** 2, (1, 2)), p.delay[i, k] - np.linalg.norm(p.rx[i] - p.tx) / SPEED_OF_LIGHT
        spread = lambda t, w: np.sqrt(np.average((t - np.average(t, weights=w)) ** 2, weights=w))  # noqa: E731
        assert late.min() > 0 and spread(late, w) == pytest.approx(spread(e.delay, e.power), rel=0.25)


def test_echoes_do_not_depend_on_the_other_receivers_or_the_carrier(even):
    tx, rx = at(even, 0, 0, 10.0), np.array([at(even, 700, 300, 1.5), at(even, -900, 500, 1.5)])
    a, b = over(even, echoes=8).trace(tx, rx, 2.6e9), over(even, echoes=8).trace(tx, rx[1:], 2.6e9)
    k, m = a.valid[1] & (a.kind[1] == KIND_SCATTERING), b.valid[0] & (b.kind[0] == KIND_SCATTERING)
    assert k.sum() == 8 and np.allclose(np.sort_complex(a.a[1, k].ravel()), np.sort_complex(b.a[0, m].ravel()))
    c = over(even, echoes=8).trace(tx, rx[1:], 5.8e9)
    assert np.allclose(np.sort(c.delay[0][c.valid[0] & (c.kind[0] == KIND_SCATTERING)]), np.sort(b.delay[0, m]))


def test_a_satellite_behind_a_hill_that_rises_to_the_edge_of_the_map():
    # the wave must not pass below the open end of the hill
    x = np.arange(-3000.0, 3001.0, 20.0)
    t = ground(x, np.maximum(np.broadcast_to(0.2 * (x - 1500), (len(x), len(x))), 0.0).copy())
    fc, rx = 2.6e9, at(t, 0, 0, 1.5)[None]
    sat = sky_satellites([0.0], [2.0]).positions[0]
    v = (np.arctan(298.5 / 3000) - np.radians(2.0)) * np.sqrt(2 * 3000 * fc / SPEED_OF_LIGHT)
    edge = 6.9 + 20 * np.log10(np.hypot(v - 0.1, 1) + v - 0.1)                    # ITU-R P.526, a single sharp edge
    p = over(t, split=True).trace(sat, rx, fc)
    loss = -10 * np.log10(share(p, 0, fc, False))
    assert loss > edge - 3
    # a limit leaves the wave out, and only the echoes stay
    p = over(t, split=True, echoes=6, deepest=edge - 5).trace(sat, rx, fc)
    assert set(p.kind[0][p.valid[0]]) <= {KIND_SCATTERING}


def test_the_finest_spacing_of_an_uneven_map():
    x = worlds._axis(300.0, 2000.0, 5.0, 100.0)
    assert np.allclose(np.diff(x[np.abs(x) <= 300]), 5) and np.diff(x).max() <= 100 and np.allclose(x, -x[::-1])
    assert ground(x).resolution == (5.0, 5.0)


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    x = worlds._axis(1200.0, 3000.0, 20.0, 100.0)
    t = ground(x)
    mp = pytest.MonkeyPatch()
    mp.setattr(pp, "_by_fit", lambda *a: ["moon-118m"])
    mp.setattr(pp, "_heights", lambda name, la, lo, *a, **k: np.where(np.asarray(lo) % 360 < 180, 3000.0, -2000.0))       # a wall in the east, far away
    path = str(tmp_path_factory.mktemp("worlds") / "moon-test.pgs")
    try:
        made = worlds.world_scenario("moon-test", "moon", -85.0, 0.0, terrain=(t, np.ones((len(x), len(x)), bool)), ground_carriers=(2.6e9,), relay_carriers=(2.25e9,),
                                     elevations=(2, 10, 45), n_azimuth=8, devices=dict(spacing=300.0, half=900.0, drive=30, n_users=6), out=path)
    finally:
        mp.undo()
    return made, atlas.load(path)


def test_a_place_goes_through_a_file(place):
    made, sc = place
    assert sc.verify()
    assert sc.meta["world"] == "moon" and sc.meta["fine"] is False and sc.meta["map_spacing_m"] == pytest.approx(59.2, abs=1)
    assert set(sc.tx_sets) == {"base", "sky"} and {"grid", "rover", "street"} <= set(sc.rx_sets)
    p, q = (s.paths("base", "grid", 2.6e9, tx_index=1) for s in (made, sc))
    assert np.allclose(p.a, q.a, rtol=1e-3, atol=1e-12) and (p.kind[p.valid] == KIND_SCATTERING).any()
    v = sc.rx_sets["rover"].velocities
    assert np.allclose(np.linalg.norm(v, axis=1), 2.5)


def test_a_file_traced_again_gives_the_same(place):
    sc = place[1]
    old = sc.link_arrays("base", "rover", 2.6e9)
    sc.retrace(2.6e9, "base", "rover")
    new = sc.link_arrays("base", "rover", 2.6e9)
    assert np.array_equal(old["offsets"], new["offsets"])
    assert np.allclose(np.abs(old["a"]), np.abs(new["a"]), rtol=2e-2, atol=1e-3 * np.abs(old["a"]).max())


def test_relays_over_a_place(place):
    sky = atlas.Sky(place[1])
    assert sky.world == "moon" and sky.carriers == [2.25e9]
    traced = sky._others(2.25e9)[3]
    assert np.mean(sky.los(sky.azimuth, sky.elevation).T != traced) < 0.05
    f = sky.fly(lunar_relays(["polar"]), 2.25e9, times=np.arange(0, 86400, 3600.0), min_elevation_deg=5)
    up = f.satellite >= 0
    assert up.any() and np.all(f.air_db == 0)
    free = -20 * np.log10(4 * np.pi * f.delay_s * 2.25e9)
    see = f.los & up
    assert np.abs(np.median((f.gain_db - free)[see])) < 3
    with pytest.raises(ValueError, match="satellites of earth"):
        sky.fly(atlas.example_constellation(), 2.25e9)


def test_far_hills_take_from_the_direct_waves_only(place):
    sc = place[1]
    line, sats, fc = sc.array(SKYLINE), sc.tx_sets["sky"], 2.25e9
    f = sc.link_arrays("sky", "street", fc)
    root = np.sqrt(SPEED_OF_LIGHT / fc)
    n = np.diff(f["offsets"])
    direct = f["kind"] != KIND_SCATTERING
    grazing = worlds._past_far_hills(f, np.full_like(line, 90.0), np.zeros((6, len(sats))), sats, fc)
    assert np.array_equal(np.diff(grazing["offsets"]), n) and not np.any(grazing["kind"] == 0)
    assert np.allclose(np.abs(grazing["a"][direct]), np.abs(f["a"][direct]) * 10 ** (-6.03 / 20), rtol=1e-3, atol=1e-15)       # 6 dB at the edge of the shadow
    assert np.array_equal(grazing["a"][~direct], f["a"][~direct])
    deep = worlds._past_far_hills(f, np.full_like(line, 20.0), np.full((6, len(sats)), 30.0 * root), sats, fc)
    link = np.repeat(np.arange(len(n)), n)
    low = np.repeat(np.asarray(sats.info["elevation"]) <= 20, 6)[link] & direct
    v = 30.0 - 0.1
    assert np.allclose(np.abs(deep["a"][low]), np.abs(f["a"][low]) * 10 ** (-(6.9 + 20 * np.log10(np.hypot(v, 1) + v)) / 20), rtol=1e-3, atol=1e-15)
    assert np.array_equal(deep["a"][~low], f["a"][~low]) and np.array_equal(deep["offsets"], f["offsets"])


def test_echoes_stay_where_far_hills_take_the_direct_wave(place):
    # they are weak next to the direct wave, but all there is once a far hill has taken it: no link of the file may lose them
    sky, fc = atlas.Sky(place[1]), 2.25e9
    count = np.zeros(2, int)
    for t in range(8):
        p = sky.scenario.make_tracer().trace(sky.sky.positions[t], sky.street.positions, fc)
        d = np.linalg.norm(sky.sky.positions[t] - sky.street.positions, axis=1)
        echo = np.sum(np.where((p.valid & (p.kind == KIND_SCATTERING))[..., None, None], np.abs(p.a) ** 2, 0), (1, 2, 3)) / 2 * (4 * np.pi * d * fc / SPEED_OF_LIGHT) ** 2
        lost = (sky._others(fc)[0][t] == 0) & ~sky._others(fc)[3][t]
        count += np.sum(lost & (echo > 0)), np.sum(echo > 0)
    assert count[0] == 0 and count[1] > 10


def test_satellites_between_the_traced_directions(place):
    sky, fc = atlas.Sky(place[1]), 2.25e9
    # exactly in a traced direction: the fields of the direct wave and its mirror, as one trace of both together
    k = [2, 11, 19]
    f = sky.fly(dict(position=sky.sky.positions[k]), fc, min_elevation_deg=0)
    p = sky.scenario.make_tracer(terrain_waves=dict(echoes=1)).trace(sky.sky.positions[k[1]], sky.street.positions, fc)
    see = f.los[:, 1] & p.los()
    a = np.where((p.valid & (p.kind != KIND_SCATTERING))[..., None, None], p.a * np.exp(-2j * np.pi * fc * (p.delay - f.delay_s[:, 1][:, None]))[..., None, None], 0)
    one = 10 * np.log10(0.5 * np.sum(np.abs(a.sum(1)) ** 2, (1, 2)))
    assert see.any() and np.abs(f.gain_db[see, 1] - one[see]).max() < 0.1
    # the paths of a moment between them add up to the same gain
    g = sky.fly(dict(position=sky_satellites([30.0, 200.0], [6.0, 33.0]).positions), fc, min_elevation_deg=0)
    for t in (0, 1):
        p = g.paths(t)
        a = np.where(p.valid[..., None, None], p.a * np.exp(-2j * np.pi * fc * (p.delay - g.delay_s[:, t][:, None]))[..., None, None], 0)
        echo = (p.kind == KIND_SCATTERING)[..., None, None]
        both = np.sum(np.abs(np.where(echo, 0, a).sum(1)) ** 2, (1, 2)) + np.sum(np.abs(np.where(echo, a, 0)) ** 2, (1, 2, 3))
        see = g.los[:, t]
        assert np.allclose(10 * np.log10(0.5 * both[see]), g.gain_db[see, t], atol=0.01)


def test_the_middle_of_a_fine_map_that_lies_beside_its_true_place(monkeypatch):
    def heights(name, la, lo, *a, **k):                                           # the fine map has the same ground 0.02 degrees further north, and ends
        la = np.asarray(la) - (0.02 if name == "fine" else 0)
        z = 1000 * np.sin(np.radians(la - 10) * 3000)
        return np.where(np.abs(la - 10) < 0.03, z + 5, np.nan) if name == "fine" else z
    monkeypatch.setattr(pp, "_heights", heights)
    at = dict(fine=300.0, far=1000.0, step=20.0)
    plain, moved = worlds.site_terrain("mars", 10.0, 40.0, **at)[0], worlds.site_terrain("mars", 10.0, 40.0, "fine", at=(10.02, 40.0), **at)[0]
    assert moved.info["shift_m"] == 5 and np.allclose(plain.z, moved.z, atol=0.1)


def test_false_hills_of_the_map_of_mars(monkeypatch):
    monkeypatch.setattr(pp, "_heights", lambda name, la, lo, *a, **k: np.zeros(np.shape(la)))
    p = worlds.world_places()
    used = {n: worlds.site_terrain("mars", q["lat"], q["lon"], step=100.0)[0].info["coarse"] for n, q in p.items() if q["world"] == "mars"}
    assert {n for n, m in used.items() if m == "mars-463m"} == {"mars-ares", "mars-gusev", "mars-meridiani"}


def test_the_places_of_the_library():
    p = worlds.world_places()
    assert len(p) == 34 and sum(q["world"] == "moon" for q in p.values()) == 21
    for name, q in p.items():
        assert name.startswith(q["world"] + "-") and -90 <= q["lat"] <= 90 and q["what"] and q["map_spacing_m"] > 0
        assert q["map"] is None or q["map"] in pp.HEIGHT_MAPS or q["map"].startswith("https://astrogeo-ard.s3")
    with pytest.raises(KeyError, match="world_places"):
        worlds.world_scenario("moon-nowhere")


def test_the_index_of_the_library_fits_its_places():
    idx = json.loads((Path(library.__file__).parent / "data" / "library_worlds-1.json").read_text(encoding="utf-8"))
    e, p = idx["scenarios"], worlds.world_places()
    assert not any(c.startswith("http") for c in idx["attribution"]) and idx["license"] == "CC-BY-4.0"
    assert set(e) == set(p) and idx["n_scenarios"] == 34 and idx["total_bytes"] == sum(q["bytes"] for q in e.values())
    for n, q in e.items():
        assert (q["world"], q["lat"], q["lon"], q["directions"]) == (p[n]["world"], p[n]["lat"], p[n]["lon"], 169) and len(q["sha256"]) == 64
        assert q["fine"] == (q["map_spacing_m"] <= 5)


def test_search_for_other_worlds(monkeypatch):
    e = {"moon-a": dict(kind="world", world="moon", what="ridge"), "mars-b": dict(kind="world", world="mars"), "b-sky": dict(kind="satellite"), "paris": {}}
    monkeypatch.setattr(library, "library_index", lambda *a, **k: dict(scenarios=e, by_library={}))
    names = lambda **k: [r["name"] for r in atlas.search(**k)]  # noqa: E731
    assert names() == ["paris"] and names(satellite=True) == ["b-sky"] and names(world=True) == ["mars-b", "moon-a"]
    assert names(world="moon") == ["moon-a"] and names(text="ridge", world=True) == ["moon-a"]
