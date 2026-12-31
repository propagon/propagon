"""Traffic, sensors, sequences and the scenario catalog (3.1)."""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import propagon as pg
from propagon import multimodal as mm
from propagon.multimodal.sensors import LABELS
from propagon.multimodal.streets import _assemble, _distance
from propagon.multimodal.traffic import _separation

C = 299_792_458.0

OSM = """<osm version="0.6">
<node id="1" lat="41.0000" lon="-87.0000"/><node id="2" lat="41.0000" lon="-86.9980"/><node id="3" lat="41.0000" lon="-86.9960"/>
<node id="4" lat="41.0015" lon="-86.9980"/><node id="5" lat="40.9985" lon="-86.9980"/><node id="6" lat="41.0010" lon="-86.9970"/>
<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="highway" v="secondary"/><tag k="lanes" v="4"/><tag k="maxspeed" v="30 mph"/><tag k="name" v="Main St"/></way>
<way id="11"><nd ref="4"/><nd ref="2"/><nd ref="5"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
<way id="12"><nd ref="4"/><nd ref="6"/><tag k="highway" v="footway"/></way>
</osm>"""


# ----------------------------------------------------------------- streets
def test_grid_streets_match_city_grid():
    net = mm.grid_streets(4, 3)
    scene = pg.city_grid(4, 3)
    assert sorted(np.bincount(net.degree)[[1, 4]]) == [6, 10]
    for s in net.streets:
        edge = s.line + 0.0
        d = np.diff(edge, axis=0)[0] / s.length
        n = np.array([d[1], -d[0]])
        for off in (-1, 1):                                          # the sidewalks end before the walls
            p = edge.mean(0) + off * (s.half_width + s.sidewalk) * n
            assert scene.inside(np.r_[p, 1.0][None])[0] < 0


def test_streets_from_osm():
    net = mm.streets_from_osm(OSM, origin=(41.0, -86.998))
    assert len(net.streets) == 4 and sorted(net.degree) == [1, 1, 1, 1, 4]
    main = [s for s in net.streets if s.name == "Main St"]
    assert len(main) == 2 and all(s.lanes_ab == s.lanes_ba == 2 and abs(s.speed - 13.41) < 0.01 for s in main)
    assert all(s.lanes_ab + s.lanes_ba == 1 for s in net.streets if s not in main)
    assert abs(main[0].length - 168.2) < 1.0
    cut = net.clip((-50, 50), (-60, 60))
    assert np.all(np.abs(cut.nodes) <= [50.01, 60.01]) and len(cut.streets) == 4
    again = mm.StreetNetwork.from_record(net.record())
    assert [s.length for s in again.streets] == pytest.approx([s.length for s in net.streets], abs=0.01)
    with pytest.raises(ValueError, match="no streets"):
        mm.streets_from_osm("<osm></osm>")


def test_ground_labels():
    net = mm.grid_streets(4, 4)
    lab = net.ground_labels([[0, 40], [0, 5], [5, 40], [30, 30], [0, 7.5]])
    assert lab.tolist() == [2, 2, 3, 1, 4]


# ----------------------------------------------------------------- traffic
def test_idm_published_behaviour():
    m = mm.IDM()
    # Treiber et al. 2000: 0 to 100 km/h within 45 s with Table I
    v, t = 0.0, 0.0
    while v < 100 / 3.6:
        v += float(m.acceleration(v, 120 / 3.6)) * 0.01
        t += 0.01
    assert 42 < t <= 45
    for v in (3.0, 10.0, 12.0):
        assert abs(float(m.acceleration(v, 13.9, m.equilibrium_gap(v, 13.9), v))) < 1e-9


@pytest.mark.parametrize("kw,seed", [({}, 1), (dict(lanes=2, lane_width=3.0), 2), (dict(drive_on="left"), 3)])
def test_traffic_is_safe_and_repeatable(kw, seed):
    net = mm.grid_streets(3, 3, **kw)
    tr = mm.simulate_traffic(net, 30, 20, duration=30, dt=0.5, seed=seed)
    assert min(tr.min_clearance(i) for i in range(len(tr))) > 0.2
    v = tr.select("vehicle")
    assert np.nanmax(v.speed) < 13.9 * 1.1 + 0.1 and np.nanmean(v.speed) > 1.0
    step = np.linalg.norm(np.diff(v.position, axis=0), axis=-1)
    assert np.nanmax(step) < 13.9 * 1.1 * 0.5 + 1.0                  # nobody jumps
    p = tr.select([n for n, k in zip(tr.names, tr.kinds) if k in ("pedestrian", "child")])
    assert len(p.names) == 20 and 0.6 < np.nanmean(p.speed) < 1.6
    assert np.nanmax(p.speed) < 1.3 * 2.2 + 1e-6
    # people are on sidewalks or crosswalks, vehicles on the road
    lab = net.ground_labels(p.position[p.present][:, :2])
    assert np.mean((lab == 3) | (lab == 4) | (lab == 2)) > 0.99
    again = mm.simulate_traffic(net, 30, 20, duration=30, dt=0.5, seed=seed)
    np.testing.assert_array_equal(tr.position, again.position)


def test_vehicles_keep_to_their_side():
    for side, sign in (("right", -1), ("left", 1)):
        tr = mm.simulate_traffic(mm.grid_streets(3, 3, drive_on=side), 15, duration=20, dt=1.0, seed=0)
        h = np.radians(tr.heading)
        # eastbound on the street y = +-40, away from the junctions
        east = tr.present & (np.abs(np.sin(h)) < 1e-3) & (np.cos(h) > 0) & (np.abs(np.abs(tr.position[..., 1]) - 40) < 3)
        off = np.abs(tr.position[..., 1][east])
        y = tr.position[..., 1][east]
        assert east.any() and np.allclose(y - np.sign(y) * 40, sign * 1.625, atol=0.05), off


def gap_to_walls(users, scene):
    """Distance (m) from the nearest vehicle body to a (rectangular) building."""
    out = [np.inf]
    for u in users:
        (length, width, _), h = mm.DIMENSIONS[u.kind], math.radians(u.heading)
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2 * (length, width)
        c = c @ [[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]] + [u.x, u.y]
        out += [_separation(c, b.footprint) for b in scene.buildings]
    return min(out)


def test_traffic_step_by_step():
    net = mm.grid_streets(3, 3)
    tr = mm.simulate_traffic(net, 10, 4, duration=6, dt=0.5, seed=6)
    live = mm.Traffic(net, 10, 4, seed=6)
    for i, t in enumerate(tr.times):
        live.advance(30 + t)
        now = {u.name: u for u in live.users}
        assert sorted(now) == sorted(np.array(tr.names)[tr.present[i]])
        for n, u in now.items():
            k = tr.index(n)
            assert (u.x, u.y, u.heading, u.speed) == (*tr.position[i, k, :2], tr.heading[i, k], tr.speed[i, k]) and u.kind == tr.kinds[k]
    assert live.time == pytest.approx(36)


def test_vehicles_stay_out_of_buildings():
    net, scene = mm.grid_streets(3, 3), pg.city_grid(3, 3)
    mix = dict(car=0.4, van=0.2, bus=0.2, truck=0.2)
    scene.add_building([[34, -5], [44, -5], [44, 5], [34, 5]], 12)                    # a house in the middle of a street
    scene.add_building([[-34, 8], [-34.5, 8], [-34.5, 12], [-34, 12]], 12)            # and a post beside the lane of another one
    traffic = mm.Traffic(net, 12, seed=2, scene=scene, mix=mix, signals=False, margin=0.5)
    used, free = set(), []
    for t in np.arange(0, 240, 0.5):
        traffic.advance(t)
        assert gap_to_walls(traffic.users, scene) > 0.45
        used |= {(round(u.x / 80), u.kind) for u in traffic.users if abs(abs(u.x) - 40) < 3 and abs(u.y) < 25}
        free.append(sum(u.speed > 1 for u in traffic.users))
    assert not {k for x, k in used if x > 0} and len({k for x, k in used}) >= 2 and np.mean(free) > 5
    with pytest.raises(ValueError, match="no vehicle gets past"):
        everywhere = pg.Scene()
        everywhere.add_building([[-200, -200], [200, -200], [200, 200], [-200, 200]], 10)
        mm.Traffic(net, 3, scene=everywhere)


def test_a_new_building_closes_a_street():
    net, scene = mm.grid_streets(3, 3), pg.city_grid(3, 3)
    traffic = mm.Traffic(net, 14, seed=1, scene=scene, signals=False)
    traffic.advance(40)
    before = {u.name for u in traffic.users}
    scene.add_building([[30, -60], [50, -60], [50, 60], [30, 60]], 12)                 # over a whole street and its junctions
    traffic.rebuild(scene)
    assert gap_to_walls(traffic.users, scene) > 0.25 and before - {u.name for u in traffic.users}
    for t in np.arange(40, 160, 0.5):
        traffic.advance(t)
        assert gap_to_walls(traffic.users, scene) > 0.25
    assert len(traffic.users) == 14                                                    # others came for those who are gone


def test_long_vehicles_get_out_of_short_streets():
    """A truck does not fit between two close junctions, so it needs the right to
    drive through both of them at once, or it waits in the first one for ever."""
    n = [(-120, 0), (0, 0), (16, 0), (136, 0), (0, 90), (0, -90), (16, 90), (16, -90)]
    ways = [(0, 1), (1, 2), (2, 3), (1, 4), (1, 5), (2, 6), (2, 7)]
    net = mm.StreetNetwork(n, [mm.Street(a, b, [n[a], n[b]]) for a, b in ways])
    tr = mm.simulate_traffic(net, 8, duration=400, dt=20, warmup=0, seed=0, mix=dict(truck=1.0), signals=False)
    went = np.linalg.norm(tr.position[6:] - tr.position[:-6], axis=-1)
    assert not np.any(went < 1) and len(tr.names) > 40                                 # nobody stands still for two minutes


def test_streets_are_found_between_the_buildings():
    scene = pg.city_grid(4, 4)
    net = mm.find_streets(scene)
    real = mm.grid_streets(4, 4)
    inner = real.nodes[real.degree == 4]
    assert np.sum(net.degree == 4) == len(inner) == 9                                  # the junctions of the grid
    assert all(np.linalg.norm(net.nodes - p, axis=1).min() < 3 for p in inner)
    assert len(net.largest_component().streets) == len(net.streets)
    traffic = mm.Traffic(net, 10, seed=0, scene=scene)
    for t in range(0, 60, 2):
        traffic.advance(t)
        assert gap_to_walls(traffic.users, scene) > 0.25
    # a ring around a single house, a crossing where there is nothing, and shapes that are no buildings
    house, tent = pg.Scene(), pg.Scene()
    house.add_building([[-20, -15], [20, -15], [20, 15], [-20, 15]], 10)
    tent.add_mesh([[-20, -15, 0], [20, -15, 0], [0, 15, 0], [0, 0, 12]], [[0, 1, 3], [1, 2, 3], [2, 0, 3]])
    area = ((-100, 100), (-90, 90))
    for s in (house, tent):
        ring = mm.find_streets(s, area)
        p = np.concatenate([x.line for x in ring.streets])
        assert np.ptp(p, axis=0).min() > 60 and np.abs(p).max(1).min() > 20, ring
    assert len(mm.find_streets(pg.Scene(), area).streets) == 4
    with pytest.raises(ValueError, match="too small"):
        mm.find_streets(house, ((-20, 20), (-20, 20)))


def test_kerbs():
    n = [(0, 0), (100, 0), (0, 100), (-100, 0)]
    net = mm.StreetNetwork(n, [mm.Street(0, k, [n[0], n[k]], lane_width=3.0) for k in (1, 2, 3)])
    kerbs = net.kerbs()
    r = net.junction_radius(0)
    assert len(kerbs) == 6 and r > 5
    np.testing.assert_allclose(sorted(k[0].tolist() for k in kerbs[:2]), [[r, -3], [r, 3]])
    np.testing.assert_allclose([k[-1][0] for k in kerbs[:2]], 100)
    # two junctions so close together that nothing of the street between them is left
    n = [(0, 0), (9, 0), (-80, 0), (90, 0), (0, 80), (9, -80)]
    net = mm.StreetNetwork(n, [mm.Street(a, b, [n[a], n[b]]) for a, b in ((2, 0), (0, 1), (1, 3), (0, 4), (1, 5))])
    assert len(net.kerbs()) == 8


def slanted_streets():
    """A road with a lane on each side of a narrow strip, and two side streets that
    cross it at 45 degrees: sharp corners, where long vehicles swing out."""
    one, both, lines, xs = dict(lanes_ab=1, lanes_ba=0), dict(lanes_ab=1, lanes_ba=1), [], (-50.0, 40.0)
    for y, way in ((-4.5, 1), (4.5, -1)):
        stops = [-130.0, *(x + y for x in xs), 130.0]
        lines += [(np.array([[a, y], [b, y]][::way]), one) for a, b in zip(stops[:-1], stops[1:])]
    for x in xs:
        lines += [(np.array([[x + a, a], [x + b, b]]), both) for a, b in ((-90, -4.5), (-4.5, 4.5), (4.5, 90))]
    return _assemble(lines)


def test_crosswalks():
    net = mm.grid_streets(3, 3, lanes=2, lane_width=3.0)
    zebra = net.crosswalks()
    assert len(zebra) == 4 * np.sum(net.degree == 4) == 16                             # and none at the ends of the streets
    for a, b in zebra:
        k = int(np.argmin(np.linalg.norm(net.nodes - (a + b) / 2, axis=1)))
        assert np.hypot(*(b - a)) == pytest.approx(12) and np.linalg.norm(net.nodes[k] - (a + b) / 2) == pytest.approx(net.junction_radius(k) - 2)
    assert np.all(net.ground_labels([z.mean(0) for z in zebra]) == 4)
    # there, and nowhere else, people cross a street
    tr = mm.simulate_traffic(net, 0, 60, duration=60, dt=0.5, warmup=20, seed=1, signals=False)
    p = tr.position[..., :2].reshape(-1, 2)
    p = p[np.isin(net.ground_labels(p), (2, 4))]
    assert len(p) > 200 and np.min([_distance(p, z)[0] for z in zebra], axis=0).max() < 1.2


def test_junctions_keep_their_shape_at_the_edge():
    net = mm.grid_streets(4, 4)
    size = [net.junction_radius(k) for k in range(len(net.nodes)) if net.degree[k] == 4]
    x, y = (-90.0, 75.0), (-85.0, 85.0)                                                # five metres beyond some junctions, and before others
    cut, whole = net.clip(x, y), net.clip(x, y, junctions=True)
    for n, same in ((cut, False), (whole, True)):
        inside = [k for k, p in enumerate(n.nodes) if x[0] < p[0] < x[1] and y[0] < p[1] < y[1] and n.degree[k] > 2]
        r = [n.junction_radius(k) for k in inside]
        assert len(r) == 6 and (np.allclose(r, size[0]) if same else min(r) < 0.5 * size[0])
    assert np.all((cut.nodes >= (x[0], y[0])) & (cut.nodes <= (x[1], y[1])))              # nothing of the street right behind the edge
    reach = np.abs(whole.nodes).max(0)
    assert np.all(reach < 80 + 2.6 * size[0]) and whole.nodes[:, 0].max() == pytest.approx(80 - size[0])
    assert len(net.clip((-20, 20), (-60, -20), junctions=True).streets) == 1           # a street without a junction there
    assert not net.clip((10, 20), (10, 20), junctions=True).streets


@pytest.mark.parametrize("signals", [True, False])
def test_vehicles_and_people_wait_for_each_other(signals):
    tr = mm.simulate_traffic(slanted_streets(), 14, 50, duration=60, dt=0.1, warmup=20, seed=2, signals=signals)
    foot = np.isin(tr.kinds, ("pedestrian", "child"))
    people, near = tr.position[:, foot, :2], 0
    for k in np.flatnonzero(~foot):
        h = np.radians(tr.heading[:, k])
        ahead, d = np.stack([np.cos(h), np.sin(h)], -1), people - tr.position[:, k, None, :2]
        a, b = np.einsum("tkj,tj->tk", d, ahead), np.einsum("tkj,tj->tk", d, np.stack([-ahead[:, 1], ahead[:, 0]], -1))
        gap = np.hypot(np.maximum(np.abs(a) - tr.dims[k, 0] / 2, 0), np.maximum(np.abs(b) - tr.dims[k, 1] / 2, 0))
        gap = gap[tr.present[:, k]]
        assert gap.min(initial=9) > 0.25, tr.names[k]                                  # nobody is run over, not even at the corners
        near += np.sum(gap < 3)
    assert near > 500 and np.nanmean(tr.speed[:, foot]) > 0.8 and np.nanmean(tr.speed[:, ~foot] > 1) > 0.3      # and both get on


def test_a_vehicle_goes_around_the_block_again():
    """Between junctions so close together it asks for several at once, and has driven them before."""
    traffic = mm.Traffic(mm.grid_streets(4, 4, block=12, street=10), 6, seed=4, signals=False, mix=dict(van=1.0))
    still = {}
    for t in range(300):
        traffic.advance(t)
        still = {u.name: 0 if u.speed > 0.1 else still.get(u.name, 0) + 1 for u in traffic.users}
        assert max(still.values()) < 70, t


def test_trajectories_resample_and_sumo_round_trip(tmp_path):
    tr = mm.simulate_traffic(mm.grid_streets(3, 3), 12, 6, duration=4, dt=0.5, seed=4)
    r = tr.resample([0.25, 1.0, 4.0])
    np.testing.assert_allclose(r.position[1], tr.position[2])
    np.testing.assert_allclose(r.position[0], 0.5 * (tr.position[0] + tr.position[1]))
    f = tr.to_sumo_fcd(tmp_path / "f.xml")
    q = mm.read_sumo_fcd(f)
    q = q.select(tr.names)
    np.testing.assert_allclose(q.position, tr.position, atol=2e-3)
    np.testing.assert_allclose(np.cos(np.radians(q.heading - tr.heading)), np.where(tr.present, 1.0, np.nan), atol=1e-6)
    assert q.kinds == tr.kinds
    with pytest.raises(ValueError):
        tr.resample([5.0])


def test_sumo_network_says_when_people_drive_on_the_left(tmp_path):
    for side in ("right", "left"):
        _, edges = mm.grid_streets(3, 3, drive_on=side).to_sumo(tmp_path / side)
        text = open(edges, encoding="utf-8").read()
        ET.fromstring(text)
        assert ("lefthand" in text) == (side == "left")


# ----------------------------------------------------------------- bodies
def test_skin_against_published_values():
    # Gabriel model values in Table I of Wu, Rappaport and Collins, arXiv:1503.05944
    for f, e in ((28e9, 16.6 - 16.6j), (60e9, 8.0 - 10.9j), (73e9, 6.8 - 9.3j)):
        got = mm.skin_permittivity(f)
        assert abs(got.real - e.real) < 0.06 and abs(got.imag - e.imag) < 0.06
        fit = pg.get_material("skin").permittivity(f)
        assert abs(fit - got) / abs(got) < 0.03


def test_bodies_are_closed_and_have_their_size():
    for k in ("car", "van", "bus", "truck"):
        o = mm.road_user(k)
        T = o.world_triangles()
        L, W, H = mm.DIMENSIONS[k]
        assert np.allclose(np.ptp(T.reshape(-1, 3), axis=0)[:2], [L, W]) and T[..., 2].max() == pytest.approx(H)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        assert np.allclose(n.sum(0), 0, atol=1e-9)                   # closed surface
        vol = np.einsum("ij,ij->", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6
        assert 0.4 * L * W * H < vol < L * W * H
    with pytest.raises(ValueError):
        mm.road_user("tram")


# ----------------------------------------------------------------- sensors
@pytest.fixture(scope="module")
def wall_view():
    s = pg.Scene()
    s.add_building([[20, -30], [30, -30], [30, 30], [20, 30]], height=20)
    s.add_object(mm.road_user("car", "car 0", position=(12, 0, 0), orientation=(90, 0, 0), velocity=(0, 5, 0)))
    s.add_object(mm.road_user("pedestrian", "pedestrian 0", position=(8, 4, 0)))
    return mm.View(s)


def test_camera_geometry(wall_view):
    cam = mm.CameraSensor(position=(0, 0, 1.5), width=160, height=90, fov_deg=60)
    d = cam.capture(wall_view, rgb=False)
    # straight ahead: the side of the car (z between 0.17 H and H), its flank 0.9 m closer than its centre
    assert d["depth"][46, 80] == pytest.approx(12 - 0.9, abs=0.02)
    sky = d["labels"] == LABELS["sky"]
    assert np.isinf(d["depth"][sky]).all() and np.isfinite(d["depth"][~sky]).all()
    wall = d["labels"] == LABELS["building"]
    np.testing.assert_allclose(d["depth"][wall], 20.0, atol=1e-4)      # depth, not distance, is constant on it
    P = mm.depth_to_points(d["depth"], d["intrinsics"], d["extrinsics"])
    lab = d["labels"][np.isfinite(d["depth"])]
    np.testing.assert_allclose(P[lab == LABELS["building"], 0], 20.0, atol=1e-3)
    np.testing.assert_allclose(P[lab == LABELS["ground"], 2], 0.0, atol=1e-3)
    names = {b["name"]: b for b in d["boxes"]}
    assert set(names) == {"car 0", "pedestrian 0"}
    # the projected 3D box encloses the visible pixels
    b = names["pedestrian 0"]
    uv, _ = cam.camera(wall_view).project(mm.box_corners(b), 160, 90)
    assert uv[:, 0].min() - 1 <= b["bbox"][0] and uv[:, 0].max() + 1 >= b["bbox"][2]
    assert b["size"] == pytest.approx([0.5, 0.5, 1.75]) and b["center"] == pytest.approx([8, 4, 0.875])
    assert names["car 0"]["size"] == pytest.approx([4.5, 1.8, 1.5]) and names["car 0"]["yaw"] == pytest.approx(90)


def test_camera_image_paints_objects_and_streets():
    s = pg.Scene()
    net = mm.grid_streets(2, 2)
    s.add_object(mm.road_user("car", "car 0", position=(0, 20, 0)))
    cam = mm.CameraSensor(position=(0, 20, 30), pitch=89.99, width=60, height=60, fov_deg=60, samples=1, ambient_occlusion=0)
    a = cam.capture(mm.View(s, net))
    assert a["rgb"].shape == (60, 60, 3) and a["rgb"].dtype == np.uint8
    b = cam.capture(mm.View(s))
    road = a["labels"] == LABELS["road"]
    assert road.any() and np.abs(a["rgb"][road].astype(int) - b["rgb"][road]).mean() > 15
    c = pg.render(s, cam.camera(mm.View(s)), width=60, height=60, samples=1, object_colors={"car 0": (1, 0, 0)})
    px = c[a["labels"] == LABELS["car"]].astype(int)
    assert np.median(px[:, 0] - px[:, 2]) > 60


def test_lidar(wall_view):
    lid = mm.Lidar(position=(0, 0, 1.8), noise=0.0, range_10=500.0)
    s = lid.scan(wall_view)
    np.testing.assert_allclose(np.linalg.norm(s["points"], axis=1), s["range"], rtol=1e-5)
    np.testing.assert_allclose(s["points"] @ s["rotation"].T + s["position"], s["world"], atol=1e-4)
    w = s["labels"] == LABELS["building"]
    front = w & (np.abs(s["world"][:, 1]) < 29.9) & (s["world"][:, 2] < 19.9)
    np.testing.assert_allclose(s["world"][front, 0], 20.0, atol=1e-3)
    # intensity on the wall is reflectivity times the cosine of incidence
    np.testing.assert_allclose(s["intensity"][front], 0.4 * 20.0 / s["range"][front], rtol=1e-4)
    assert {LABELS["car"], LABELS["pedestrian"], LABELS["ground"]} <= set(s["labels"].tolist())
    # range at which a 10 % target is still seen, and fog
    ten = {k: 0.1 for k in LABELS}
    hit = mm.Lidar(position=(0, 0, 1.8), noise=0, range_10=20.001, reflectivity=ten, fov_deg=(0, 1), channels=2).scan(wall_view)
    far = hit["labels"] == LABELS["building"]
    assert far.any() and hit["range"][far].max() < 20.05
    fog = mm.Lidar(position=(0, 0, 1.8), noise=0, range_10=20.001, reflectivity=ten, extinction=0.01).scan(wall_view)
    assert not np.any(fog["labels"] == LABELS["building"])
    half = mm.Lidar(position=(0, 0, 1.8), dropout=0.5, range_10=500.0).scan(wall_view, seed=1)
    assert abs(len(half["range"]) / len(s["range"]) - 0.5) < 0.03


def test_lidar_on_a_moving_host(wall_view):
    kw = dict(host="car 0", position=(0, 0, 1.8), noise=0.0, fov_deg=(0, 1), channels=2)
    a = mm.Lidar(**kw).scan(wall_view)
    b = mm.Lidar(motion=True, **kw).scan(wall_view)
    assert a["position"] == pytest.approx([12, 0, 1.8])
    # sensor x is the heading of the car (+y); the wall is to its right
    wall = a["labels"] == LABELS["building"]
    assert np.all(a["points"][wall, 1] < 0)
    # during the sweep the car drives 0.5 m along the wall: true points stay on it
    np.testing.assert_allclose(b["world"][b["labels"] == LABELS["building"], 0], 20, atol=1e-3)
    i = np.argmax(b["time"])
    origin = b["world"][i] - b["points"][i] @ b["rotation"].T
    assert origin == pytest.approx([12, 5 * b["time"][i], 1.8], abs=1e-3)


# ----------------------------------------------------------------- sequences
@pytest.fixture(scope="module")
def sequence():
    scene, net = pg.city_grid(4, 4, seed=1), mm.grid_streets(4, 4)
    tr = mm.simulate_traffic(net, 16, 8, duration=1.0, dt=0.1, seed=3)
    ego = next(n for i, (n, k) in enumerate(zip(tr.names, tr.kinds)) if k == "car" and tr.present[:, i].all())
    s = mm.record(scene, tr, {"rsu": (-9, -9, 6), "v2v": ego}, "all", (28e9, 3.5e9),
                  [mm.CameraSensor("cam", (-9, -9, 6), yaw=45, pitch=18, width=96, height=54, samples=1)],
                  [mm.Lidar("lidar", host=ego, channels=8, azimuth_step=2.0)], net, times=[0, 0.1, 0.5], max_depth=1)
    assert not scene.objects
    return s


def test_sequence_links_agree_with_the_scene(sequence):
    s = sequence
    for tx in s.transmitters:
        t = s.link_table(tx, 28e9)
        ok = t["present"].copy()
        if tx == "v2v":
            ok &= t["blocker"] != -3                                  # not to itself
        # ray-traced line of sight and what a straight look finds are the same thing
        np.testing.assert_array_equal(t["los"][ok], (t["blocker"] == -1)[ok])
        assert t["los"][ok].any() and not t["los"][ok].all()
        for i in range(len(s)):
            p = s.paths(i, tx, 28e9)
            for r in np.nonzero(t["los"][i])[0]:
                k = np.nonzero(p.valid[r] & (p.kind[r] == 0))[0][0]
                assert p.delay[r, k] == pytest.approx(t["distance"][i, r] / C, rel=1e-6)


def test_sequence_doppler_is_the_range_rate(sequence):
    s = sequence
    d = [s.link_table("rsu", 28e9)["distance"][i] for i in (0, 1)]
    a, b = s.paths(0, "rsu", 28e9), s.paths(1, "rsu", 28e9)
    n = 0
    for r in np.nonzero(a.los() & b.los())[0]:
        f = 0.5 * (a.doppler[r][a.valid[r] & (a.kind[r] == 0)][0] + b.doppler[r][b.valid[r] & (b.kind[r] == 0)][0])
        want = -(d[1][r] - d[0][r]) / 0.1 * 28e9 / C
        assert f == pytest.approx(want, abs=max(0.05 * abs(want), 25.0))
        n += 1
    assert n > 3


def test_sequence_file_round_trip(sequence, tmp_path):
    f = sequence.save(tmp_path / "s")
    assert f.endswith(".pgq")
    q = mm.load_sequence(f)
    assert q.receivers == sequence.receivers and q.traffic.names == sequence.traffic.names
    for tx in q.transmitters:
        for fc in q.carriers:
            a, b = sequence.link_table(tx, fc), q.link_table(tx, fc)
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
    for sensor in q.sensors:
        a, b = sequence.data(sensor, 1), q.data(sensor, 1)
        assert a.keys() == b.keys() and a.get("boxes") == b.get("boxes")
        for k in a:
            if k != "boxes":
                np.testing.assert_array_equal(a[k], b[k])
    # the stored scene and traffic give the same picture again
    d = q.sensors["cam"].capture(q.view(1), rgb=False)
    np.testing.assert_array_equal(d["labels"], q.data("cam", 1)["labels"])
    q.save(f)                                                         # over itself
    assert q.data("cam", 2)["rgb"].shape == (54, 96, 3)
    q.close()


def test_beams_point_at_the_user(sequence):
    P = sequence.beam_powers("rsu", 28e9, n_beams=16, orientation=(45, 0, 0))
    t = sequence.link_table("rsu", 28e9)
    az = np.linspace(-60, 60, 16)
    n = 0
    for i, r in zip(*np.nonzero(t["los"])):
        d = sequence.rx_positions[i, r] - sequence.tx_positions[i, 0]
        a = (np.degrees(np.arctan2(d[1], d[0])) - 45 + 180) % 360 - 180
        if abs(a) < 55:
            assert abs(az[P[i, r].argmax()] - a) < 9.0
            n += 1
    assert n > 3


def test_a_person_blocks_the_link():
    s = pg.Scene()
    P = np.array([[[10.0, 0, 0]], [[10.0, 3, 0]]])
    tr = mm.Trajectories([0.0, 1.0], ["pedestrian 0"], ["pedestrian"], [mm.DIMENSIONS["pedestrian"]], P, np.full((2, 1), 90.0), np.full((2, 1), 3.0))
    q = mm.record(s, tr, {"bs": (0, 0, 1.5)}, {"phone": (20.0, 0, 1.2)}, 28e9)
    t = q.link_table()
    assert t["los"][:, 0].tolist() == [False, True] and t["blocker"][:, 0].tolist() == [0, -1]
    assert t["gain_db"][0, 0] < t["gain_db"][1, 0] - 3


def test_city_sequence_on_a_real_map_format(tmp_path, monkeypatch):
    from propagon import atlas
    scene = pg.Scene(origin=(41.0, -86.998))
    for x in (-60, 25):
        for y in (-60, 25):
            scene.add_building([[x, y], [x + 35, y], [x + 35, y + 35], [x, y + 35]], height=15)
    sc = atlas.trace_scenario("corner", scene, {"bs": [[-24, -24, 18]]}, {"ue": [[0, 0, 1.5]]}, 3.5e9, max_depth=1)
    path = sc.save(tmp_path / "corner")
    asked = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return OSM.encode()

    def fake(req, timeout=0):
        asked.append(req)
        return Reply()
    monkeypatch.setattr("urllib.request.urlopen", fake)
    s = mm.city_sequence(path, vehicles=4, pedestrians=3, frames=2, cameras=lambda tr: [mm.CameraSensor("c", (0, 0, 2), host=tr.names[0], width=32, height=18)])
    assert len(asked) == 1 and s.carriers == [3.5e9] and s.transmitters == ["bs 0"] and s.meta["scenario"] == "corner"
    assert any("OpenStreetMap" in a for a in s.meta["attribution"])
    assert s.link_table()["los"].any()


def test_streets_are_painted_on_terrain():
    x = np.linspace(-60, 60, 13)
    ter = pg.Terrain(x, x, np.outer(np.ones(13), x) * 0.05 + 5)
    s = pg.Scene()
    ter.add_to(s)
    net = mm.grid_streets(2, 2)
    cam = mm.CameraSensor(position=(0, 0, 60), pitch=89.99, width=40, height=40, samples=1, ambient_occlusion=0)
    d = cam.capture(mm.View(s, net))
    road, green = d["labels"] == LABELS["road"], d["labels"] == LABELS["ground"]
    assert road.any() and green.any() and not np.any(d["labels"] == LABELS["structure"])
    assert np.ptp(d["rgb"][road].astype(int).mean(0)) < 15 < np.ptp(d["rgb"][green].astype(int).mean(0))
    tr = mm.simulate_traffic(net, 3, duration=0, dt=1, warmup=2)
    for o in tr.place(s, 0):
        assert o.position[2] == pytest.approx(5 + 0.05 * o.position[0], abs=1e-6)


def test_sequence_torch(sequence):
    torch = pytest.importorskip("torch")
    d = sequence.to_torch("cam", "rsu", 28e9, n_beams=16)
    x, pos, y = d[0]
    assert x.shape == (3, 54, 96) and pos.shape == (3,) and 0 <= int(y) < 16 and len(d) > 10
    xb, _, _ = next(iter(torch.utils.data.DataLoader(d, batch_size=4)))
    assert xb.shape == (4, 3, 54, 96)
    pts, _, blocked = sequence.to_torch("lidar", "rsu", 28e9, target="blocked")[0]
    assert pts.shape[1] == 4 and int(blocked) in (0, 1)


def test_record_checks_its_input():
    s, net = pg.city_grid(3, 3), mm.grid_streets(3, 3)
    tr = mm.simulate_traffic(net, 3, duration=0.1, dt=0.1, warmup=1)
    with pytest.raises(ValueError, match="own name"):
        mm.record(s, tr, cameras=[mm.CameraSensor("a"), mm.CameraSensor("a")])
    with pytest.raises(ValueError, match="no road user"):
        mm.record(s, tr, {"b": (0, 0, 5)}, ["nobody"])
    with pytest.raises(ValueError, match="not in the traffic"):
        mm.record(s, tr, lidars=[mm.Lidar(host="nobody")])
    with pytest.raises(ValueError, match="another scene"):
        mm.record(s, tr, {"b": (0, 0, 5)}, "all", tracer=pg.RayTracer(pg.city_grid(2, 2)))


# ----------------------------------------------------------------- catalog
FAST = [e.id for e in mm.scenario_catalog() if e.kind != "ray-traced"]


def test_catalog_covers_every_scenario():
    ids = [e.id for e in mm.scenario_catalog()]
    assert len(ids) == len(set(ids)) and len(ids) >= 60
    tails = {i.split("/", 1)[1] for i in ids}
    for name in pg.SCENARIOS:
        alias = {"InF": "InF-SL", "InH": "InH-Office-Mixed", "InH-Office": "InH-Office-Mixed", "UMi-StreetCanyon": "UMi"}.get(name, name)
        assert alias.removeprefix("NTN-") in tails or name.replace("-", "/", 1) in ids, name
    assert not [i for i in ids if i.startswith("more/")], "give the new scenario a title, a source and a layout in the catalog"
    assert mm.catalog_table().count("\n") == len(ids) + 1
    with pytest.raises(KeyError):
        mm.catalog_entry("nope")


@pytest.mark.parametrize("id", FAST)
def test_every_scenario_makes_a_dataset(id):
    d = mm.make_dataset(id, n=3, seed=2, subcarriers=8)
    assert len(d) == 3 and d["H"].shape[1] == 8 and np.isfinite(d["H"]).all() and np.abs(d["H"]).max() > 0
    assert d.meta["references"]
    np.testing.assert_array_equal(d["H"], mm.make_dataset(id, n=3, seed=2, subcarriers=8)["H"])


def test_multimodal_preset():
    s = mm.multimodal_preset("drive", seed=1, frames=2, width=64, height=36, vehicles=8, pedestrians=4, rgb=False)
    assert len(s) == 2 and len(s.receivers) == 1 and "labels" in s.data("camera", 0) and len(s.data("lidar", 1)["range"]) > 1000
    assert math.isfinite(s.link_table("rsu 1")["distance"][0, 0])
    with pytest.raises(ValueError):
        mm.multimodal_preset("nope")
