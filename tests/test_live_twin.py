"""The live digital twin (propagon.twin)."""
import json
import socket
import time

import numpy as np
import pytest

import propagon as pg
from propagon import multimodal as mm
from propagon import objects as ob
from propagon.coverage import Site
from propagon.multimodal.streets import _distance
from propagon.multimodal.traffic import _separation
from propagon.raytrace import INTER_REFLECTION
from propagon.twin import (Follower, Inbox, LiveTracer, LiveTwin, PracticeNetwork, Replay, Report,
                           SiteModel, Track, read_reports, report_from_rrc, report_to_rrc, write_reports)

FC = 3.5e9


def small_site(n=4, seed=1):
    s = pg.city_grid(n, n, height=(12, 28), seed=seed)
    a = pg.AntennaArray(8, 1, element="3gpp", electrical_tilt=90.0)
    c = Site.tri_sector([-80, 0, 32], 43, a, name="west") + Site.tri_sector([80, 0, 32], 43, a, name="east")
    return SiteModel.from_scene(s, c, fc=FC, bandwidth=100e6)


def by_route(p):
    """{(kind, points): (amplitude, delay, doppler)} for each receiver."""
    out = []
    for i in range(p.n_rx):
        d = {}
        for j in np.flatnonzero(p.valid[i]):
            x = p.points[i, j][np.isfinite(p.points[i, j])]
            d[(int(p.kind[i, j]), *np.round(x, 3))] = (np.abs(p.a[i, j]).sum(), p.delay[i, j], p.doppler[i, j])
        out.append(d)
    return out


# --------------------------------------------------------------------------- tracer
@pytest.mark.parametrize("depth", [1, 2])
def test_live_tracer_finds_the_paths_of_the_full_tracer(depth):
    s = pg.city_grid(4, 4)
    rng = np.random.default_rng(0)
    for i in range(10):
        lane, q, east = 80 * rng.integers(-1, 2) + 3, rng.uniform(-140, 140), i % 2
        s.add_object([ob.car, ob.bus, ob.van][i % 3](f"v{i}", position=[q, lane, 0] if east else [lane, q, 0],
                                                     orientation=[0 if east else 90, 0, 0],
                                                     velocity=[12, 0, 0] if east else [0, 12, 0]))
    rx = np.c_[rng.uniform(-140, 140, 20), 80 * rng.integers(-1, 2, 20) - 6.0, np.full(20, 1.5)]
    tx, v = [0, 2, 6.0], np.array([1.0, 0.5, 0])
    full, live = pg.RayTracer(s, max_depth=depth), LiveTracer(s, max_depth=depth)
    moving = 0
    for _ in range(3):
        a = by_route(full.trace(tx, rx, FC, rx_velocity=v))
        b = by_route(live.trace(tx, rx, FC, rx_velocity=v))
        for x, y in zip(a, b):
            assert not set(x) - set(y)                      # nothing is missing
            assert len(set(y) - set(x)) <= 1                # aimed rays may hit what a fan of rays misses
            for k in x:
                np.testing.assert_allclose(y[k][0], x[k][0], rtol=1e-9)
                np.testing.assert_allclose(y[k][1:], x[k][1:], rtol=1e-9, atol=1e-6)
                moving += abs(x[k][2]) > 20
        s.step(0.2)
    assert moving                                           # paths by way of vehicles were among them
    assert live.stats["retraced"] == 0 and live.stats["kept"]  # and the still part was not traced again


def test_live_tracer_keeps_what_did_not_move():
    s = pg.city_grid(4, 4, height=(12, 28), seed=1)
    s.add_object(ob.bus("bus", position=[0, -10, 0], velocity=[8, 0, 0]))
    lt, tx = LiveTracer(s, max_depth=2), [-80, 0, 32]
    rx = np.c_[np.linspace(-90, 90, 40), np.zeros(40), np.full(40, 1.5)]
    full = lt.trace(tx, rx, 3.5e9)
    for some in (rx[:7], rx[:0], rx, rx[::-1]):             # fewer, none, more, others
        p = lt.trace(tx, some, 3.5e9)
        assert p.n_rx == len(some)
        g = full.path_gain().sum(1)[[int(np.flatnonzero((rx == q).all(1))[0]) for q in some]] if len(some) else np.zeros(0)
        np.testing.assert_allclose(p.path_gain().sum(1), g, rtol=1e-12)


def test_live_tracer_goes_on_when_vehicles_leave(tmp_path):
    s = pg.city_grid(4, 4, height=(12, 28), seed=1)
    for k in range(3):
        s.add_object(ob.bus(f"bus {k}", position=[60 * k, -10, 0], velocity=[8, 0, 0]))
    lt, tx, rx = LiveTracer(s), [-80, 0, 32], np.c_[np.linspace(-90, 90, 12), np.zeros(12), np.full(12, 1.5)]
    lt.trace(tx, rx, FC)
    still = len(lt.tracer._still_faces.normal)
    assert all(f.max() < still for e in lt._still.values() for f in e["seqs"]["faces"].values())
    e = next(iter(lt._still.values()))                      # as 8.0 to 9.3 wrote them down
    e["seqs"]["faces"][2] = np.r_[e["seqs"]["faces"][2], [[0, still + 14]]]
    f = lt.save(tmp_path / "paths.npz")
    for k in range(3):
        s.remove(f"bus {k}")
    want = pg.RayTracer(s, max_depth=2).trace(tx, rx + [0, 3, 0], FC).path_gain().sum(1)
    e["seqs"]["faces"][2] = e["seqs"]["faces"][2][:-1]
    for x in (lt, LiveTracer(s).load(f)):
        np.testing.assert_allclose(x.trace(tx, rx + [0, 3, 0], FC).path_gain().sum(1), want, rtol=1e-9)


def test_live_tracer_from_street_to_roof_and_from_copy_to_copy():
    m = small_site()
    s, tx = m.scene, [0, 2, 40.0]
    P = np.array([[0, 40, 1.5], [40, 0, 1.5], [70, 45, 40.0], [-62, 38, 35.0]])   # over roofs, a path may come from one
    lt, full = LiveTracer(s), pg.RayTracer(s, max_depth=2)
    for rx in (P[:2], P, P[:2], P[2:]):
        a, b = by_route(full.trace(tx, rx, FC)), by_route(lt.trace(tx, rx, FC))
        assert [set(x) for x in a] == [set(y) for y in b]
    roofs = np.flatnonzero(np.abs(lt.tracer.faces.normal[:, 2]) > 0.5)
    p = lt.trace(tx, P, FC)
    by_roof = (np.isin(p.faces, roofs) & (p.interactions == INTER_REFLECTION)).any(-1) & p.valid
    assert by_roof[2:].any() and not by_roof[:2].any()
    other = LiveTracer(m.copy().scene)
    assert other.take_over(lt)
    assert [set(x) for x in by_route(other.trace(tx, P, FC))] == [set(x) for x in by_route(full.trace(tx, P, FC))]
    changed = m.copy()
    changed.set("building", next(iter(changed.things["building"])), height=50.0)
    assert not LiveTracer(changed.scene).take_over(lt) and not LiveTracer(s, max_depth=1).take_over(lt)


def test_live_tracer_asks_another_one_first():
    m = small_site()
    a, b = LiveTracer(m.scene), LiveTracer(m.copy().scene)
    m.scene.add_object(ob.bus("bus", position=[10, 40, 0]))                       # things that move may differ
    tx, P = [0, 2, 40.0], np.array([[0, 40, 1.5], [40, 0, 1.5], [-62, 2, 1.5], [5, 38, 1.5], [70, 0, 1.5]])
    alone = pg.RayTracer(b.scene, max_depth=2)
    b.ask(a)
    a.trace(tx, P[:3], FC, group="phones"), a.trace(tx, P[2:4], FC, group="phones")
    for rx, left in ((P[[3, 0, 0]], 0), (P[[3, 1, 4]], 1), (P[[4, 2]], 1)):          # in another order, twice the same, one that is new
        p, want = b.trace(tx, rx, FC, group="phones"), alone.trace(tx, rx, FC)
        assert b.stats["retraced"] == left
        assert [set(x) for x in by_route(p)] == [set(x) for x in by_route(want)]
        np.testing.assert_allclose(p.path_gain().sum(1), want.path_gain().sum(1), rtol=1e-9)
    b.trace(tx, P[:1], FC, group="map")                                           # what others are asked for has the same group
    assert b.stats["retraced"] == 1
    a.scene.set_material(a.scene.buildings[0].name, "itu-wood")                   # now it is another city
    a.trace(tx, P[:1] + [0, 0.5, 0], FC, group="phones"), b.trace(tx, P[:1] + [0, 0.5, 0], FC, group="phones")
    assert b.stats["retraced"] == 1
    b.ask(None)
    assert b.trace(tx, P[:2], FC, group="phones").n_rx == 2


def test_live_tracer_on_the_backend_of_gpus():
    pytest.importorskip("torch")
    s = pg.city_grid(4, 4)
    s.add_object(ob.bus("bus", position=[20, 3, 0], velocity=[12, 0, 0]))
    rx = np.c_[np.linspace(-120, 120, 12), np.full(12, -6.0), np.full(12, 1.5)]
    a = by_route(LiveTracer(s).trace([0, 2, 6.0], rx, FC))
    with pg.use_backend("torch", device="cpu"):
        b = by_route(LiveTracer(s).trace([0, 2, 6.0], rx, FC))
    for x, y in zip(a, b):
        assert set(x) == set(y)
        for k in x:
            np.testing.assert_allclose(y[k], x[k], rtol=1e-6, atol=1e-6)


def test_live_tracer_remembers(tmp_path):
    m = small_site()
    m.scene.add_object(ob.bus("bus", position=[0, -10, 0], velocity=[8, 0, 0]))
    P = np.c_[np.linspace(-90, 90, 40), np.zeros(40), np.full(40, 1.5)]
    a = LiveTracer(m.scene)
    want = [a.trace([-80, 0, 32], P, FC), a.trace([80, 0, 32], P[:9], FC, group="map")]
    f, g = a.save(tmp_path / "paths.npz"), a.save(tmp_path / "small.npz", small=True)
    assert g.stat().st_size < 0.8 * f.stat().st_size
    for path, tol in ((f, 0), (g, 1e-6)):
        s = m.copy().scene
        s.add_object(ob.bus("bus", position=[0, -10, 0], velocity=[8, 0, 0]))
        b = LiveTracer(s).load(path)
        got = [b.trace([-80, 0, 32], P, FC)]
        assert b.stats["retraced"] == 0                     # known already
        got.append(b.trace([80, 0, 32], P[:9], FC, group="map"))
        for x, y in zip(want, got):
            np.testing.assert_allclose(y.path_gain(), x.path_gain(), rtol=tol)
            np.testing.assert_allclose(y.doppler, x.doppler, rtol=10 * tol, atol=1e-3)
    other = m.copy()
    other.set("building", next(iter(other.things["building"])), height=50.0)
    for t in (LiveTracer(other.scene), LiveTracer(m.scene, max_depth=1)):
        with pytest.raises(ValueError, match="another scene"):
            t.load(f)
    np.savez(tmp_path / "other.npz", x=np.arange(3))
    with pytest.raises(ValueError, match="does not hold"):
        a.load(tmp_path / "other.npz")


def test_live_tracer_follows_edits():
    s = pg.city_grid(4, 4)
    lt = LiveTracer(s, max_depth=1)
    rx = [[60.0, 0, 1.5]]
    assert lt.trace([-60, 0, 10], rx, FC).los()[0]
    s.add_building(pg.Building([[-5, -8], [5, -8], [5, 8], [-5, 8]], 30.0, name="new"))
    assert not lt.trace([-60, 0, 10], rx, FC).los()[0]
    s.remove("new")
    assert lt.trace([-60, 0, 10], rx, FC).los()[0]


# --------------------------------------------------------------------------- feeds
def test_rrc_report_round_trip():
    origin, cells = (41.88, -87.63), {7: "a", 501: "b", 1007: "c"}
    r = Report(5.0, "p", {"a": -87.5, "b": -101.5, "c": -110.5}, (120.0, -45.0), (3.0, 4.0), "b")
    msg = report_to_rrc(r, cells, origin)
    assert len(msg) < 60
    q = report_from_rrc(msg, cells, 5.0, "p", origin)
    assert q.serving == "b" and set(q.levels) == set(r.levels)
    assert max(abs(q.levels[c] - r.levels[c]) for c in cells.values()) <= 0.5
    assert np.hypot(*np.subtract(q.position, r.position)) < 2.0
    np.testing.assert_allclose(q.velocity, r.velocity, atol=0.2)
    assert set(report_from_rrc(msg, {7: "a"}, 0.0).levels) == {"a"}


def test_files_replay_and_inbox(tmp_path):
    items = [Track(1.0, "bus", (0, 0, 0), (5, 0, 0), kind="bus"), Report(0.0, "p", {"a": -80}, (1, 2))]
    back = read_reports(write_reports(items, tmp_path / "day.jsonl"))
    assert [type(x).__name__ for x in back] == ["Report", "Track"] and back[1] == items[0]
    f = Replay(back)
    assert f.start == 0.0 and len(f.poll(0.5)) == 1 and not f.done and len(f.poll(2.0)) == 1 and f.done
    box = Inbox(limit=3)
    port = box.listen()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(b'{"time": 1, "phone": "q", "levels": {"a": -90}}\nnonsense\n{"levels": 3}', ("127.0.0.1", port))
    s.close()
    for _ in range(100):
        if box.dropped >= 2 and box.received:
            break
        time.sleep(0.02)
    box.close()
    assert box.received == 1 and box.dropped == 2 and box.poll()[0].phone == "q"
    assert box.put(*items, items[0], items[0]) == 3 and box.dropped == 3


# --------------------------------------------------------------------------- follower
def fake_cell(rng, n, step=0.0, at=None):
    """Differences of a cell: offset 3 dB, local error with 40 m correlation, noise."""
    xy = rng.uniform(0, 300, (n, 2))
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    r = 3 + np.linalg.cholesky(49 * np.exp(-d / 40) + 1e-6 * np.eye(n)) @ rng.normal(size=n) + rng.normal(0, 2.5, n)
    if at is not None:
        r[at:] += step
    return np.arange(n, dtype=float), xy, r


def test_follower_is_better_than_the_model_and_knows_how_good_it_is():
    rng = np.random.default_rng(2)
    t, xy, r = fake_cell(rng, 500)
    f = Follower()
    f.add(t[:400], xy[:400], r[:400])
    m, sd = f.predict(xy[400:], 400.0)
    e = r[400:] - m
    assert np.sqrt(np.mean(e ** 2)) < 0.75 * np.sqrt(np.mean(r[400:] ** 2))
    assert 0.8 < np.std(e / np.hypot(sd, 2.5)) < 1.25
    far, sd_far = f.predict([[9000.0, 0]], 400.0)
    assert sd_far[0] > 6.9 and abs(far[0] - f.offset()[0]) < 1e-3
    assert f.test() is None


def test_follower_notices_a_weaker_cell():
    t, xy, r = fake_cell(np.random.default_rng(3), 300, step=-12.0, at=250)
    f = Follower()
    f.add(t, xy, r)
    e = f.test()
    assert e.what == "power" and abs(e.change + 12) < 4 and 235 <= e.since <= 262
    f.shift(e.change, e.n)
    assert f.test() is None


def test_follower_calculates_in_small_pieces():
    from propagon.twin.follow import _times, _whiten
    rng = np.random.default_rng(4)
    for n in (1, 47, 48, 49, 200, 397):
        x, b = rng.normal(size=(n, n)), rng.normal(size=(n, 3))
        K = x @ x.T + n * np.eye(n)
        np.testing.assert_allclose(_whiten(K, b), np.linalg.solve(np.linalg.cholesky(K), b), atol=1e-12)
        np.testing.assert_allclose(_times(x, b), x @ b, atol=1e-12)
    assert _times(np.zeros((0, 2)), np.ones((2, 5))).shape == (0, 5)


def test_follower_stays_in_one_thread():
    """Threads of a BLAS library wait for each other, and beside a busy program
    the twin fell behind the network."""
    t, xy, r = fake_cell(np.random.default_rng(5), 600)
    f, D = Follower(), np.ones((90, 80))
    f.add(t[:500], xy[:500], r[:500])
    time.sleep(0.2)                                         # threads of an earlier test come to rest
    every, this = time.process_time(), time.thread_time()
    for k in range(500, 600):
        f.add(t[k:k + 1], xy[k:k + 1], r[k:k + 1])
        f.test(), f.gain(D), f.predict(xy[:90], t[k])
    assert time.process_time() - every < 1.3 * (time.thread_time() - this)


# --------------------------------------------------------------------------- document
def test_site_edits_undo_and_scene():
    m = small_site()
    before = json.dumps(m.to_dict(), sort_keys=True)
    scene, n = m.scene, m.scene.n_triangles
    tower = m.add("building", footprint=[[-5, -5], [5, -5], [5, 5], [-5, 5]], height=40)
    m.apply(dict(op="set", what="building", id=tower, value=dict(height=50, material="itu-glass")),
            dict(op="add", what="object", id="bus", value=dict(kind="bus", position=[20, 0, 0])),
            dict(op="set", what="cell", id="west-1", value=dict(azimuth_deg=10)))
    assert m.scene is scene and scene.n_triangles > n and "bus" in scene.objects
    assert m.cells["west-1"].azimuth_deg == 10
    after = json.dumps(m.to_dict(), sort_keys=True)
    m.undo()
    m.undo()
    assert json.dumps(m.to_dict(), sort_keys=True) == before and scene.n_triangles == n and not scene.objects
    assert m.undo() == []
    m.redo()
    m.redo()
    assert json.dumps(m.to_dict(), sort_keys=True) == after


@pytest.mark.parametrize("op", [
    dict(op="add", what="building", value=dict(footprint=[[0, 0], [10, 10], [10, 0], [0, 10]])),    # crosses itself
    dict(op="add", what="building", value=dict(height=5)),
    dict(op="set", what="cell", id="nobody", value=dict(power_dbm=3)),
    dict(op="set", what="cell", id="west-1", value=dict(power_dbm=float("nan"))),
    dict(op="set", what="cell", id="west-1", value=dict(colour="red")),
    dict(op="add", what="object", value=dict(kind="ship")),
    dict(op="add", what="street", value=dict(line=[[0, 0]])),
    dict(op="add", what="street", value=dict(line=[[0, 0], [50, 0]], lanes=[0, 0])),
    dict(op="explode"), "text"])
def test_bad_edits_change_nothing(op):
    m = small_site()
    before = json.dumps(m.to_dict())
    with pytest.raises(ValueError):
        m.apply(dict(op="set", what="cell", id="west-1", value=dict(power_dbm=20)), op)
    assert json.dumps(m.to_dict()) == before and m.undo() == []


def test_site_file(tmp_path):
    m = small_site()
    m.save(tmp_path / "s.json")
    q = SiteModel.load(tmp_path / "s.json")
    assert q.to_dict() == m.to_dict()
    with pytest.raises(ValueError):
        SiteModel.from_dict({"hello": 1})


def test_streets_of_a_site(tmp_path):
    net = mm.grid_streets(4, 4)
    m = SiteModel.from_scene(pg.city_grid(4, 4), streets=net)
    m.save(tmp_path / "s.json")
    for s in (m.streets, SiteModel.load(tmp_path / "s.json").streets, m.copy().streets):
        assert len(s.streets) == len(net.streets) and sorted(s.degree) == sorted(net.degree)
        assert [x.half_width for x in s.streets] == [x.half_width for x in net.streets]
    for i in list(m.things["street"]):
        m.remove("street", i)
    assert m.streets is None and SiteModel().streets is None
    # an OpenStreetMap file brings its streets along, as far as its buildings reach
    nodes = dict(a=(0, -.003), b=(0, .003), c=(-.0005, -.0005), d=(-.0005, .0005), e=(-.0009, .0005), f=(-.0009, -.0005), g=(.0005, 0), h=(.0009, 0), i=(.0009, .0004))
    text = "".join(f'<node id="{ord(k)}" lat="{41 + y}" lon="{-87 + x}"/>' for k, (y, x) in nodes.items())
    for i, (way, tag) in enumerate([("ab", 'k="highway" v="residential"'), ("cdefc", 'k="building" v="yes"'), ("ghig", 'k="building" v="yes"')]):
        text += f'<way id="{i}">' + "".join(f'<nd ref="{ord(k)}"/>' for k in way) + f"<tag {tag}/></way>"
    (tmp_path / "map.osm").write_text(f'<osm version="0.6">{text}</osm>')
    with pytest.warns(UserWarning, match="no height"):
        m = SiteModel.load(tmp_path / "map.osm")
    (s,) = m.streets.streets
    lo, hi = m.scene.bounds()
    assert len(m.things["building"]) == 2 and np.ptp(s.line[:, 0]) == pytest.approx(hi[0] - lo[0], abs=0.1)


# --------------------------------------------------------------------------- live twin
@pytest.fixture(scope="module")
def followed():
    """A twin that has followed a practice network, whose cells then changed."""
    site = small_site()
    net = PracticeNetwork(site, phones=16, vehicles=4, seed=3)
    tw = LiveTwin(site, net)
    for k in range(40):
        tw.step(2.0 * k)
    quiet = list(tw.events)
    net.change("west-2", on=False)
    net.change("east-1", power_dbm=30.0)
    for k in range(40, 70):
        tw.step(2.0 * k)
    return tw, net, quiet


def test_twin_learns_and_notices(followed):
    tw, net, quiet = followed
    assert quiet == []                                      # nothing changed, nothing said
    found = {(e.kind, e.cell) for e in tw.events}
    assert ("silent", "west-2") in found and ("power", "east-1") in found
    assert not tw.site.things["cell"]["west-2"]["on"]
    assert abs(tw.site.things["cell"]["east-1"]["power_dbm"] - 30) < 5
    P = tw.map(spacing=20).points
    learned, model = tw.predict(P), tw.predict(P, live=False)
    out = ~learned.indoor
    true = net.levels(P[out])
    ok = np.isfinite(true) & np.isfinite(learned.level[:, out])
    rms = [np.sqrt(np.mean((x.level[:, out][ok] - true[ok]) ** 2)) for x in (learned, model)]
    assert rms[0] < 0.85 * rms[1]
    assert 0.8 < tw.accuracy()["within_2sd"] <= 1


def test_what_was_found_gets_more_precise():
    site = small_site()
    net = PracticeNetwork(site, phones=16, seed=4)
    tw = LiveTwin(site, net)
    for k in range(20):
        tw.step(2.0 * k)
    net.change("east-1", azimuth_deg=90.0)                  # by 60 degrees
    said = []
    for k in range(20, 40):
        tw.step(2.0 * k)
        said += [e.change for e in tw.events if not said or e.change != said[-1]]
    assert [(e.kind, e.cell) for e in tw.events] == [("azimuth", "east-1")]  # still one event
    assert tw.revised == len(said) - 1 >= 1
    assert abs(said[-1] - 60) <= 10 < abs(said[0] - 60)
    e = tw.events[0]
    assert e.old == 30 and e.new == tw.site.things["cell"]["east-1"]["azimuth_deg"] == 30 + e.change
    assert f"{e.change:.0f}" in e.text


def test_wrong_first_guess_is_corrected():
    site = small_site()
    net = PracticeNetwork(site, phones=16, seed=3)
    tw = LiveTwin(site, net)
    for k in range(20):
        tw.step(2.0 * k)
    net.change("east-1", azimuth_deg=90.0)
    # the first reports looked as if the cell had become weaker
    guess = tw._correct("east-1", "power", -12.0, np.full(8, -12.0), 8, 26.0, since=38.0)
    tw.events.append(guess)
    assert tw.site.things["cell"]["east-1"]["power_dbm"] == 31
    for k in range(20, 34):
        tw.step(2.0 * k)
    assert [(e.kind, e.cell) for e in tw.events] == [("azimuth", "east-1")] and tw.events[0] is guess
    v = tw.site.things["cell"]["east-1"]
    assert tw.revised >= 1 and v["power_dbm"] == 43 and abs(v["azimuth_deg"] - 90) <= 10


def test_data_sheet_that_was_wrong_from_the_start():
    site = small_site()
    net = PracticeNetwork(site, phones=20, seed=2)
    net.change("west-3", azimuth_deg=150.0)                 # the twin's site says 270
    tw = LiveTwin(site, net)
    for k in range(15):
        tw.step(2.0 * k)
    assert ("azimuth", "west-3") in {(e.kind, e.cell) for e in tw.events}
    assert abs(tw.site.things["cell"]["west-3"]["azimuth_deg"] - 150) <= 15


def test_background_follows_the_antenna():
    from dataclasses import replace
    from propagon.twin.diffuse import Diffuse
    d, c = Diffuse(FC), small_site().cells["west-1"]
    P = np.array([[60.0, 40, 1.5], [-80, 150, 1.5], [-200, -60, 1.5], [-70, 5, 1.5]])
    # against the average of the gain over a wrapped normal distribution of azimuths, one by one
    az = np.arange(-180, 180.0)
    w = np.exp(-0.5 * (az / d.azimuth_spread) ** 2)
    for p, g in zip(P, d.antenna_gain(c, P)):
        v = p - c.position
        far = np.hypot(*v[:2])
        ze = np.deg2rad(np.rad2deg(np.arctan2(far, v[2])) - np.interp(far, d._far, d._higher))
        a = np.arctan2(v[1], v[0]) + np.deg2rad(az)
        u = np.stack([np.sin(ze) * np.cos(a), np.sin(ze) * np.sin(a), np.full(len(a), np.cos(ze))], -1)
        true = np.sum(w * 10 ** (c.antenna_gain_db(u, FC) / 10)) / w.sum()
        assert abs(10 * np.log10(g / true)) < 0.4
    away = d.antenna_gain(replace(c, azimuth_deg=c.azimuth_deg + 180), P[1:2])
    assert away < 0.2 * d.antenna_gain(c, P[1:2])
    assert (np.diff(d.path_gain_db(np.array([0, 0, 25.0]), np.c_[np.arange(20, 200, 20), np.zeros(9), np.full(9, 1.5)])) < 0).all()


def test_twin_answers(followed):
    tw, *_ = followed
    n = tw.site.version
    w = tw.what_if(dict(op="set", what="cell", id="west-1", value=dict(on=False)), spacing=20)
    assert np.nanmin(w.gain_db) < -3 and tw.site.version == n
    p = w.before
    assert p.grid(p.sinr_db).shape == p.shape and np.isnan(p.sinr_db[p.indoor]).all()
    s = p.summary()
    assert 0 <= s["covered"] <= 1 and s["rate_p50"] > 1e6 and abs(sum(s["share"].values()) - 1) < 1e-9
    r = tw.rate(np.array([-30.0, 0, 10, 20, 40]))
    assert r[0] == 0 and (np.diff(r) > 0).all() and 0.4e9 < r[-1] < 0.8e9
    q = tw.simulate(p.points[~p.indoor][::60][:4], n_slots=60)
    assert q.summary()["cell_throughput_mbps"] > 0


def test_map_stays_where_it_is():
    site = small_site()
    tw = LiveTwin(site)
    where = tw.area()
    site.add("object", "bus", kind="bus", position=[400, -300, 0])      # outside of the city
    assert tw.area() == where
    tw.map(spacing=20)
    site.set("object", "bus", position=[380, -300, 0])
    tw.map(spacing=20)
    assert tw.tracer.stats["retraced"] == 0
    # one building with a mast on it: the map shows the street around it
    lone = SiteModel()
    lone.add("building", "house", footprint=[[0, 0], [20, 0], [20, 15], [0, 15]], height=20)
    lone.add("cell", "a", position=[10, 7, 25])
    assert LiveTwin(lone).area() == ((-140.0, 160.0), (-143.0, 157.0))


def test_twin_only_watches_when_told_so():
    site = small_site()
    net = PracticeNetwork(site, phones=16, seed=3)
    tw = LiveTwin(site, net, correct=False)
    net.change("west-2", on=False)
    for k in range(25):
        tw.step(2.0 * k)
    net.change("west-2", on=True)
    for k in range(25, 32):
        tw.step(2.0 * k)
    kinds = [e.kind for e in tw.events if e.cell == "west-2"]
    assert kinds[:2] == ["silent", "back"] and len(kinds) == 2
    assert site.things["cell"]["west-2"]["on"]


def in_buildings(site):
    """The vehicles of a site that touch one of its (rectangular) buildings."""
    out = []
    for n, o in site.things["object"].items():
        (length, width, _), h = mm.DIMENSIONS[o["kind"]], np.radians(o["heading"])
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2 * (length, width)
        c = c @ [[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]] + o["position"][:2]
        out += [n for b in site.scene.buildings if _separation(c, b.footprint) < 0]
    return out


@pytest.mark.parametrize("streets", [True, False])
def test_vehicles_of_the_practice_network_stay_on_the_streets(streets):
    net = mm.grid_streets(4, 4)
    site = SiteModel.from_scene(pg.city_grid(4, 4, seed=1), [Site([-80, 0, 32], 43, None, name="mast")], streets=net if streets else None)
    feed = PracticeNetwork(site, phones=2, vehicles=9, seed=4)
    tw, rng, t, kinds, seen = LiveTwin(site, feed), np.random.default_rng(0), 0.0, set(), set()
    house = dict(op="add", what="building", id="house", value=dict(footprint=[[-8, 60], [8, 60], [8, 100], [-8, 100]], height=9))
    for k in range(160):
        tw.step(t)
        t += rng.choice([0.13, 0.5, 1.9])                   # the twin asks when it likes
        assert not in_buildings(tw.site), t
        things = tw.site.things["object"]
        kinds |= {o["kind"] for o in things.values()}
        seen |= set(things)
        if k == 80:                                         # somebody builds a house in the middle of a street
            assert len(things) == 9
            for s in (tw.site, feed.site):
                s.apply(house)
            tw.step(t + 0.1)                                # (those who were there are gone)
            t += 0.2
    assert len(kinds) >= 3 and len(seen) > 12 and len(tw.site.things["object"]) == 9
    if streets:                                             # and on the lanes of this very network
        P = np.array([x.position[:2] for x in feed.poll(t + 1) if isinstance(x, Track)])
        assert len(P) and np.all(net.ground_labels(P) != 1)


def walk(net, times):
    """Where people and vehicles are at the ``times`` at which the phones report:
    ``{phone: (T, 2)}``, and how far each vehicle's body is from each phone ``(T, P, V)``."""
    where, gap = {}, []
    for t in times:
        now = net.poll(t)
        people = {x.phone: x.position[:2] for x in now if isinstance(x, Report)}
        for n, p in people.items():
            where.setdefault(n, []).append(p)
        P, out = np.array(list(people.values())), []
        for x in now:
            if isinstance(x, Track) and not x.gone and x.time == t:
                h, size = np.radians(x.heading), np.array(mm.DIMENSIONS[x.kind][:2])
                d = (P - x.position[:2]) @ np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
                out.append(np.linalg.norm(np.maximum(np.abs(d) - size / 2, 0), axis=1))
        gap.append(np.array(out).T)
    return {n: np.array(p) for n, p in where.items()}, gap


@pytest.mark.parametrize("site,cars", [("grid", 12), ("grid", 0), ("found", 12), ("dual", 8), ("field", 0)])
def test_people_walk_beside_the_road_and_cross_it_on_crosswalks(site, cars):
    masts = [Site([-80, 0, 32], 43, None, name="mast"), Site([80, 0, 32], 43, None, name="other")]
    if site == "dual":                                      # a junction whose lanes are 12 m apart, with an island in the middle
        ends, both = [(-140, 0), (140, 0), (0, -130), (0, 130)], dict(lane_width=3.25, speed=12.0)
        nodes = [(-140, -6), (0, -6), (140, -6), (140, 6), (0, 6), (-140, 6), ends[2], ends[3]]
        net = mm.StreetNetwork(nodes, [mm.Street(a, b, [nodes[a], nodes[b]], lanes_ba=int(two), **both)
                                       for a, b, two in ((0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0), (6, 1, 1), (1, 4, 1), (4, 7, 1))])
    else:
        net = mm.grid_streets(4, 4) if site == "grid" else None
    scene = pg.city_grid(4, 4, seed=1) if site in ("grid", "found") else pg.Scene()
    feed = PracticeNetwork(SiteModel.from_scene(scene, masts, streets=net), phones=40, vehicles=cars, seed=3, interval=0.5, weakest_dbm=-np.inf)
    streets = net or (feed.traffic.net if cars else None)
    where, gap = walk(feed, np.arange(0, 150, 0.5))
    P = np.array(list(where.values()))                      # (phone, time, 2)
    assert P.shape == (40, 300, 2)
    (x0, x1), (y0, y1) = feed.area
    assert np.all((P >= (x0, y0)) & (P <= (x1, y1))) and np.all(scene.inside(np.c_[P.reshape(-1, 2), np.ones(12000)]) < 0)
    steps = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    assert steps.max() < 0.7 + 1e-9 and np.all(steps.sum(1) > 0.6 * 0.7 * 299)         # they walk, wait a little, and do not jump
    if streets is not None:
        p = P[np.isin(streets.ground_labels(P.reshape(-1, 2)), (2, 4)).reshape(40, 300)]
        assert len(p) > 60 and np.min([_distance(p, z)[0] for z in streets.crosswalks()], axis=0).max() < 0.8
    if cars:                                                # and no vehicle comes near them
        near = np.concatenate([g.ravel() for g in gap])
        assert near.min() > 0.4 and np.sum(near < 4) > 30
        assert np.mean([u.speed > 1 for u in feed.traffic.users]) > 0.4


def test_people_look_for_another_way_when_somebody_builds_a_house():
    net = mm.grid_streets(4, 4)
    feed = PracticeNetwork(SiteModel.from_scene(pg.city_grid(4, 4, seed=1), [Site([-80, 0, 32], 43, None, name="mast")], streets=net),
                           phones=30, vehicles=6, seed=1, interval=0.5, weakest_dbm=-np.inf)
    where, _ = walk(feed, np.arange(0, 20, 0.5))
    a, b = np.array([p[-1] for p in where.values()])[:2]
    zebra = net.crosswalks()[20].mean(0)
    for k, (x, y) in enumerate((a, b, zebra)):              # right where two of them are, and on a crosswalk
        feed.site.add("building", f"new {k}", footprint=[[x - 9, y - 6], [x + 9, y - 6], [x + 9, y + 6], [x - 9, y + 6]], height=9)
    after, gap = walk(feed, np.arange(20, 80, 0.5))
    P = np.array(list(after.values()))
    assert np.all(feed.site.scene.inside(np.c_[P.reshape(-1, 2), np.ones(P[..., 0].size)]) < 0)
    assert np.linalg.norm(np.diff(P, axis=1), axis=-1).max() < 0.7 + 1e-9 and min(g.min(initial=9) for g in gap) > 0.4
    feed.site.add("building", "over all", footprint=[[-400, -400], [400, -400], [400, 400], [-400, 400]], height=9)
    assert len(walk(feed, [80.0, 90.0])[0]) == 30           # nothing is left: they go on as before


def test_practice_traffic_is_the_same_however_often_it_is_asked():
    def tracks(times):
        net, out, left = PracticeNetwork(small_site(), phones=20, vehicles=6, seed=5), {}, set()
        for t in times:
            for x in net.poll(t):
                if isinstance(x, Report):
                    out[x.time, x.phone] = x.position
                elif x.gone:
                    left.add(x.name)
                else:
                    out[x.time, x.name] = (x.position, x.heading)
        return out, left
    (a, left), (b, also) = tracks(np.arange(0, 40.1, 0.5)), tracks([0.0, 0.31, 7.77, 8.0, 21.3, 40.0])
    whole = {k for k in b if abs(k[0] * 2 - round(k[0] * 2)) < 1e-6}
    assert whole == set(a) and all(a[k] == b[k] for k in whole)      # every half second, also between two questions
    assert left == also and len(left) > 2
    last = [max(t for t, _ in tracks([0.0, x])[0]) for x in (3.27, 3.99)]
    assert last == pytest.approx([3.2, 3.9])


def test_a_vehicle_waits_in_front_of_a_wall():
    m = SiteModel()
    m.add("building", footprint=[[30, -10], [50, -10], [50, 10], [30, 10]], height=9)
    v = (10.0, 0.0, 0.0)
    tw = LiveTwin(m, Replay([Track(0.0, "car", (0, 0, 0), v), Track(0.0, "beside", (0, 14, 0), v), Track(0.0, "drone", (0, 0, 20), v, kind="drone"),
                             Track(0.0, "lost", (40, 0, 0), v), Track(6.0, "car", (0, 0, 0), v)]))
    tw.step(0.0)
    x = lambda n: tw.site.things["object"][n]["position"][0]     # noqa: E731
    tw.step(2.0)
    assert x("car") == pytest.approx(20)
    tw.step(5.0)
    length = tw._size("car")[0]
    assert x("car") == pytest.approx(30 - 0.3 - length / 2) and not any(m.scene.objects["car"].velocity)
    assert [x(n) for n in ("beside", "drone", "lost")] == pytest.approx([50, 50, 90])        # the map or its position is wrong: it goes on
    tw.step(9.5)                                            # a late track: the car went on from there, but not through the wall
    assert x("car") == pytest.approx(30 - 0.3 - length / 2)


def test_vehicles_come_go_and_coast():
    m = small_site()
    tw = LiveTwin(m, Replay([Track(0.0, "bus", (0, 0, 0), (10, 0, 0), kind="bus"), Track(8.0, "bus", gone=True)]))
    tw.step(0.0)
    tw.step(2.0)
    assert m.scene.objects["bus"].position[0] == pytest.approx(20)
    tw.step(8.0)
    assert not m.scene.objects and m.undo() == []
