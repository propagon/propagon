"""v1.7: track generators and segments, channel post-processing, layouts and KML."""
import numpy as np
import pytest

import propagon as pg


def test_track_generators_and_motion():
    c = pg.Track.circular(radius=10, spacing=0.05)
    assert c.closed and abs(c.length - 2 * np.pi * 10) < 0.01
    assert abs(c.orientations[0, 0] - 90) < 1          # moving north at the start
    s = pg.Track.street(length=400, rng=1)
    assert s.length >= 400 and s.n_snapshots > 3000
    t = pg.Track.linear([0, 0, 1.5], distance=100, spacing=1)
    t.set_movement_profile([0, 10, 20, 30], [0, 50, 50, 100])
    assert np.allclose(t.at_times([5, 12, 25]).positions[:, 0], [25, 50, 75])
    t.set_speed(5.0)
    assert abs(t.times[-1] - 20) < 1e-9
    r = pg.Track.linear([0, 0, 0], distance=10, spacing=0.5)
    r.positions[:, 2] = np.linspace(0, 10, r.n_snapshots)   # climbing at 45 deg
    r.calc_orientation(roll=5)
    assert np.allclose(r.orientations[:, 1], -45) and np.allclose(r.orientations[:, 2], 5)
    assert t.copy().checksum() == t.checksum()


def test_track_segments():
    t = pg.Track.linear([0, 0, 1.5], distance=200, spacing=1)
    t.set_scenario(["UMa", ("UMi", "LOS")], rng=2)
    assert len(t.segments) >= 4
    assert all(a["scenario"] != b["scenario"] for a, b in zip(t.segments, t.segments[1:]))
    n = len(t.segments)
    t.split_segments(min_length=10, max_length=20, mean_length=15, std_length=2, rng=1)
    assert len(t.segments) > n
    sub = t.get_subtrack(1)
    assert sub.segments[0]["index"] == 0
    u = pg.Track.linear([0, 0, 1.5], distance=100, spacing=1).add_segment(50, "UMi")
    u.correct_overlap(0.5)
    assert u.segments[1]["index"] < 50


def test_segment_scenarios_in_simulation():
    tr = pg.Track.linear([50, 0, 1.5], heading=90, distance=120, spacing=0.5)
    tr.add_segment(80, "UMi", "LOS").add_segment(160, "UMa", "NLOS")
    ch = pg.Simulation("UMa", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 25]), pg.Receiver(track=tr))
    assert [d["scenario"] for d in ch.segments] == ["UMa", "UMi", "UMa"]
    assert ch.segments[1]["state"] == "LOS" and ch.segments[2]["state"] == "NLOS"
    assert np.isfinite(ch.coeff).all() and ch.coeff.shape[0] == tr.n_snapshots


def test_scenarios_named_on_a_track_keep_their_tables():
    from propagon.scenarios import SCENARIOS, get_scenario

    def named(own, name, **kw):
        tr = pg.Track.linear([20, 5, 1.5], heading=20, distance=30, spacing=1).add_segment([34, 10, 1.5], name)
        sim = pg.Simulation(own, fc=3.5e9, seed=3, **kw)
        ch = sim.run(pg.Transmitter([0, 0, 6]), pg.Receiver(track=tr))
        assert np.isfinite(ch.coeff).all() and ch.coeff.shape[0] == tr.n_snapshots
        return sim._scenario_sims[name].scenario
    names = [n for n in SCENARIOS if not n.startswith("NTN")]
    for own in names:                                                 # no scenario needs a 3GPP release of the other
        assert named(own, "WINNER-C2").release == get_scenario("WINNER-C2").release == 2
    for n in names:                                                   # and each keeps the tables of its own report
        assert named("WINNER-C2", n).release == named("UMa", n).release == get_scenario(n).release, n
    assert named("mmMAGIC-UMi", "UMa").release == 19
    assert named("UMa", "UMi", release=18).release == named("WINNER-C2", "UMi", release=18).release == 18
    assert named(get_scenario("UMa", 18), "UMi").release == 18        # the release chosen with the object
    assert get_scenario("M.2412-UMa_B", 19).release == 18
    with pytest.raises(ValueError, match="release must be"):
        get_scenario("WINNER-C2", 17)


def test_one_scenario_on_a_track():
    t = pg.Track.linear([120, 40, 1.5], heading=40, distance=60, spacing=0.5).set_scenario("WINNER-C2", rng=1)
    assert {d["scenario"] for d in t.segments} == {"WINNER-C2"}
    ch = pg.Simulation("WINNER-C2", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 25]), pg.Receiver(track=t))
    assert {d["scenario"] for d in ch.segments} == {"WINNER-C2"} and np.isfinite(ch.coeff).all()


def test_channel_tools(tmp_path):
    tr = pg.Track.linear([100, 0, 1.5], heading=90, distance=5, spacing=0.005)
    rx = pg.Receiver(track=tr, array=pg.AntennaArray(1, 2, "V", "omni"))
    tx = pg.Transmitter([0, 0, 25], array=pg.AntennaArray(1, 2, "X", "3gpp"))
    ch = pg.Simulation("UMa", fc=3.5e9, seed=1).run(tx, rx)
    sub = ch.split_snapshots([slice(0, None, 4)])[0]
    d = np.arange(0, 4.9, 0.005)
    for m in ("linear", "cubic"):
        it = sub.interpolate(positions=d, method=m)
        ref = ch.coeff[: d.size]
        assert np.linalg.norm(it.coeff - ref) / np.linalg.norm(ref) < 0.01
    q = ch.quantize_delays(400e6, max_taps=60)
    H1 = ch.frequency_response(20e6, 32, snapshots=[0])
    H2 = q.frequency_response(20e6, 32, snapshots=[0])
    assert np.linalg.norm(H1 - H2) / np.linalg.norm(H1) < 0.1
    k = q.delays[0] * 400e6
    assert np.allclose(k, np.round(k), atol=1e-6)
    a, b = ch.split_tx([[0, 1], [2, 3]])
    assert a.coeff.shape[2] == 2 and np.allclose(b.coeff, ch.coeff[:, :, 2:])
    j = pg.combine_channels([a, b], axis="tx")
    assert j.coeff.shape[2] == 4 and j.n_paths == 2 * ch.n_paths
    sw = ch.swap_tx_rx()
    assert sw.coeff.shape[1:3] == (4, 2) and np.allclose(sw.path_info["aoa"], ch.path_info["aod"])
    f = tmp_path / "c.npz"
    ch.save(f)
    back = pg.Channel.load(f, snapshots=slice(0, 3))
    assert np.allclose(back.coeff, ch.coeff[:3]) and back.version == pg.__version__
    assert ch.frequency_response(20e6, carriers=[-0.5, 0, 0.25]).shape[1] == 3


def test_layout_pairing_power_map_kml(tmp_path):
    lay = pg.Layout.generate("hexagonal", n_sites=7, isd=300,
                             array=pg.AntennaArray(1, 1, "V", "3gpp"), downtilt=8)
    assert lay.n_tx == 21
    lay.randomize_rx(5, track_length=10, rng=1)
    lay.set_pairing("power", threshold_db=6, max_links=2)
    assert np.all(lay.pairing.sum(1) >= 1) and np.all(lay.pairing.sum(1) <= 2)
    chs = lay.get_channels(seed=1)
    assert len(chs) == lay.n_links
    pm = lay.power_map(np.linspace(-300, 300, 5), np.linspace(-300, 300, 4))
    assert pm.shape == (21, 4, 5) and np.isfinite(pm).all()
    lay.rx[0].track.add_segment(50, "UMi", "LOS")
    f = tmp_path / "l.kml"
    lay.to_kml(f)
    back = pg.Layout.from_kml(f)
    assert back.n_tx == 21 and back.n_rx == 5 and back.fc == lay.fc
    assert np.allclose(back.tx[3].position, lay.tx[3].position, atol=1e-3)
    assert np.allclose(back.rx[0].track.positions[0], lay.rx[0].track.positions[0], atol=1e-3)
    assert back.rx[0].track.segments[1] == dict(index=50, scenario="UMi", state="LOS")
    assert pg.Layout.generate("indoor").n_tx == 12
    with pytest.raises(ValueError):
        pg.Layout.generate("triangle")


def test_wgs84_round_trip():
    from propagon.network import enu_to_geodetic, geodetic_to_enu
    ref = (41.8685, -87.6244, 180.0)
    p = np.array([[1200.0, -800.0, 35.0], [-50.0, 20.0, 0.0]])
    lat, lon, h = enu_to_geodetic(p, ref)
    assert np.allclose(geodetic_to_enu(lat, lon, h, ref), p, atol=1e-4)


def test_random_walk_track():
    tr = pg.Track.random_walk(start=(0, 0, 1.5), duration=120, speed=1.4, leg_time=10,
                              area=((-30, 30), (-30, 30)), spacing=0.1, rng=1)
    assert tr.times[0] == 0 and abs(tr.times[-1] - 120) < 1e-6
    assert np.all(np.diff(tr.times) > 0)
    xy = tr.positions[:, :2]
    assert xy.min() >= -30 - 1e-9 and xy.max() <= 30 + 1e-9          # reflected at the edges
    assert np.allclose(tr.positions[:, 2], 1.5)
    step = np.linalg.norm(np.diff(tr.positions, axis=0), axis=1)
    assert step.max() <= 0.1 + 1e-9
    # the same seed gives the same walk; another seed a different one
    again = pg.Track.random_walk(start=(0, 0, 1.5), duration=120, area=((-30, 30), (-30, 30)), rng=1)
    assert np.allclose(again.positions, tr.positions)
    other = pg.Track.random_walk(start=(0, 0, 1.5), duration=120, area=((-30, 30), (-30, 30)), rng=2)
    assert not np.allclose(other.positions[-1], tr.positions[-1])
    # max_turn=0 walks in a straight line
    line = pg.Track.random_walk(duration=30, max_turn=0, rng=3)
    d = line.positions[-1] - line.positions[0]
    assert abs(np.linalg.norm(d) - 1.4 * 30) < 1e-6
    # speed ranges and heading
    v = pg.Track.random_walk(duration=60, speed=(1.0, 2.0), leg_time=5, rng=4)
    sp = np.diff(v.distances) / np.diff(v.times)
    assert sp.min() >= 1.0 - 1e-9 and sp.max() <= 2.0 + 1e-9 and np.ptp(sp) > 0.1
    with pytest.raises(ValueError):
        pg.Track.random_walk(start=(50, 0, 1.5), area=((-30, 30), (-30, 30)))


def test_random_waypoint_track():
    tr = pg.Track.random_waypoint(area=((-50, 50), (0, 80)), n_waypoints=4, speed=1.5,
                                  pause=5.0, start=(0, 10, 1.5), rng=2)
    wps = tr.par["waypoints"]
    assert wps.shape == (4, 3)
    for w in wps:                                        # every waypoint is visited
        assert np.min(np.linalg.norm(tr.positions - w, axis=1)) < 1e-9
    assert np.all(np.diff(tr.times) > 0)
    moving = tr.length / 1.5
    assert abs(tr.times[-1] - (moving + 4 * 5.0)) < 1e-6   # walking time plus four pauses
    ch = pg.Simulation("UMi", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 10]), pg.Receiver(tr))
    assert ch.shape[0] == tr.n_snapshots and np.all(np.isfinite(ch.coeff))
