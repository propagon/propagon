"""Co-simulation: messages, channels, a network that another simulator leads."""
import math
import os
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from propagon import AntennaArray, RayTracer, Receiver, Scene, Simulation, Track, Transmitter
from propagon.cosim import (Client, CoSimulation, FunctionChannel, LiveCells, LiveNetwork, ProtocolError,
                            RayTracedCells, RayTracedChannel, StatisticalChannel, response, wire)
from propagon.geometry import SPEED_OF_LIGHT
from propagon.stack import DriveTest, EventClock, Outside, ProtocolBench
from propagon.stack.ip import ECT1, udp_packet
from propagon.system import Handover, Network, Path

FC = 3.5e9


def link(a, pa, b, pb):
    x = np.zeros(1, wire.LINK)
    x[0] = ((a, b), (tuple(pa), tuple(pb)))
    return x


def street():
    s = Scene()
    s.add_building([(10, 10), (60, 10), (60, 30), (10, 30)], 20.0)
    s.add_building([(10, -30), (60, -30), (60, -10), (10, -10)], 15.0)
    return s


def packets(n, size=400, start=0.001, step=0.0037, user=0):
    return [(start + i * step, udp_packet(0x0A000001, 1000, 0x0A000002 + user, 2000, bytes(size), ident=i))
            for i in range(n)]


# -- channels ---------------------------------------------------------------------------

@pytest.mark.parametrize("scenario, height, options", [
    ("UMa", 25.0, {}), ("UMi", 10.0, {"ground_reflection": "medium-dry-ground"}), ("InH-Office", 3.0, {})])
def test_rays_of_a_scenario_are_those_of_the_simulation(scenario, height, options):
    tx, rx = AntennaArray(4, 2, "X", "3gpp"), AntennaArray(1, 2, "VH", "omni")
    a, way = np.array([0, 0, height]), np.array([[20.0, 15.0, 1.5], [20.3, 15.1, 1.5], [21.0, 16.0, 1.5]])
    f, states = FC + np.linspace(-50e6, 50e6, 5), set()
    for seed in range(5):
        cosim = Client(exchange=CoSimulation(StatisticalChannel(scenario, FC, seed, segment=1e9, **options)).answer)
        c = Simulation(scenario, fc=FC, seed=seed, **options).run(
            Transmitter(a, tx, orientation=(30.0, 8.0, 0.0), name="node 1"),
            Receiver(Track(way, orientations=(110.0, 0, 0)), rx, name="node 2"), segment_length=None)
        states.add(c.state)
        for i, p in enumerate(way):
            h = response(cosim.rays(1, a, 2, p), tx, rx, FC, f, (30.0, 8.0, 0.0), (110.0, 0, 0))
            ref = np.einsum("usp,fp->fus", c.coeff[i], np.exp(-2j * np.pi * (f[:, None] - FC) * c.delays[i]))
            assert np.abs(h - ref).max() < 1e-6 * np.abs(ref).max()
            back = response(cosim.rays(2, p, 1, a), rx, tx, FC, f, (110.0, 0, 0), (30.0, 8.0, 0.0))
            assert np.allclose(back, np.swapaxes(h, 1, 2), rtol=1e-9)          # a link is the same both ways
            assert cosim.gains([(1, a, 2, p)])[0, 0] == pytest.approx(-c.loss_db[i])
    assert states == {"LOS", "NLOS"}


def test_new_clusters_replace_the_old_ones():
    ch = StatisticalChannel("UMi", FC, seed=1, segment=10.0, overlap=5.0)
    x = np.arange(20.0, 60.0, 0.5)
    p = np.array([(np.abs(ch.rays(0, FC, link(1, (0, 0, 10.0), 2, (d, 0, 1.5))[0])["a"]) ** 2).sum() for d in x])
    n = np.array([len(ch.rays(0, FC, link(1, (0, 0, 10.0), 2, (d, 0, 1.5))[0])) for d in x])
    g = 10 ** (ch.gains(0, FC, link(1, (0, 0, 10.0), 2, (x[-1], 0, 1.5)))[0, 0] / 10)
    assert 0.2 < p[-1] / (2 * g) < 5                                     # two polarizations
    assert n.max() > 1.5 * n.min()                                       # both sets of clusters during the change


def test_a_node_that_rises_above_the_base_station_keeps_its_channel():
    ch = StatisticalChannel("UMa", FC, seed=3)
    z = np.arange(24.0, 26.01, 0.1)
    a = [ch.rays(0, FC, link(7, (0, 0, 25.0), 2, (80, 0, h))[0]) for h in z]
    assert all(np.array_equal(x["cluster"], a[0]["cluster"]) for x in a)
    p = np.array([(np.abs(x["a"]) ** 2).sum() for x in a])
    assert np.abs(np.diff(10 * np.log10(p))).max() < 0.5
    fresh = StatisticalChannel("UMa", FC, seed=3).rays(0, FC, link(7, (0, 0, 25.0), 2, (80, 0, z[-1]))[0])
    assert abs(10 * np.log10((np.abs(fresh["a"]) ** 2).sum() / p[-1])) > 0.5       # the ends would have changed roles


def test_ray_traced_channel():
    tracer, tx, rx = RayTracer(street(), max_depth=2), AntennaArray(2, 2, "X", "3gpp"), AntennaArray.omni("VH")
    ch = Client(exchange=CoSimulation(RayTracedChannel(tracer, FC)).answer)
    a, b = (0.0, 0.0, 10.0), [(50.0, 3.0, 1.5), (70.0, 40.0, 1.5), (30.0, -2.0, 1.5)]
    paths = tracer.trace(a, np.array(b), FC)
    f = FC + np.array([-40e6, 0.0, 25e6])
    for i, p in enumerate(b):
        c = paths.to_channel(tx, rx, (20.0, 5.0, 0.0), rx_index=i)[0]
        ref = np.einsum("usp,fp->fus", c.coeff[0], np.exp(-2j * np.pi * (f[:, None] - FC) * c.delays[0]))
        assert np.allclose(response(ch.rays(0, a, 1, p), tx, rx, FC, f, (20.0, 5.0, 0.0)), ref, rtol=1e-9, atol=1e-18)
    g = ch.gains([(0, a, i + 1, p) for i, p in enumerate(b)])
    v = np.where(paths.valid, np.abs(paths.a[..., 0, 0]) ** 2, 0).sum(1)
    assert np.allclose(g[:, 0], 10 * np.log10(v)) and np.allclose(g[:, 1], np.where(paths.valid, paths.delay, 1).min(1))


def test_free_space_and_a_wall_without_a_way():
    s = Scene()
    ch = RayTracedChannel(RayTracer(s, ground=False), FC)
    d = np.array([1.0, 10.0, 333.0])
    g = ch.gains(0, FC, np.concatenate([link(0, (0, 0, 5.0), i + 1, (x, 0, 5.0)) for i, x in enumerate(d)]))
    assert np.allclose(g[:, 0], -20 * np.log10(4 * np.pi * d * FC / SPEED_OF_LIGHT), atol=1e-6)
    assert np.allclose(g[:, 1], d / SPEED_OF_LIGHT)
    s = Scene()
    s.add_building([(-5, -5), (5, -5), (5, 5), (-5, 5)], 20.0)
    ch = RayTracedChannel(RayTracer(s, ground=False, diffraction=False), FC)
    assert ch.gains(0, FC, link(0, (0, 0, 2.0), 1, (50.0, 0, 2.0)))[0, 0] == -math.inf
    assert len(ch.rays(0, FC, link(0, (0, 0, 2.0), 1, (50.0, 0, 2.0))[0])) == 0


def test_function_channel_and_errors():
    ch = Client(exchange=CoSimulation(FunctionChannel(lambda a, b, t, f: -40.0 - t, fc=1e9)).answer)
    assert ch.fc == 1e9 and ch.has_channel and not ch.has_network
    assert np.allclose(ch.gains([(0, (0, 0, 0), 1, (300.0, 0, 0))], time=2.0), [[-42.0, 300 / SPEED_OF_LIGHT]])
    with pytest.raises(ProtocolError, match="path gains only"):
        ch.rays(0, (0, 0, 0), 1, (1, 0, 0))
    with pytest.raises(ProtocolError, match="no network"):
        ch.advance(1.0)
    with pytest.raises(ValueError, match="channel, a network or both"):
        CoSimulation()


# -- the network ------------------------------------------------------------------------

def bench(**kw):
    return ProtocolBench(**{"duration": 0.6, "n_users": 2, "seed": 3, "bler": 0.2, **kw})


def native(radio, sends):
    out = []
    net = Outside(radio, {"data": 9, "voice": 1}, lambda u, d, p, t, delay: out.append((u, d, p, t, delay)))
    for t, u, d, flow, p in sends:
        net.advance(t)
        net.send(u, d, p, flow)
    net.advance(radio.duration)
    return out, net.finish()


def lead(client, sends, end, where=lambda t: None):
    """A small event simulator that leads: it sends its packets, moves its
    phones and exchanges when the protocol asks for it."""
    out, wait, due, i = [], {}, 0.0, 0
    while True:
        t = min(due, sends[i][0] if i < len(sends) else math.inf, end)
        if t >= due or t == end:
            due, events = client.advance(t, where(t))
            assert all(e.time <= t + 1e-12 for e in events)
            out += [(e.user, e.direction, wait.pop(e.number), e.time, e.delay) for e in events if e.what != "dropped"]
            if t == end:
                return out
        while i < len(sends) and sends[i][0] <= t:
            at, u, d, flow, p = sends[i]
            wait[client.send(u, d, p, at, flow)] = p
            due = client.due(at, due)
            i += 1


def test_step_by_step_equals_one_run():
    sends = sorted([(t, 0, "DL", "data", p) for t, p in packets(60, 900)]
                   + [(t + 0.0004, 1, "UL", "voice", p) for t, p in packets(80, 60, step=0.005, user=1)])
    ref, r = native(bench(), sends)
    cosim = CoSimulation(network=bench(), flows={"data": 9, "voice": 1})
    got = lead(Client(exchange=cosim.answer), sends, 0.6)
    assert len(ref) == 140 and got == ref                                # the same packets at the same times
    out = cosim.result()
    assert out.network.duration == r.duration and out.time == 0.6
    assert out.asked["steps"] < 1200                                     # nothing to do, nothing to exchange
    assert [(x["time"], x["delay"], x["phone"], x["size"]) for x in out.packets] == [
        (t, delay, u, len(p)) for u, _, p, t, delay in ref]
    voice = out.flows()["voice"]["UL"]
    ms = [1e3 * delay for u, _, _, _, delay in ref if u == 1]
    assert out.flows()["data"].keys() == {"DL"} and (voice["arrived"], voice["dropped"]) == (80, 0)
    assert voice["max_ms"] == max(ms) and voice["mean_ms"] == pytest.approx(np.mean(ms))
    assert voice["mbits"] == pytest.approx(80 * 88 * 8e-6 / 0.6)


@pytest.mark.parametrize("kind", ["EventClock", "SimPy"])
def test_an_event_simulator_in_python(kind):
    """The phones answer every packet at once; the same as when it is known
    before what they send."""
    clock = EventClock() if kind == "EventClock" else pytest.importorskip("simpy").Environment()
    net = LiveNetwork(Client(exchange=CoSimulation(network=bench()).answer), clock)
    sent, got = [], []

    def send(user, direction, ident, answer):
        a, b = (1, 2 + user) if direction == "DL" else (2 + user, 1)
        p = udp_packet(a, 7, b, 7, bytes(200), ident=ident)
        sent.append((clock.now, user, direction, "data", p))

        def then(e):
            assert e.what == "arrived" and abs(clock.now - e.time) < 1e-12
            got.append((user, direction, p, e.time, e.delay))
            if answer:
                send(user, "UL", ident + 1000, False)
        assert net.send(user, direction, p, then) == len(sent)

    if kind == "SimPy":
        def server():
            for i in range(80):
                yield clock.timeout(0.0061)
                send(i % 2, "DL", i, True)
        clock.process(server())
        clock.run(0.6)
    else:
        for i in range(80):
            clock.at(0.0061 * (i + 1), lambda i=i: send(i % 2, "DL", i, True))
        clock.run(0.6)
    ref, _ = native(bench(), sent)
    assert len(got) == 160 and [x[:3] for x in got] == [x[:3] for x in ref]
    assert np.allclose([x[3:] for x in got], [x[3:] for x in ref], rtol=0, atol=1e-12)


def test_over_a_socket_and_as_a_program(tmp_path):
    sends = [(t, 0, "DL", "data", p) for t, p in packets(20)]
    ref, _ = native(bench(), sends)
    cosim, at, got = CoSimulation(network=bench(), flows={"data": 9, "voice": 1}), [], []
    ready = threading.Event()
    server = threading.Thread(target=lambda: got.append(cosim.serve(ready=lambda a: (at.append(a), ready.set()))))
    server.start()
    assert ready.wait(10)
    with Client(at[0], name="test") as client:
        assert (client.slot, client.n_users, client.n_cells, client.flows) == (0.0005, 2, 1, ["data", "voice"])
        assert lead(client, sends, 0.6) == ref
    server.join(10)
    assert got[0].program == "test" and got[0].seconds["propagon"] <= got[0].seconds["all"]
    program = tmp_path / "other.py"
    program.write_text(textwrap.dedent("""
        from propagon.cosim import Client
        with Client() as c:
            print(c.gains([(0, (0, 0, 0), 1, (1, 0, 0))])[0, 0])
        """))
    r = CoSimulation(FunctionChannel(lambda *_: -7.5)).run([sys.executable, program])
    assert r.output.strip() == "-7.5" and r.returncode == 0 and r.asked == {"gains": 1}


ENDLESS = """
from propagon.cosim import Client
c = Client()
while True:
    c.gains([(0, (0, 0, 0), 1, (1, 0, 0))])
"""

HALF = """
import os, socket, time
host, port = os.environ["PROPAGON_COSIM"].split(":")
s = socket.create_connection((host, int(port)))
s.sendall(bytes([100, 0, 0, 0]) + b"half a message")
time.sleep(60)
"""


@pytest.mark.parametrize("code, error, match, timeout", [
    ("import sys; print('no'); sys.exit(3)", RuntimeError, "code 3", 60),
    ("print('hello')", RuntimeError, "without asking", 60),
    ("import time; time.sleep(60)", TimeoutError, "stopped after", 2),
    (f"import subprocess, sys; subprocess.run([sys.executable, '-c', {ENDLESS!r}])", TimeoutError, "stopped after", 8),
    (HALF, TimeoutError, "stopped after", 2),
    ("from propagon.cosim import Client; Client().rays(0, (0, 0, 0), 1, (1, 0, 0))", ValueError, "no rays", 60),
    ("from propagon.cosim import Client; Client().close(); Client()", RuntimeError, "code 1", 60)])
def test_what_can_go_wrong(code, error, match, timeout):
    start = time.perf_counter()
    with pytest.raises(error, match=match):
        CoSimulation(FunctionChannel(lambda *_: 0.0)).run([sys.executable, "-c", code], timeout=timeout)
    assert time.perf_counter() - start < 30 + timeout


@pytest.mark.parametrize("timeout, error, match", [(2, TimeoutError, "stopped after"), (None, OSError, "wrong argument")])
def test_a_connection_that_the_time_limit_cuts(monkeypatch, timeout, error, match):
    def work(_, sock):                                                  # Windows, in the middle of an answer
        while sock.recv(4096):
            pass
        raise OSError(22, "a wrong argument")
    monkeypatch.setattr(CoSimulation, "_work", work)
    code = HALF if timeout else HALF.replace("time.sleep(60)", "")
    with pytest.raises(error, match=match):
        CoSimulation(FunctionChannel(lambda *_: 0.0)).run([sys.executable, "-c", code], timeout=timeout)


def test_a_partner_that_goes_away_while_propagon_works():
    code = "import os, struct; from propagon.cosim import Client, wire; c = Client(); " \
           "c._stream.write(wire.Kind.GAINS, c._links(0.0, 0.0, [(0, (0, 0, 0), 1, (1, 0, 0))])); os._exit(4)"
    cosim = CoSimulation(FunctionChannel(lambda *_: time.sleep(0.5) or 0.0))
    with pytest.raises(RuntimeError, match="code 4"):
        cosim.run([sys.executable, "-c", code], timeout=60)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="Windows has no groups of processes")
def test_a_program_that_has_just_ended_needs_no_stop(monkeypatch):
    def refuse(*_):                                                     # as macOS does when all of a group have ended
        raise PermissionError
    monkeypatch.setattr(os, "killpg", refuse)
    CoSimulation._stop(SimpleNamespace(pid=4321, poll=lambda: 0))
    with pytest.raises(PermissionError):
        CoSimulation._stop(SimpleNamespace(pid=4321, poll=lambda: None))


def test_marks_lost_and_dropped_packets():
    cosim = CoSimulation(network=bench(bler=1.0, retx_gain=1.0), patience=0.1,
                         flows={"voice": 1})                             # a bearer that does not repeat
    c = Client(exchange=cosim.answer)
    k = c.send(0, "DL", packets(1)[0][1], 0.001)
    _, events = c.advance(0.05)
    assert events == []
    c.advance(0.4)
    _, events = c.advance(0.6)                                          # looked at after 1 s only
    assert events == [] and cosim._network._way[0][0]
    cosim = CoSimulation(network=bench(duration=2.0, bler=1.0, retx_gain=1.0), patience=0.1, flows={"voice": 1})
    c = Client(exchange=cosim.answer)
    k = c.send(0, "DL", packets(1)[0][1], 0.001)
    _, events = c.advance(1.0)
    assert [(e.number, e.what) for e in events] == [(k, "dropped")] and not cosim._network._way[0][0]
    assert cosim.result().flows() == {"voice": {"DL": {"arrived": 0, "dropped": 1}}}
    from propagon.stack import QueueConfig, bearer_for
    from dataclasses import replace
    l4s = bearer_for(9)
    l4s = replace(l4s, pdcp=replace(l4s.pdcp, queue=QueueConfig(aqm="l4s")))
    cosim = CoSimulation(network=bench(rbgs=1, dl_bits=2000.0), flows={"data": l4s})
    c = Client(exchange=cosim.answer)
    for i in range(60):
        c.send(0, "DL", udp_packet(1, 2, 3, 4, bytes(1000), ident=i, ecn=ECT1), 0.001)
    _, events = c.advance(0.6)
    assert {"marked", "arrived"} >= {e.what for e in events} and "marked" in {e.what for e in events}


# -- cells for phones that move --------------------------------------------------------

def test_live_cells_are_a_drive_test():
    net = Network.hexagonal(500.0, n_rings=1, scenario="UMa")
    kw = dict(net=net, n_users=1, duration=4.0, seed=2, radio={"fading": None, "tracked": net.n_cells},
              measurement=Handover(meas_error_db=0.0))
    way = Path(net.positions[0, :2] + np.array([[0.3], [0.8]]) * (net.positions[3, :2] - net.positions[0, :2]))
    ref, live = DriveTest(mobility=way, speed_kmh=250.0, **kw), LiveCells(**kw, step=0.0)
    sends = [(t, 0, "DL", "data", p) for t, p in packets(190, 100, step=0.02)]
    a, r = native(ref, sends)
    cosim = CoSimulation(network=live, flows={"data": 9, "voice": 1})
    client = Client(exchange=cosim.answer)
    assert client.wants_positions and client.n_cells == net.n_cells
    b = lead(client, sends, 4.0, lambda t: {0: (*ref.ways[0].xy[min(int(t / 0.01 + 1e-6), 399)], 1.5)})
    x, y = r.serving[0], cosim.result().network.serving[0]
    # a drive test looks at the propagation every metre, live cells every 10 ms
    assert np.abs(ref.ways[0].level - live.ways[0].level[:, ref.ways[0].cells]).max() < 0.6
    assert np.allclose(ref.ways[0].xy, live.ways[0].xy)
    assert (x == y).mean() > 0.95 and len(np.unique(y[y >= 0])) >= 2
    assert abs(len(a) - len(b)) < 5 and len(b) > 180


def test_fading_follows_the_place():
    live = LiveCells(net=Network.hexagonal(500.0, n_rings=1, scenario="UMa"), n_users=2, duration=2.0, seed=1)
    c, speed = Client(exchange=CoSimulation(network=live).answer), 20.0
    c.send(0, "UL", packets(1)[0][1], 0.0)
    for k in range(200):
        c.advance(k * 0.01, {0: (100 + speed * k * 0.01, 50, 1.5), 1: (80.0, 80.0, 1.5)})
    w, still = live.ways
    s = int(np.argmax(w.mean_dbm[0]))
    fade = w.power[:, :, s] / 10 ** (w.mean_dbm[:, s] / 10)
    assert 0.5 < fade.mean() < 1.6 and fade.std() > 0.1
    assert np.ptp(still.power[:, :, s], axis=1).max() == 0               # it stands still
    x = c.state()
    assert x["cell"][0] >= 0 and x["rsrp_dbm"][0] == pytest.approx(live.level(0, x["cell"][0]))
    assert x["cell"][1] == -1 and np.isnan(x["sinr_db"][1])              # nothing to send, no connection


def test_a_phone_that_moves_in_jumps():
    """Another simulator may move its phones every 20 ms only, right after
    an exchange, and exchange more often than that."""
    net = Network.hexagonal(200.0, n_rings=0, scenario="UMi")
    live = LiveCells(net=net, n_users=1, duration=1.0, seed=1, radio={"fading": None}, step=0.0)
    c, x = Client(exchange=CoSimulation(network=live).answer), 20.0
    for k in range(200):
        c.advance(k * 0.005, {0: (x, 20.0, 1.5)})
        if k % 4 == 0:
            x += 0.4
    way = live.ways[0]
    want = live._propagation[0].coupling_db(way.xy[:way.n]) + live._sent
    assert np.ptp(way.xy[:way.n, 0]) > 19 and np.abs(way.mean_dbm[:way.n] - want).max() < 1e-9


def test_the_lattice_of_live_cells():
    """Exact at its points, close to it in between, and exact for phones that
    go up."""
    net, h = Network.hexagonal(200.0, n_rings=0, scenario="UMi"), 1.5
    kw = dict(net=net, n_users=2, duration=2.0, seed=1, radio={"fading": None})
    live = LiveCells(**kw)
    c = Client(exchange=CoSimulation(network=live).answer)
    for k in range(200):
        h = 1.5 + max(k - 100, 0) * 0.1
        c.advance(k * 0.01, {0: (-30.0 + 0.25 * k, 41.0, 1.5), 1: (50.0, 60.0 - 0.1 * k, h)})
    exact = live._propagation[0]
    a, b = live.ways
    off = np.abs(a.mean_dbm - exact.coupling_db(a.xy) - live._sent)
    assert off[::4].max() < 1e-9 < np.median(off[2::4]) < 1.5             # shadow fading of 3GPP is rough
    assert np.allclose(b.mean_dbm[150], exact.coupling_db(b.xy[150], 1.5 + 50 * 0.1)[0] + live._sent, atol=1e-9)
    assert len(live._lattices[0].tiles) <= 13                             # 50 m, 20 m
    with pytest.raises(ValueError, match="step"):
        LiveCells(**kw, step=-1.0)


def test_fading_has_the_right_statistics():
    from propagon.cosim.cells import _Pattern
    from propagon.system.mobility import TapFading
    lam = SPEED_OF_LIGHT / FC
    x = np.c_[np.linspace(0, 200 * lam, 4000), np.zeros(4000)]
    g = np.concatenate([_Pattern(TapFading("EPA", 2, 30e3, (12, 3276)), FC, np.random.default_rng(i)).gains(x)[0]
                        for i in range(20)])
    assert g.mean() == pytest.approx(1.0, abs=0.05)
    assert (g < 0.1).mean() == pytest.approx(1 - math.exp(-0.1), abs=0.02)   # one narrow band: Rayleigh


def test_ray_traced_cells():
    net = Network.hexagonal(200.0, n_rings=0, h_bs=10.0, scenario="UMi")
    p = RayTracedCells(net, RayTracer(Scene(), diffraction=False))
    g = p.coupling_db(np.array([[50.0, 10.0], [100.0, -30.0]]), 1.5)
    assert g.shape == (2, net.n_cells) and np.isfinite(g).all()
    live = LiveCells(net=net, n_users=1, duration=0.1, radio={"propagation": p, "fading": None})
    c = Client(exchange=CoSimulation(network=live).answer)
    c.advance(0.02, {0: (50.0, 10.0, 1.5)})
    assert np.allclose(live.ways[0].mean_dbm[0] - live._sent, g[0])


def test_phones_need_a_place():
    live = LiveCells(net=Network.hexagonal(500.0, n_rings=0, scenario="UMa"), n_users=2, duration=0.1)
    c = Client(exchange=CoSimulation(network=live).answer)
    with pytest.raises(ProtocolError, match="where is phone 1"):
        c.advance(0.0, {0: (10.0, 0, 1.5)})
    c = Client(exchange=CoSimulation(network=bench()).answer)
    with pytest.raises(ProtocolError, match="at most"):
        c.advance(0.7)
