import math

import numpy as np
import pytest

from propagon.stack import ControlConfig, Download, DriveTest, NrCell, Ping, ProtocolBench, RadioTrace, bearer_for
from propagon.stack.outside import Outside
from propagon.system import Packets


def packets(n, size=200, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.bytes(size) for _ in range(n)]


def run(net, sent, until):
    """``sent``: (time, user, direction, packet, flow)."""
    for t, u, d, p, f in sorted(sent, key=lambda x: x[0]):
        net.advance(t)
        net.send(u, d, p, f)
    net.advance(until)


@pytest.mark.parametrize("control", [None, ControlConfig()])
def test_packets_cross_the_network(control):
    got, lost = [], []
    net = Outside(ProtocolBench(n_users=2, duration=10.0, control=control), {"data": 9, "voice": 1},
                  lambda *a: got.append(a), lambda *a: lost.append(a))
    sent = [(0.5 + 0.0031 * i, i % 2, "DL" if i % 3 else "UL", p, "voice" if i % 5 == 0 else "data")
            for i, p in enumerate(packets(300))]
    run(net, sent, 3.0)
    assert not lost and len(got) >= 299                               # voice is not repeated for ever
    times = {p: (t, u, d) for t, u, d, p, _ in sent}
    for u, d, p, t, delay in got:
        assert times[p][1:] == (u, d) and t - delay == pytest.approx(times[p][0], abs=1e-9)
        assert 0.0003 < delay < 0.2
    for u in (0, 1):                                                  # the order stays within a bearer
        order = [p for v, d, p, *_ in got if v == u and d == "DL" and len(p)]
        data = [p for t, v, d, p, f in sent if v == u and d == "DL" and f == "data"]
        assert [p for p in order if p in set(data)] == data
    r = net.finish()
    assert r.duration == pytest.approx(3.0, abs=0.001) and net.radio.duration == 10.0 and net.radio.flows is None
    with pytest.raises(ValueError):
        net.finish()


def test_the_steps_do_not_matter():
    out = []
    for step in (0.0001, 0.00037, 0.1):
        got = []
        net = Outside(ProtocolBench(duration=1.0), {"x": 9}, lambda *a: got.append(a))
        for i, p in enumerate(packets(50)):
            net.send(0, "UL", p, at=0.01 * i)
        for t in np.arange(0.0, 0.8, step):
            net.advance(t)
        net.advance(0.8)
        out.append(got)
    assert out[0] == out[1] == out[2] and len(out[0]) == 50


def test_equal_packets_and_marks():
    got = []
    net = Outside(ProtocolBench(duration=1.0, bler=0.0), on_packet=lambda *a: got.append(a))
    for i in range(5):
        net.send(0, "DL", b"always the same", at=0.1 * i)
    assert net.under_way(0, "DL") == 5
    net.advance(0.9)
    assert [round(t - delay, 9) for *_, t, delay in got] == [0.0, 0.1, 0.2, 0.3, 0.4] and net.under_way(0, "DL") == 0
    ip = bytes([0x45, 1]) + bytes(40)
    assert Outside._key(ip) == Outside._key(bytes([0x45, 3]) + ip[2:10] + b"\1\2" + ip[12:])


def test_expired_packets_are_reported():
    from dataclasses import replace
    lost = []
    b = bearer_for(1)
    net = Outside(ProtocolBench(duration=2.0), {"call": replace(b, pdcp=replace(b.pdcp, discard_timer=0.05))},
                  on_drop=lambda *a: lost.append(a))
    net.driver.at(0.1, lambda: net.radio.block(0))
    p = packets(5)
    net.advance(0.2)
    for x in p:
        net.send(0, "UL", x)
    net.advance(1.0)
    assert {x[2] for x in lost} <= set(p) and lost
    assert all(x[0] == 0 and x[1] == "UL" and x[4] == pytest.approx(0.05, abs=0.002) for x in lost)
    net.forget(0.5)
    assert net.under_way(0, "UL") == 0


def test_next_to_simulated_traffic_and_apps():
    n = 40
    own = Packets(np.zeros(n, int), 0.01 * np.arange(n), np.full(n, 8.0 * 3000), np.full(n, np.inf), np.zeros(n, int),
                  ["own"])
    bench = ProtocolBench(own, {"own": 9}, duration=2.0, apps=[Ping(), Download(size=200_000)])
    alone, got = bench.run(), []
    net = Outside(bench, {"mine": 9}, lambda *a: got.append(a))
    for i, x in enumerate(packets(n, 1000)):
        net.send(0, "DL", x, at=0.01 * i)
    net.advance(math.inf)
    r = net.finish()
    assert len(got) == n and r.duration == alone.duration
    assert r.flows()["own"]["delivered"] == alone.flows()["own"]["delivered"] == 1.0
    assert r.apps["ping"].summary()["answered"] == alone.apps["ping"].summary()["answered"]
    assert r.apps["download"].finished is not None
    drv = net.driver                                                  # nothing happens when one comes twice
    drv._user = 0
    drv._deliver("DL", packets(1, 1000)[0], 2.0)
    with pytest.raises(ValueError):
        Outside(bench, {"own": 9})


def test_without_packets_nothing_changes():
    bench = ProtocolBench(duration=1.0, apps=[Download(size=300_000)], control=ControlConfig())
    net = Outside(bench)
    net.advance(math.inf)
    assert net.finish().apps["download"].finished == bench.run().apps["download"].finished


def test_drive_test_that_ends_early():
    T = 500
    cells = [NrCell(pci=1), NrCell(pci=2, identity=17)]
    level = np.stack([np.linspace(-70, -110, T), np.linspace(-110, -70, T)], 1)
    got = []
    test = DriveTest(cells, duration=5.0, traces=[RadioTrace(level)])
    net = Outside(test, {"data": 9}, lambda *a: got.append(a))
    p = packets(150)
    for i, x in enumerate(p):
        net.send(0, "DL" if i % 2 else "UL", x, at=1.0 + 0.02 * i)
    net.advance(4.2)
    r = net.finish()
    assert r.duration == pytest.approx(4.2, abs=0.002) and test.frames == T
    assert len(got) == 150 and len(r.moves()) == 1
    assert set(r.serving[0, 100:400]) >= {0, 1} and set(r.serving[0, 430:]) == {-1}


def test_wrong_use():
    net = Outside(ProtocolBench(duration=0.5))
    net.advance(0.1)
    for bad in (dict(user=1, direction="DL", packet=b"x"), dict(user=0, direction="down", packet=b"x"),
                dict(user=0, direction="DL", packet=b"x", at=0.05)):
        with pytest.raises(ValueError):
            net.send(**bad)
    assert net.next_time <= 0.101
    net.advance(9.0)
    assert net.next_time == math.inf or net.next_time >= 0.5
