import math
import socket
import time

import numpy as np
import pytest

from propagon.realtime import Lateness, Pacer, VirtualClock, WallClock


def test_wall_clock_follows_real_time():
    c, t = WallClock(), time.perf_counter()
    late = c.wait_until(0.03)
    assert time.perf_counter() - t >= 0.0299 and c.now() >= 0.03 and 0 <= late < 0.5
    assert c.wait_until(0.01) >= 0.02                                 # long ago
    c.set_back(1.0)
    assert c.now() < 0
    c.start(5.0)
    assert 5.0 <= c.now() < 5.5


def test_slow_motion():
    c, t = WallClock(speed=0.1), time.perf_counter()
    c.wait_until(0.003)
    assert time.perf_counter() - t >= 0.0299
    with pytest.raises(ValueError):
        WallClock(speed=0)


@pytest.mark.parametrize("spin", [0.0, 0.002])
def test_wait_for_readers(spin):
    a, b = socket.socketpair()                                        # Windows waits for sockets only
    c = WallClock(spin=spin)
    assert c.wait(0.01, [a]) == [] and c.now() >= 0.01
    b.send(b"x")
    assert c.wait(1000.0, [a]) == [a] and c.wait(math.inf, [a]) == [a] and c.wait(0.0, [a]) == [a]
    assert c.now() < 100
    v = VirtualClock()
    assert v.wait(3.0, [a]) == [a] and v.now() == 0.0
    a.recv(1)
    assert v.wait(3.0, [a]) == [] and v.now() == 3.0
    for clock in (c, v):
        with pytest.raises(ValueError):
            clock.wait(math.inf)
    a.close(), b.close()


def test_lateness():
    x = np.random.default_rng(1).exponential(1e-3, 5000)
    r = Lateness(tolerance=2e-3)
    for v in x:
        r.add(v)
    assert r.count == 5000 and r.missed == (x > 2e-3).sum() and r.worst == x.max() and r.mean == pytest.approx(x.mean())
    for q in (1, 50, 90, 99, 99.9):
        assert r.percentile(q) == pytest.approx(np.percentile(x, q, method="inverted_cdf"), rel=0.012, abs=1e-7)
    assert r.percentile(100) == pytest.approx(x.max(), rel=0.012)
    assert r.summary()["steps"] == 5000
    r.add(1e9), r.add(-1.0)                                           # out of the histogram, and early
    assert r.worst == 1e9 and r.percentile(0) == 0.0
    assert Lateness().percentile(50) == 0.0
    with pytest.raises(ValueError):
        r.percentile(101)


def test_pacer_catches_up():
    c = VirtualClock()
    p, begun = Pacer(c, tolerance=0.002, limit=0.05), []
    for n in range(20):
        p.step(0.01 * n)
        begun.append(c.now())
        c.spend(0.035 if n == 5 else 0.001)
    late = np.array(begun) - 0.01 * np.arange(20)
    assert late[5] == 0 and late[6:10] == pytest.approx([0.025, 0.016, 0.007, 0.0]) and not late[10:].any()
    assert p.late.missed == 3 and p.late.worst == pytest.approx(0.025) and p.slipped == 0


def test_pacer_gives_up_lost_time():
    c = VirtualClock()
    p = Pacer(c, limit=0.05)
    for n in range(10):
        p.step(0.01 * n)
        c.spend(0.1 if n == 3 else 0.001)
    assert p.slips == [(pytest.approx(0.04), pytest.approx(0.09))]
    assert p.late.missed == 1 and c.now() == pytest.approx(0.091)     # 0.09 s behind a clock on the wall
