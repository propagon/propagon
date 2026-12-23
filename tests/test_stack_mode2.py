"""How devices choose resources by themselves: the fast version against the
text of TS 38.214 Clause 8.1.4 written out with loops, and the meters of the
congestion control."""
import math

import numpy as np
import pytest

from propagon.stack.mode2 import (
    Heard, LoadMeter, SensingLog, free_resources, reselection_counter, selection_window)
from propagon.stack.pc5 import ResourcePool, Sci1


def literal(pool, rows, now, window, length, priority, period, repeats, own):
    """Steps 4 to 7 of Clause 8.1.4, one sentence after the other."""
    first, last = window
    scale = (last - now) * pool.slot_s * 1e3
    step = pool.period_slots(period) if period else 0
    all_of_them = [(y, x) for y in range(first, last + 1) for x in range(pool.subchannels - length + 1)]
    need = pool.percentage / 100 * len(all_of_them)

    def rounds(p, m):
        return math.ceil(scale / p) if p < scale and now - m <= pool.period_slots(p) else 1

    def resources(m, sci):
        base = lambda t: [(t, sci.subchannel)] + [(t + g, s) for g, s in sci.more]                 # noqa: E731
        out = base(m)
        if sci.period_ms:
            for q in range(1, rounds(sci.period_ms, m) + 1):
                out += base(m + q * pool.period_slots(sci.period_ms))
        return [(t, s, sci.length) for t, s in out]

    def hit(reserved, y, x):
        return any(t == y + j * step and s < x + length and s + n > x
                   for j in range(repeats if step else 1) for t, s, n in reserved)

    left = {(y, x) for y, x in all_of_them
            if not any(hit([(m + q * pool.period_slots(p), 0, pool.subchannels) for q in range(1, rounds(p, m) + 1)],
                           y, x) for m in own for p in pool.periods_ms if p)}
    if len(left) < need:
        left = set(all_of_them)
    raised = 0
    while True:
        free = set(left)
        for m, sci, power in rows:
            if power > pool.threshold(sci.priority, priority) + raised:
                reserved = resources(m, sci)
                free = {(y, x) for y, x in free if not hit(reserved, y, x)}
        if len(free) >= need:
            return free, raised
        raised += 3


@pytest.mark.parametrize("seed", range(4))
def test_same_resources_as_the_text(seed):
    rng = np.random.default_rng(seed)
    went_up = 0
    for case in range(60):
        pool = ResourcePool(
            subchannels=int(rng.integers(1, 6)), scs_khz=int(rng.choice([15, 30, 60])), periods_ms=(0, 20, 50, 100),
            percentage=int(rng.choice([20, 35, 50])),
            threshold_dbm=-120.0 if case % 2 else tuple(float(x) for x in rng.integers(-125, -80, 64)))
        now, back = 5000, 100 * pool.scs_khz // 15
        length, priority = int(rng.integers(1, pool.subchannels + 1)), int(rng.integers(1, 9))
        window = selection_window(pool, now, priority, int(rng.integers(3, 30)), int(rng.integers(1, 4)))
        rows = []
        for _ in range(int(rng.integers(0, 150))):
            n = int(rng.integers(1, pool.subchannels + 1))
            start = lambda: int(rng.integers(0, pool.subchannels - n + 1))                         # noqa: E731,B023
            gaps = sorted(rng.choice(np.arange(1, 32), int(rng.integers(0, 3)), replace=False).tolist())
            rows.append((int(now - 1 - rng.integers(1, back)), Sci1(
                int(rng.integers(1, 9)), start(), n, tuple((g, start()) for g in gaps),
                int(rng.choice([0, 20, 50, 100]))),
                float(rng.uniform(-130, -70))))
        own = sorted(set((now - 1 - rng.integers(1, back, int(rng.integers(0, 4)))).tolist()))
        period, repeats = int(rng.choice([0, 20, 50, 100])), int(rng.choice([1, 5, 50]))
        want, raised = literal(pool, rows, now, window, length, priority, period, repeats, own)
        got = free_resources(pool, Heard.of(rows), now, window, length, priority, period, repeats, own)
        assert {(int(y) + got.first, int(x)) for y, x in zip(*np.nonzero(got.free))} == want
        assert got.raised_db == raised and got.share == pytest.approx(len(want) / got.total)
        assert all(r in got for r in want) and (window[1] + 1, 0) not in got
        went_up += raised > 0
    assert went_up > 10


def test_nothing_heard_leaves_everything():
    pool = ResourcePool()
    c = free_resources(pool, Heard.of([]), 100, (101, 110), 2, 3)
    assert c.free.all() and c.total == 40 and c.raised_db == 0 and c.claimed((101, 0)) == 9


def test_who_holds_a_resource():
    pool = ResourcePool(threshold_dbm=-100.0)
    rows = [(98, Sci1(4, 0, 2, ((5, 1),)), -80.0), (99, Sci1(2, 0, 1, ((4, 2),)), -90.0),
            (99, Sci1(1, 0, 1, ((6, 0),)), -110.0)]
    c = free_resources(pool, Heard.of(rows), 100, (101, 110), 1, 5)
    assert c.claimed((103, 1)) == 4 and c.claimed((103, 2)) == 2 and c.claimed((103, 0)) == 9
    assert (103, 1) not in c and (103, 2) not in c and (103, 0) in c
    assert c.claimed((105, 0)) == 9 and (105, 0) in c                     # too weak to count


def test_draw():
    pool, rng = ResourcePool(), np.random.default_rng(1)
    c = free_resources(pool, Heard.of([(99, Sci1(1, 0, 5, ((4, 0), (9, 0))), 0.0)]), 100, (101, 180), 2, 3)
    for gap in (1, 4):
        for _ in range(200):
            r = c.draw(rng, 4, gap)
            slots = [t for t, _ in r]
            assert len(r) == 4 and slots == sorted(slots) and all(x in c for x in r)
            assert all(gap <= b - a <= 31 for a, b in zip(slots, slots[1:]))
    assert len(c.draw(rng, 5, 60)) < 5                                    # no room for five
    kept = [(120, 0)]
    r = c.draw(rng, 1, 3, kept)
    assert kept[0] in r and len(r) == 2 and 3 <= abs(r[0][0] - r[1][0]) <= 31
    # all resources are equally likely
    n = np.zeros(c.free.shape)
    for _ in range(4000):
        (y, x), = c.draw(rng)
        n[y - c.first, x] += 1
    assert n[~c.free].sum() == 0 and n[c.free].std() < 1.3 * math.sqrt(4000 / c.free.sum())


def test_selection_window():
    pool = ResourcePool(window=10)                                         # 10 ms are 20 slots
    assert selection_window(pool, 50, 1, 40, 3) == (53, 90)
    assert selection_window(pool, 50, 1, 40, 99) == (55, 90)              # T_proc,1 is 5 slots
    assert selection_window(pool, 50, 1, 40, 1, t2=5) == (51, 70)
    assert selection_window(pool, 50, 1, 12, 1, t2=5) == (51, 62)         # the budget is shorter than the window


def test_log():
    log, rng = SensingLog(4, room=2), np.random.default_rng(2)
    rows = []
    for k in range(50):
        sci = Sci1(int(rng.integers(1, 9)), 1, 2, ((3, 2), (8, 0))[:k % 3], 100 * (k % 2))
        power, read = rng.uniform(-120, -60, 4), rng.random(4) < 0.6
        log.add(10 + k // 2, sci, power, read)
        rows.append((10 + k // 2, sci, power, read))
    log.forget(20)
    assert log.n == 30
    for u in range(4):
        got = log.heard(u, 0, 30)
        want = Heard.of([(t, s, p[u]) for t, s, p, r in rows if r[u] and 20 <= t < 30])
        for name in ("slot", "subchannel", "length", "priority", "period_ms", "gap1", "start1", "gap2", "start2"):
            assert (getattr(got, name) == getattr(want, name)).all()
        assert got.rsrp_dbm == pytest.approx(want.rsrp_dbm, abs=1e-4)


def test_counter():
    rng = np.random.default_rng(0)
    for period, lo, hi in ((100, 5, 15), (1000, 5, 15), (50, 10, 30), (20, 25, 75), (10, 25, 75)):
        x = [reselection_counter(period, rng) for _ in range(3000)]
        assert (min(x), max(x)) == (lo, hi)


@pytest.mark.parametrize("slots", [True, False])
def test_load(slots):
    pool, rng = ResourcePool(cbr_slots=slots, cr_slots=slots, busy_dbm=-90.0), np.random.default_rng(3)
    meter, n = LoadMeter(pool, 3), 100 if slots else 200
    assert (meter.window, meter.span) == ((100, 1000) if slots else (200, 2000))
    busy, watched, used = np.zeros((500, 3)), np.ones((500, 3), bool), []
    for t in range(500):
        if rng.random() < 0.4:
            sender = int(rng.integers(3))
            power = 10 ** (rng.uniform(-110, -70, (5, 3)) / 10)
            meter.slot(t, power, (sender,))
            watched[t, sender] = False
            busy[t] = np.where(watched[t], (power > 1e-9).sum(0), 0)
            meter.used(sender, t, 2, 1 + sender)
            used.append((t, sender))
        elif rng.random() < 0.5:                                           # slots without a call are quiet
            meter.slot(t)
    meter.slot(499)
    want = busy[-n:].sum(0) / (5 * watched[-n:].sum(0))
    assert meter.busy_ratio() == pytest.approx(want) and meter.busy_ratio(1) == pytest.approx(want[1])
    for u in range(3):
        mine = 2 * sum(1 for t, s in used if s == u) / (5 * meter.span)
        assert meter.occupancy(u, 500, 1) == pytest.approx(mine)
        assert meter.occupancy(u, 500, 1 + u) == pytest.approx(mine) and meter.occupancy(u, 500, 2 + u) == 0
    assert meter.occupancy(0, 5000) == 0
