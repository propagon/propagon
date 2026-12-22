"""Devices with direct links, slot by slot: against an exact formula for
random selection, and the rules of sensing, confirmations, reservations,
congestion control and pre-emption one by one."""
import math

import numpy as np
import pytest

from propagon.link.sch import mcs
from propagon.stack.pc5 import ResourcePool, Sci1, Sci2, TxSettings
from propagon.stack.sidelink import Messages, Sidelink
from propagon.stack.v2x import DeviceChannel, SidelinkRadio, block_error, control_error

PLAIN = SidelinkRadio(antennas=(1, 1), emissions=None)


def near(n, loss=70.0, **kw):
    """Devices that all hear each other well."""
    return DeviceChannel(np.arange(n) * 5.0, loss=np.full((n, n), loss), k_db=15, velocity=[[1, 0]] * n, **kw)


# ------------------------------------------------------------- against a formula
def test_random_choice_against_the_exact_expression():
    """Devices at fixed places with Rayleigh fading pick a slot at random in
    every period. For independent fading P(SINR > s) is known, and the error
    probabilities of the codes over the SINR give the reception ratio."""
    n, period, rng = 10, 0.010, np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 2500, n))
    pool = ResourcePool(subchannels=1, subchannel_prb=50, periods_ms=(0,))
    ch = DeviceChannel(x, velocity=np.tile([60.0, 0.0], (n, 1)), step=1e9, seed=3)
    sim = Sidelink(ch, Messages(size=800, period=period, repeat=False, spread=0), pool, TxSettings(mcs=(0, 20)), PLAIN,
                   mode="random", seed=3)
    r = sim.run(3.0, warmup=0.02)
    index = sim._fit(sim.streams[0], 815)[1]
    size = 8 * pool.block_bytes(index, 1)
    s = 10 ** (np.linspace(-15, 30, 451) / 10)
    ok = (1 - control_error(s, pool.sci1_bits, pool.sci1_coded)) * (
        1 - control_error(s, 35, 2 * pool.sci2_symbols(index, 1, "qam64", 35, 0, False)))
    ok *= 1 - block_error(s[:, None], size, index, "qam64", (mcs(index)[0] * pool.data_re(index, 1, False, 4),), (0,))
    step = np.diff(ok, prepend=0)
    mean = 10 ** ((23 + 6 - 10 * math.log10(50) + ch.gain_db) / 10) / sim.air.noise_mw
    q = pool.slot_s / period                                          # another device takes the same slot
    want, got, cases = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for i, j in np.ndindex(n, n):
        if i != j:
            others = [k for k in range(n) if k not in (i, j)]
            p = np.exp(-s / mean[i, j]) * np.prod(1 - q + q / (1 + np.outer(s, mean[others, j] / mean[i, j])), 1)
            want[i, j] = (step * p).sum() * (1 - q)
    np.add.at(got, r.sender, r.cause == 0)
    np.add.at(cases, r.sender, r.cause < 255)
    assert cases.sum() > 25_000
    for a, b in ((0, 500), (500, 1000), (1000, 2500)):
        k = (ch.distance >= a) & (ch.distance < b) & (cases > 0)
        assert got[k].sum() / cases[k].sum() == pytest.approx((want * cases)[k].sum() / cases[k].sum(), abs=0.015)


def test_who_sends_cannot_listen():
    """Two devices that hear each other perfectly miss a message only when
    both send in the same slot. They choose among 17 slots of every 20, the
    windows of the two begin two slots apart."""
    pool = ResourcePool(periods_ms=(0,), subchannels=2)
    lost = []
    for seed in range(6):
        sim = Sidelink(near(2), Messages(size=100, period=0.01, repeat=False, spread=0), pool, TxSettings(mcs=(5, 10)),
                       mode="random", seed=seed)
        lost.append(sim.run(6.0, warmup=0.1).losses())
        born = [next(p.born for p in sim.packets if p.stream.device == u) / pool.slot_s for u in (0, 1)]
        shift = abs(math.ceil(born[0]) - math.ceil(born[1]))
        both = max(17 - shift, 0) + max(17 - (20 - shift), 0)
        lost[-1]["expected"] = both / 17 ** 2
        assert lost[-1]["received"] == pytest.approx(1 - lost[-1]["own transmission"])
    assert np.mean([x["own transmission"] for x in lost]) == pytest.approx(np.mean([x["expected"] for x in lost]),
                                                                          abs=0.008)


# ------------------------------------------------------------------- sensing
def test_devices_leave_reserved_resources_alone():
    """12 devices near each other in a pool with room for 20 per period: with
    sensing nearly nobody loses anything, with random choice many do."""
    pool = ResourcePool(scs_khz=15, subchannels=2, periods_ms=(0, 10), sensing_ms=100)
    m = Messages(size=100, period=0.01, spread=0.4)
    lost = {}
    for mode in ("sensing", "random"):
        sim = Sidelink(near(12), m, pool, TxSettings(mcs=(5, 10), subchannels=(1, 1)), PLAIN, mode, seed=4)
        lost[mode] = sim.run(3.0, warmup=1.0).losses()
    assert lost["sensing"]["interference"] < 0.02 and lost["random"]["interference"] > 0.3


def test_control_information_tells_the_truth():
    """What is on the air decodes again, and a reservation is kept unless the
    device had to change its mind."""
    pool = ResourcePool(periods_ms=(0, 50), psfch_period=0)
    sim = Sidelink(near(6), Messages(size=300, period=0.05, spread=0.2), pool, TxSettings(mcs=(5, 12), attempts=3),
                   log=True, seed=2)
    r = sim.run(1.5, warmup=0.3)
    used = {(s.device, s.slot, s.sci1.subchannel) for s in r.log}
    kept, promised, versions = 0, 0, set()
    for s in r.log:
        bits = s.sci1.encode(pool)
        assert len(bits) == pool.sci1_bits and Sci1.decode(bits, s.sci1.subchannel, pool) == s.sci1
        assert Sci2.decode(s.sci2.encode()) == s.sci2
        assert s.bytes == pool.block_bytes(s.sci1.mcs, s.sci1.length)
        versions.add((s.attempt, s.sci2.rv))
        for gap, sub in s.sci1.more:
            if s.slot + gap < r.log[-1].slot:
                promised += 1
                kept += (s.device, s.slot + gap, sub) in used
    assert versions == {(0, 0), (1, 3), (2, 0)}
    assert promised > 200 and kept / promised > 0.99
    assert r.stats["transmissions"] == len(r.log) and 0 <= 3 * r.stats["blocks"] - len(r.log) < 10      # the end cuts


def test_preemption():
    """An urgent message takes a resource that a less urgent one has
    announced, and the other device looks for a new one."""
    theirs, own = np.meshgrid(np.arange(1, 9), np.arange(1, 9))
    kw = dict(scs_khz=15, subchannels=1, periods_ms=(0, 20), sensing_ms=100, percentage=5,
              threshold_dbm=tuple(np.where(own < theirs, -10.0, -120.0).ravel().tolist()))
    messages = [Messages(size=100, period=0.02, priority=6, senders=range(0, 6), name="slow", spread=0.1),
                Messages(size=100, period=0.02, priority=1, budget=0.010, senders=range(6, 12), repeat=False,
                         attempts=2, name="urgent", spread=0.1)]
    runs = {}
    for p in (None, 0, 1):
        pool = ResourcePool(preemption=p, **kw)
        assert pool.threshold(6, 1) == -10 and pool.threshold(1, 6) == -120
        runs[p] = Sidelink(near(12), messages, pool, TxSettings(mcs=(5, 10)), PLAIN, seed=3).run(4.0)
    assert runs[None].stats["preempted"] == runs[1].stats["preempted"] == 0      # 1: only for priorities below 1
    assert runs[0].stats["preempted"] > 10
    for name in ("urgent", "slow"):
        assert runs[0].losses(name=name)["interference"] < runs[None].losses(name=name)["interference"]


def test_congestion_control():
    """A device keeps to its share of the pool when the channel is busy."""
    limit = 0.02
    settings = TxSettings(mcs=(5, 10), subchannels=(1, 1), cbr=(0.1, 1.0), cr_limit=(1.0, limit))
    m = Messages(size=100, period=0.01, spread=0.1)
    pool = ResourcePool(subchannels=2, periods_ms=(0, 10))
    free = Sidelink(near(8), m, pool, TxSettings(mcs=(5, 10), subchannels=(1, 1)), seed=5).run(2.0)
    held = Sidelink(near(8), m, pool, settings, seed=5).run(2.0)
    assert free.used[-1].mean() == pytest.approx(0.025, abs=0.002)    # 1 of 40 resources in every period
    assert held.used[-1].max() <= limit + 1e-3 and held.stats["held_back"] > 100


def test_only_slots_of_the_pool():
    pool = ResourcePool(bitmap="1111000000", periods_ms=(0, 100))
    sim = Sidelink(near(4), Messages(size=200, period=0.1, spread=0.1), pool, TxSettings(mcs=(5, 10)), log=True, seed=1)
    r = sim.run(1.5, warmup=0.2)
    slots = np.array([round(s.time / pool.slot_s) for s in r.log])
    assert len(slots) and set(slots % 10) <= {0, 1, 2, 3} and r.ratio() > 0.95
    assert all(r.delays() < 0.1)


# --------------------------------------------------------------- the messages
def test_long_messages_are_cut():
    """10,000 bytes need several transport blocks."""
    pool = ResourcePool(periods_ms=(0,))
    sim = Sidelink(near(2), Messages(size=10_000, period=0.2, senders=[0], spread=0), pool, TxSettings(mcs=(5, 16)),
                   seed=1)
    r = sim.run(1.0, warmup=0)
    assert r.ratio() == 1 and r.stats["blocks"] >= 4 * len(r.born)
    assert sim.biggest * (r.stats["blocks"] / len(r.born)) >= 10_000


def test_traffic_models():
    """TR 37.885: 1 of 5 messages has 1200 bytes, the others 800."""
    pool = ResourcePool(periods_ms=(0, 50, 100))
    r = Sidelink(near(5), Messages.study("periodic 1"), pool, TxSettings(mcs=(10, 20)), seed=1).run(4.0, warmup=1.0)
    counts = {int(s): int((r.size == s).sum()) for s in np.unique(r.size)}
    assert counts and max(counts) > min(counts) and r.name[0] == "periodic 1"
    a = Sidelink(near(5), Messages.study("aperiodic 1"), pool, TxSettings(mcs=(10, 20)), seed=1).run(6.0, warmup=1.0)
    gaps = np.concatenate([np.diff(a.born[a.sender == u]) for u in range(5)])
    assert gaps.min() >= 0.05 - 1e-9 and gaps.mean() == pytest.approx(0.1, abs=0.015)


def test_results():
    ch = DeviceChannel([0.0, 50.0, 2000.0], fc=5.9e9, loss=lambda d: 60 + 40 * np.log10(np.maximum(d, 1) / 10),
                       k_db=20)
    r = Sidelink(ch, Messages(size=300, period=0.1, senders=[0], spread=0), settings=TxSettings(mcs=(5, 12)),
                 seed=1).run(2.0, warmup=0.1)
    edges, ratio, n = r.reception([0, 100, 3000])
    assert ratio.tolist() == [1.0, 0.0] and n.tolist() == [len(r.born)] * 2
    assert r.ratio(100) == 1 and r.ratio() == 0.5 and r.losses()["weak signal"] == 0.5
    assert r.gaps(100).mean() == pytest.approx(0.1, abs=0.005)
    assert math.isnan(r.delay[0, 0]) and math.isinf(r.delay[0, 2])    # not meant for it; never arrived
    assert 0 < r.delays().max() <= 0.1 and r.summary()["messages"] == len(r.born)


# ------------------------------------------------------------------ confirmations
def test_pairs_repeat_only_what_is_missing():
    """A strong link needs one attempt, a weak one several, and both get
    everything through."""
    pool, sent = ResourcePool(psfch_period=1), {}
    for loss in (90.0, 120.0):
        ch = DeviceChannel([0.0, 5.0], loss=np.full((2, 2), loss), velocity=[[10, 0]] * 2)
        m = Messages(size=300, cast="unicast", groups=[(0, 1)], feedback="ack", period=0.1, spread=0)
        two = SidelinkRadio(antennas=(1, 2))
        r = Sidelink(ch, m, pool, TxSettings(mcs=(5, 12), attempts=8), two, seed=2).run(10.0)
        sent[loss] = r.stats["transmissions"] / r.stats["blocks"]
        assert r.ratio() > 0.98
        blind = Sidelink(ch, Messages(size=300, cast="unicast", groups=[(0, 1)], period=0.1, spread=0), pool,
                         TxSettings(mcs=(5, 12)), two, seed=2).run(10.0)
        assert blind.ratio() <= r.ratio()
    assert sent[90.0] < 1.03 and 1.2 < sent[120.0] < 4


def test_everybody_in_a_group_confirms():
    """Each member answers on a resource of its own, so the sender knows who
    is missing."""
    ch = DeviceChannel(np.arange(5) * 10.0, loss=np.full((5, 5), 118.0), velocity=[[10, 0]] * 5, seed=1)
    m = Messages(size=300, cast="groupcast", groups=[(0, 1, 2, 3, 4)], feedback="ack", period=0.1, spread=0.1)
    pool = ResourcePool(psfch_period=1)
    r = Sidelink(ch, m, pool, TxSettings(mcs=(5, 12), attempts=8), seed=2, log=True).run(4.0)
    once = Sidelink(ch, Messages(size=300, cast="groupcast", groups=[(0, 1, 2, 3, 4)], period=0.1, spread=0.1), pool,
                    TxSettings(mcs=(5, 12)), seed=2).run(4.0)
    assert r.ratio() > 0.995 > once.ratio()
    assert all(s.sci2.cast == "groupcast" and s.sci2.feedback for s in r.log)
    open_ = [s for s in r.log if s.attempt == 0 and not s.got.all()]
    again = {(s.device, s.sci2.process, s.sci2.ndi) for s in r.log if s.attempt}
    assert open_ and np.mean([(s.device, s.sci2.process, s.sci2.ndi) in again for s in open_]) > 0.97


def test_only_devices_in_range_complain():
    """With negative answers only, a device beyond the range stays silent
    although it missed the message."""
    d = np.array([0.0, 40.0, 400.0])
    for far_range, attempts in ((50, 1.0), (1000, 4.0)):
        loss = np.array([[0, 80, 119.0], [80, 0, 119], [119, 119, 0]])        # far away only the control is heard
        ch = DeviceChannel(d, loss=loss, k_db=30)
        m = Messages(size=1500, cast="groupcast", within=500.0, senders=[0], feedback="nack", range_m=far_range,
                     period=0.1, spread=0)
        r = Sidelink(ch, m, ResourcePool(psfch_period=1), TxSettings(mcs=(18, 24), attempts=4), PLAIN, seed=1,
                     log=True).run(3.0)
        assert {s.sci2.cast for s in r.log} == {"nack only"} and r.log[0].sci1.second == "2-B"
        assert r.stats["transmissions"] / r.stats["blocks"] == pytest.approx(attempts, rel=0.15)


def test_wrong_input():
    with pytest.raises(ValueError):
        Messages(cast="broadcast", feedback="ack")
    with pytest.raises(ValueError):
        Messages(cast="unicast")
    with pytest.raises(ValueError):
        Messages(cast="groupcast", within=100, feedback="ack")
    with pytest.raises(ValueError):
        Sidelink(near(2), Messages(cast="unicast", groups=[(0, 1)], feedback="ack"))      # no feedback channel
    with pytest.raises(ValueError):
        Sidelink(near(2), Messages(period=0.07, repeat=True))
    with pytest.raises(ValueError):
        Sidelink(near(2), mode="best")
