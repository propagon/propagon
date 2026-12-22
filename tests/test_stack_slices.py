"""Network slices: how SliceShares divides the resource blocks of a cell, and slices in the protocol stack."""
import math

import numpy as np
import pytest

from propagon.stack import ProtocolBench, RrmPolicyRatio, Slice, SliceShares
from propagon.system.traffic import Packets

A, B, C = Slice(1, 1), Slice(1, 2), Slice(2)
R = RrmPolicyRatio


def cbr(name, users, mbps, T, direction="DL", start=0.0, size=1500):
    """Packets of ``size`` bytes at a constant rate for every user."""
    t = np.arange(start, T, 8 * size / (mbps * 1e6))
    u = np.repeat(list(users), len(t))
    n = len(u)
    return Packets(u, np.tile(t, len(list(users))), np.full(n, 8.0 * size), np.full(n, math.inf), np.zeros(n, int),
                   [name], direction).sort()


def shares(ratios, need, slots=3400, K=17, taken=None):
    """Long-term use (%) of slices A, B and C, whose users want ``need`` groups in every slot; the scheduler gives one
    group after the other in turns."""
    s = SliceShares(K, ratios)
    for m in range(slots):
        of = [x for x, n in zip((A, B, C), need) if n]
        want = [n for n in need if n]

        def ask(idx, k, got):
            left, out = [want[i] - got[i] for i in idx], [0] * len(idx)
            while k > 0 and any(x > 0 for x in left):
                for j in range(len(idx)):
                    if left[j] > 0 and k > 0:
                        out[j], left[j], k = out[j] + 1, left[j] - 1, k - 1
            return out
        held = {} if taken is None else taken(m)
        got = s.divide(0, "DL", m, of, K - sum(held.values()), held, ask)
        assert got.sum() + sum(held.values()) <= K
    return [100 * s.used.get((0, "DL", x), 0) / slots / K for x in (A, B, C)]


def test_slice_identity():
    assert str(Slice(1)) == "1" and str(Slice(2, 0xAB)) == "2-0000ab"
    assert Slice(1) == Slice(1, -1) and len({Slice(1), Slice(1), Slice(1, 0)}) == 2
    for bad in ((256,), (-1,), (1, 0xFFFFFF)):
        with pytest.raises(ValueError):
            Slice(*bad)


def test_ratio_rules():
    with pytest.raises(ValueError):
        R(20, 10)
    with pytest.raises(ValueError):
        R(20, 100, 30)
    s = SliceShares([10, 10], {A: R(60)})
    with pytest.raises(ValueError, match="more than 100"):
        s.set(B, R(50))
    s.set(A, R(10), cell=1)
    s.set(B, R(50, 60), cell=1)
    assert s.get(A) == R(60) and s.get(A, 1) == R(10) and s.get(B, 0, "UL") == R() and s.get(B, 1, "UL") == R(50, 60)
    s.set(A, None)
    assert s.table(0) == {} and s.table(1) == {B: R(50, 60)}


# (ratios, groups that A, B and C want in every slot, expected use in %)
@pytest.mark.parametrize("ratios, need, expected", [
    ({A: R(50, 50), B: R(30, 30), C: R(20, 20)}, (17, 17, 17), (50, 30, 20)),         # everything fixed
    ({A: R(10, 10), B: R(30, 35)}, (17, 17, 17), (10, 35, 55)),                       # maximum of A and B, C the rest
    ({A: R(60)}, (17, 17, 17), (None, None, None)),                                   # A its guarantee and a part more
    ({A: R(40), B: R(0, 25)}, (0, 17, 17), (0, 25, 75)),                              # nobody needs the guarantee of A
    ({A: R(40, 100, 40), B: R(0, 25)}, (0, 17, 17), (0, 25, 35)),                     # the dedicated part stays empty
    ({A: R(40, 100, 10), B: R(0, 25)}, (0, 17, 17), (0, 25, 65)),
    ({A: R(40, 100, 40)}, (2, 17, 17), (200 / 17, None, None)),                       # also when a part of it is used
    ({A: R(3, 3)}, (1, 0, 0), (3, 0, 0)),                                             # half a group per slot
])
def test_long_term_shares(ratios, need, expected):
    use = shares(ratios, need)
    for got, want in zip(use, expected):
        assert want is None or got == pytest.approx(want, abs=0.1)
    if ratios == {A: R(60)}:                                                          # 60 % and a third of the rest
        assert use[0] > 60 and sum(use) == pytest.approx(100)
        assert use[1] == pytest.approx(use[2], abs=6)
    if ratios == {A: R(40, 100, 40)}:                                                 # B and C share 60 %
        assert use[1] + use[2] == pytest.approx(60, abs=0.1)


def test_retransmissions_count():
    """Retransmissions of slice A take 6 groups in every second slot; its share stays at the maximum."""
    use = shares({A: R(0, 30), B: R(20, 100)}, (17, 17, 0), taken=lambda m: {A: 6} if m % 2 else {})
    assert use[0] == pytest.approx(30, abs=0.1) and use[1] == pytest.approx(70, abs=0.1)


def test_signalling_first():
    s = SliceShares(5, {A: R(100, 100, 100)})
    got = s.divide(0, "DL", 0, [A, None], 5, {}, lambda idx, k, got: [min(k, 2)] * len(idx))
    assert list(got) == [2, 2] or list(got) == [3, 2]


@pytest.mark.parametrize("scheduler", ["pf", "rr", "qos", "max-rate"])
@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_shares_in_the_stack(scheduler, direction):
    """Overloaded slices get what their ratios say, whatever the scheduler does, with 10 % of the blocks sent again."""
    T = 1.5
    tr = Packets.concat([cbr(n, [u], 400, T, direction) for u, n in enumerate("abc")])
    r = ProtocolBench(tr, {"a": (9, A), "b": (9, B), "c": (9, C)}, 3, T, scheduler=scheduler, ul_bits=5000,
                      slices={A: R(50, 50), B: R(30, 30), C: R(5, 20)}).run()
    use = [x["acked_bits"] for x in [r.packets(direction)]]
    f = r.packets(direction)["flow"]
    rate = np.array([use[0][f == i].sum() for i in range(3)])
    assert rate / rate.sum() * 100 == pytest.approx([50, 30, 20], abs=1.0)
    assert r.use[direction] == pytest.approx(1.0, abs=0.02)


def test_guarantee_against_a_crowd():
    """One phone with a guaranteed slice against nine in another: the guarantee holds, unused parts are not lost."""
    T = 1.0
    tr = Packets.concat([cbr("own", [0], 100, T), cbr("crowd", range(1, 10), 100, T)])
    flows = {"own": (9, A), "crowd": (9, B)}
    free = ProtocolBench(tr, flows, 10, T).run().flows()
    kept = ProtocolBench(tr, flows, 10, T, slices={A: R(40)}).run().flows()
    most = 40 / 100 * 17 * 5000 / 0.5e-3 * 3.8 / 5 / 1e6                              # 3.8 of 5 slots carry data
    assert free["own"]["goodput_mbps"] < 0.35 * most
    assert kept["own"]["goodput_mbps"] == pytest.approx(most, rel=0.25) and kept["own"]["goodput_mbps"] > 0.85 * most
    assert kept["crowd"]["goodput_mbps"] + kept["own"]["goodput_mbps"] == pytest.approx(
        free["crowd"]["goodput_mbps"] + free["own"]["goodput_mbps"], rel=0.02)


def test_one_phone_in_two_slices():
    """The experiment of ORANSlice (arXiv 2410.12978, Fig. 8): a phone with a flow in each of two slices."""
    T = 1.0
    tr = Packets.concat([cbr("one", [0], 300, T), cbr("two", [0], 300, T)])
    flows = {"one": (9, A), "two": (9, B)}
    for ratios, share in (({A: R(0, 100), B: R(80, 100)}, 0.8), ({A: R(60, 100), B: R(40, 100)}, 0.4)):
        f = ProtocolBench(tr, flows, 1, T, slices=ratios).run().flows()
        got = f["two"]["goodput_mbps"] / (f["one"]["goodput_mbps"] + f["two"]["goodput_mbps"])
        assert share - 0.01 <= got <= share + (1 - share) + 0.01
        assert got == pytest.approx(share, abs=0.12)


def test_change_while_running():
    """A controller gives slice A 10 % at first and 60 % from 0.5 s on."""
    T = 1.0
    tr = Packets.concat([cbr("a", [0], 400, T), cbr("b", [1], 400, T)])
    bench = ProtocolBench(tr, {"a": (9, A), "b": (9, B)}, 2, T, bler=0.0, slices={A: R(10, 10)})
    loop, seen = bench._loop, {}

    def run(drv, *a):
        def change():
            seen.update({k: v for k, v in bench.shares.used.items()})
            bench.shares.set(A, R(60, 60))
        drv.at(0.5, change)
        return loop(drv, *a)
    bench._loop = run
    bench.run()
    s = bench.shares
    first, total = seen[0, "DL", A], s.used[0, "DL", A]
    half = 17 * 800                                                                   # groups in 0.5 s
    assert first / half == pytest.approx(0.1, abs=0.002)
    assert (total - first) / half == pytest.approx(0.6, abs=0.002)


def test_slices_are_sessions():
    """Every slice is a PDU session with logical channel groups of its own."""
    from propagon.stack import bearer_for, radio_bearers
    b = radio_bearers([bearer_for(9), bearer_for(9, slice=B), bearer_for(1, slice=B)])
    assert [x.session for x in b] == [1, 2, 2] and len({x.group for x in b}) == 3
    assert b[2].group < b[1].group
