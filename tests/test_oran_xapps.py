"""The ready-made xApps, and the capture of their messages."""
import struct

import numpy as np
import pytest

from propagon.oran import (EnergySaver, Label, LoadBalancer, Monitor, Ric, SliceAssurance, TrafficSteering, e2ap_decode,
                           energy_policy, load_policy, share_out, slice_policy, steering_policy, write_e2_pcap)
from propagon.oran.capture import crc32c
from propagon.stack import Download, DriveTest, Meter, NrCell, Ping, ProtocolBench, RadioTrace, Slice
from propagon.system import PeriodicTraffic

S = [Slice(1, i) for i in (1, 2, 3)]
GOALS = dict(zip(S, (15e6, 10e6, 5e6)))
VOLUME = "DRB.MacSduTransmittedVolumeDL"


# ------------------------------------------------------------------------------------ slices
def test_share_out_soft():
    """The total shortfall is as small as possible: compared with a search
    over a grid."""
    rng = np.random.default_rng(1)
    grid = np.linspace(0, 1, 41)
    for _ in range(30):
        rate, goal = rng.uniform(5, 20, 3), rng.uniform(2, 15, 3)
        out = share_out(dict(enumerate(goal / rate)), dict(enumerate(rate)))
        mine = sum(goal[i] - x * rate[i] for i, x in out.items())
        a, b = np.meshgrid(grid, grid)
        c = 1 - a - b
        short = sum(np.maximum(goal[i] - x * rate[i], 0) for i, x in enumerate((a, b, c)))
        assert sum(out.values()) <= 1 + 1e-12 and mine <= short[c >= 0].min() + 1e-9


def test_share_out_strict():
    need, rate = {"a": 0.7, "b": 0.4, "c": 0.2}, {"a": 30.0, "b": 20.0, "c": 10.0}
    assert share_out(need, rate, rule="strict") == pytest.approx({"a": 0.4, "b": 0.4, "c": 0.2})
    assert share_out(need, rate, {"a": 5.0}, rule="strict") == pytest.approx({"a": 0.7, "b": 0.1, "c": 0.2})
    assert share_out(need, rate, rule="soft") == pytest.approx({"a": 0.7, "b": 0.3, "c": 0.0})
    assert share_out(need, rate, total=2.0, rule="strict") == need
    with pytest.raises(ValueError):
        share_out(need, rate, rule="fair")


def slices(rule, start=(0.0, 0.0, 0.0), policies=True, duration=4.0):
    """Three phones that together want more than the cell has (22 Mbit/s)."""
    mon = Monitor({VOLUME: [Label(slice=s) for s in S]}, every=0.5)
    ric = Ric([mon] + ([SliceAssurance(rule=rule)] if rule else []), policies=[
        slice_policy(s, guaranteed_dl=g, max_dl=g) for s, g in GOALS.items()] if policies else [])
    ProtocolBench(apps=[Download(user=u, qos=(9, S[u]), start=start[u]) for u in range(3)], n_users=3,
                  duration=duration, rbgs=16, rbg_prbs=4, dl_bits=[1020.0, 970.0, 920.0], ric=ric).run()
    rate = {}
    for s in S:
        t, v = mon.series(VOLUME, slice=s)
        rate[s] = float(np.mean(v[t > duration - 2.0])) / 0.5 / 1e3
    return ric, [rate[s] for s in S]


def test_slices_without_a_controller():
    _, got = slices(None)
    assert max(got) < 1.2 * min(got) and 19 < sum(got) < 25


def test_soft_and_strict_guarantees():
    ric, soft = slices("soft")
    assert soft == pytest.approx([15.0, sum(soft[1:]), 0.0], abs=0.8) and soft[1] < 9
    assert [p.enforced for p in ric.policies.values()] == [True, False, False]
    ric, strict = slices("strict")
    assert strict[1:] == pytest.approx([10.0, 5.0], abs=0.6) and strict[0] < 9
    assert [p.enforced for p in ric.policies.values()] == [False, True, True]


def test_an_idle_slice_leaves_its_share_to_others():
    ric = Ric([SliceAssurance({S[0]: 15e6})])
    r = ProtocolBench(apps=[Download(user=0, qos=(9, S[1]))], n_users=1, duration=2.0, rbgs=16, rbg_prbs=4,
                      dl_bits=1000.0, ric=ric, meter=(m := Meter())).run()
    assert m.value("RRU.PrbDl", 1.0, 2.0, 0) >= 90 and r.driver.stacks
    assert ric.cells[1].prbs == 64                                    # as many as the radio has


def test_policies_of_slices_come_and_go():
    p = slice_policy(S[2], guaranteed_dl=15e6, id="p")
    odd = slice_policy(S[1], max_dl_delay=0.01, id="odd")
    mon = Monitor({VOLUME: [Label(slice=S[2])]}, every=0.5)
    ric = Ric([mon, SliceAssurance()], policies=[odd])
    ProtocolBench(apps=[Download(user=u, qos=(9, S[u])) for u in range(3)], n_users=3, duration=6.0, rbgs=16,
                  rbg_prbs=4, dl_bits=1000.0, ric=ric,
                  actions=[(2.0, lambda _: ric.put_policy(p)), (4.0, lambda _: ric.delete_policy("p"))]).run()
    t, v = mon.series(VOLUME, slice=S[2])
    rate = v / 0.5 / 1e3
    assert rate[(t > 1.0) & (t < 2.1)].max() < 9 and rate[(t > 2.9) & (t < 4.1)].min() > 14
    assert p.enforced and odd.status["enforceReason"] == "STATEMENT_NOT_APPLICABLE"


# ------------------------------------------------------------------------------ load and energy
CELLS = [NrCell(pci=1, identity=1600, prbs=24, fc=3.5e9), NrCell(pci=2, identity=1601, prbs=24, fc=3.55e9)]


def drive(xapps, apps, users=2, duration=10.0, levels=(-80.0, -88.0), policies=(), **more):
    ric = Ric(xapps, policies)
    traces = [RadioTrace(np.tile(np.asarray(levels, float), (int(100 * duration), 1))) for _ in range(users)]
    r = DriveTest(CELLS, apps=apps, n_users=users, duration=duration, traces=traces, ric=ric, load=0.0, **more).run()
    return ric, r


def test_load_moves_to_an_empty_cell_and_stays_there():
    mon = Monitor([VOLUME, "RRC.ConnMean"])
    ric, _ = drive([mon, LoadBalancer(patience=2.0)], [Download(user=u, start=1.0) for u in range(2)])
    a, = ric.actions
    assert (a.kind, a.outcome, a.what["source"], a.what["target"]) == ("handover", "done", 1, 2) and 3.9 < a.time < 5.1
    assert mon.series("RRC.ConnMean", cell=2)[1][-1] == 1
    before, after = (sum(mon.series(VOLUME, cell=c)[1][i] for c in (1, 2)) for i in (2, -1))
    assert after > 1.9 * before


def test_no_help_from_a_cell_that_is_too_weak_or_not_named():
    apps = [Download(user=u, start=1.0) for u in range(2)]
    ric, _ = drive([LoadBalancer(patience=1.0)], apps, duration=5.0, levels=(-80.0, -112.0))
    assert ric.actions == []
    p = load_policy(CELLS[0], 0.5, [])
    ric, _ = drive([LoadBalancer(patience=1.0)], apps, duration=5.0, policies=[p])
    assert ric.actions == [] and not p.enforced
    p = load_policy(CELLS[0], 0.5, CELLS[1:])
    ric, _ = drive([LoadBalancer(patience=1.0)], [Ping(user=0, start=1.0)], users=1, duration=5.0, policies=[p])
    assert ric.actions == [] and p.enforced


def test_a_quiet_cell_sleeps_until_it_is_needed():
    p = energy_policy(CELLS, saving=0.2)
    mon = Monitor(["PEE.AvgPower"])
    ric, r = drive([mon, EnergySaver(patience=2.0, stay_on=2.0)], [
        Download(user=u, start=5.0, size=6_000_000) for u in range(2)], duration=14.0, policies=[p],
        meter=Meter(watts=10.0))
    what = [(a.what["cell"], a.what["on"], a.outcome) for a in ric.actions]
    assert what == [(2, False, "done"), (2, True, "done"), (2, False, "done")]
    assert ric.actions[0].time < 4 < ric.actions[1].time < 8 < ric.actions[2].time
    t, power = mon.series("PEE.AvgPower", cell=2)
    assert power[t < 2.5].min() > 5 * power[(t > 4) & (t < 5.2)].max()
    assert [ok["enforceStatus"] for _, ok in p.history][:2] == ["NOT_ENFORCED", "ENFORCED"]
    assert len(r.apps) == 2 and all(a.finished for a in r.apps.values())


def test_energy_policies():
    quiet = [Ping(user=0, start=0.5)]
    for policy, sleeps in ((energy_policy(CELLS, never_off=CELLS), False), (energy_policy(CELLS[:1], 0.1), False),
                           (energy_policy(CELLS, rather_on=CELLS), True), (energy_policy(CELLS, max_dl=0.5), True)):
        ric, _ = drive([EnergySaver(patience=1.0)], quiet, users=1, duration=4.0, policies=[policy])
        assert bool(ric.actions) == sleeps and list(ric.run.asleep) == [False, sleeps]
    assert EnergySaver([1, 2]).given == [1, 2]
    ric, _ = drive([EnergySaver([1, 2], patience=1.0)], quiet, users=1, duration=4.0)
    assert ric.actions == []


def test_two_xapps_in_each_others_way():
    """One wants to send a phone to the cell that the other wants to switch
    off at the same moment: who comes first wins."""
    two = [LoadBalancer(high=0.5, patience=2.0), EnergySaver(patience=3.0)]
    data = PeriodicTraffic(2.0, 1750, direction="DL").arrivals(2, 6.0, seed=1).named("data")
    ric, _ = drive(two, [], duration=6.0, traffic=data, flows={"data": 9})
    a, b = ric.actions
    assert (a.xapp, a.kind, a.outcome) == ("LoadBalancer", "handover", "done") and b.time - a.time < 0.01
    assert (b.xapp, b.outcome) == ("EnergySaver", "refused") and "has decided about cell 2" in b.reason
    ric, _ = drive(two[::-1], [], duration=6.0, traffic=data, flows={"data": 9})
    a, = ric.actions
    assert (a.xapp, a.what, a.outcome) == ("EnergySaver", {"cell": 2, "on": False}, "done")
    assert [link.network.handovers for link in ric.driver.links] == [[], []]


# ------------------------------------------------------------------------------ traffic steering
def where(ric, u=0):
    return ric.driver.links[u].network.cell.pci


def test_wishes_for_a_phone_and_for_a_slice():
    pings = [Ping(user=0, start=0.5), Ping(user=1, start=0.5, qos=(9, S[0]))]
    p, q = steering_policy(phone=0, forbid=CELLS[:1]), steering_policy(slice=S[0], prefer=CELLS[1:])
    ric, _ = drive([TrafficSteering()], pings, duration=3.0, policies=[p, q])
    assert (where(ric), where(ric, 1)) == (2, 2) and p.enforced and q.enforced
    ric, _ = drive([TrafficSteering()], pings, duration=3.0, policies=[q])
    assert (where(ric), where(ric, 1)) == (1, 2)
    ric, _ = drive([TrafficSteering(floor_dbm=-85)], pings, duration=3.0, policies=[q])
    assert (where(ric), where(ric, 1)) == (1, 1)                      # the other cell is too weak
    p = steering_policy(phone=0, shall=CELLS[1:])
    ric, _ = drive([TrafficSteering(floor_dbm=-85)], pings, duration=3.0, policies=[p])
    assert where(ric) == 1 and not p.enforced


def test_wishes_that_cannot_be_followed():
    far = steering_policy(phone=0, shall=[77])
    second = steering_policy(phone=0, shall=CELLS[1:])
    for row in second.body["tspResources"]:
        del row["primary"]                                            # about secondary cells, which do not exist here
    ric, _ = drive([TrafficSteering()], [Ping(start=0.5)], users=1, duration=2.0, policies=[far, second])
    assert where(ric) == 1 and ric.actions == []
    assert [p.status["enforceReason"] for p in (far, second)] == ["OTHER_REASON", "STATEMENT_NOT_APPLICABLE"]


# ------------------------------------------------------------------------------------- the capture
def test_checksum():
    """CRC-32C of the digits 1 to 9, RFC 3720 Appendix B.4: 32 zeros."""
    assert crc32c(b"123456789") == 0xE3069283 and crc32c(bytes(32)) == 0x8A9136AA


def test_capture(tmp_path):
    ric, _ = drive([Monitor(["RRU.PrbDl"], 0.5)], [Ping()], users=1, duration=1.2)
    n = write_e2_pcap(tmp_path / "e2.pcap", ric)
    data = (tmp_path / "e2.pcap").read_bytes()
    assert struct.unpack("<I", data[:4])[0] == 0xA1B2C3D4 and struct.unpack("<I", data[20:24])[0] == 101
    at, seen = 24, []
    while at < len(data):
        s, us, size, _ = struct.unpack("<IIII", data[at:at + 16])
        p = data[at + 16:at + 16 + size]
        assert p[9] == 132 and struct.unpack(">H", p[2:4])[0] == size                              # SCTP
        assert crc32c(p[20:28] + bytes(4) + p[32:]) == struct.unpack("<I", p[28:32])[0]
        kind, _, length, tsn, _, _, ppid = struct.unpack(">BBHIHHI", p[32:48])
        assert (kind, ppid) == (0, 70)
        seen.append((s + us / 1e6, p[12:16], tsn, e2ap_decode(p[48:32 + length]).name))
        at += 16 + size
    assert n == len(seen) == len(ric.log) and [x[3] for x in seen] == [r.name for r in ric.log]
    assert [x[0] for x in seen] == pytest.approx([r.sent for r in ric.log], abs=1e-6)
    ups = [x[2] for x in seen if x[1] != bytes([10, 2, 0, 1])]
    assert ups == list(range(1, len(ups) + 1))                        # numbered without a gap
