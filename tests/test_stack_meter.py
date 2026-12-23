"""Performance measurements of the base stations: every counter against a calculation by hand or against the record of
the simulation."""
import math
from collections import Counter

import numpy as np
import pytest

from propagon.stack import (ControlConfig, DriveTest, Meter, NrCell, ProtocolBench, RadioTrace, Slice, decode_header,
                            decode_mac_pdu, measurements, sinr_index)
from propagon.stack.rrc import rsrp_index
from propagon.system.energy import CommonSignals, PowerModel, energy
from propagon.system.traffic import Packets


def packets(name, times, user=0, size=1500, direction="DL"):
    n = len(times)
    return Packets(np.full(n, user), np.array(times, float), np.full(n, 8.0 * size), np.full(n, math.inf),
                   np.zeros(n, int), [name], direction)


def cbr(name, users, mbps, T, direction="DL", start=0.0, size=1500):
    t = np.arange(start, T, 8 * size / (mbps * 1e6))
    return Packets.concat([packets(name, t, u, size, direction) for u in users]).sort()


class Scripted(ProtocolBench):
    """The transmissions with the numbers in ``fails`` fail, all others arrive."""
    fails: tuple = ()

    def _decoded(self, d, block, n):
        self.sent = getattr(self, "sent", []) + [(n, d, block.u, block.tx)]
        return len(self.sent) - 1 not in self.fails


def scripted(traffic, flows, fails=(), T=0.2, users=1, **kw):
    """FDD with slots of 1 ms and 10 groups of 4 blocks, 1000 bits each; processing takes no time."""
    kw = {**dict(rbgs=10, rbg_prbs=4, dl_bits=1000.0, ul_bits=1000.0, bler=0.0, pattern="FDD", scs_khz=15), **kw}
    b = Scripted(traffic, flows, users, T, meter=Meter(period=0.01), **kw,
                 stack=dict(tx_delay=0.0, rx_delay=0.0, sched_delay=0.0, record=True))
    b.fails = tuple(fails)
    return b


def values(m, span, names, **of):
    return [m.value(n, *span, **of) for n in names.split()]


# ------------------------------------------------------------------------------------------------------------ by hand
def test_one_packet():
    """1500 bytes on a bearer without acknowledgements: with 1 byte of SDAP and 2 of PDCP, RLC has 1503. The first
    block, 10 groups or 1250 bytes, needs 3 for MAC and 2 for RLC and takes 1245; 258 are left for a block with 3 + 4
    bytes of headers, 265 bytes or 2120 bits in 3 groups."""
    b = scripted(packets("voice", [0.1]), {"voice": 1})
    b.run()
    m, span = b.meter, (0.1, 0.11)                                                    # ten slots
    assert [s[0] for s in b.sent] == [100, 101]
    assert values(m, span, "RRU.PrbUsedDl RRU.PrbAvailDl RRU.MaxPrbUsedDl RRU.PrbDl") == [5, 40, 40, 13]    # 52 of 400
    assert m.value("DRB.UEThpDl", *span) == pytest.approx(8 * 1245 / 1.0)             # all but the last piece, 1 ms
    assert m.value("DRB.UEUnresVolDl", *span) == round(100 * 258 / 1503)
    volumes = ("PdcpSduVolume", "RlcSduTransmittedVolume", "MacSduTransmittedVolume")
    assert [m.value(f"DRB.{x}DL", *span) for x in volumes] == [12, 12, 12]
    assert m.value("DRB.RlcSduDelayDl", *span) == pytest.approx(10)                   # its end waited for 1 ms,
    assert m.value("DRB.AirIfDelayDl", *span) == pytest.approx(10)                    # and was 1 ms on the air
    assert values(m, span, "TB.TotNbrDlInitial TB.TotNbrDl.1 TB.ErrTotNbrDl.1 ScheduledTxTimeDl") == [2, 2, 0, 2000]
    assert values(m, (0.0, 0.1), "RRU.PrbDl DRB.UEThpDl TB.TotNbrDl.1 DRB.AirIfDelayDl") == [0, 0, 0, None]
    assert values(m, span, "RRU.PrbUsedDl DRB.UEThpDl", five_qi=9) == [0, 0]
    assert values(m, span, "RRU.PrbUsedDl DRB.UEThpDl", five_qi=1, slice=Slice(1), user=0) == pytest.approx([5, 9960])


def test_repeated_transmission():
    """The second block fails and is repeated three slots later; the packet has 1504 bytes for RLC, 1244 of them in the
    first block."""
    b = scripted(packets("web", [0.1]), {"web": 9}, fails=(1,))
    b.run()
    m, span = b.meter, (0.1, 0.11)
    assert [s[0] for s in b.sent[:3]] == [100, 101, 104] and [s[3] for s in b.sent[:3]] == [1, 1, 2]
    assert m.value("DRB.AirIfDelayDl", *span) == pytest.approx(40)                    # from slot 101 to the end of 104
    assert m.value("DRB.RlcSduDelayDl", *span) == pytest.approx(10)
    assert m.value("DRB.UEThpDl", *span) == pytest.approx(8 * 1244)                   # the last piece does not count
    assert m.value("RRU.PrbDl", *span) == 100 * (40 + 12 + 12) // 400
    assert values(m, span, "TB.TotNbrDlInitial TB.IntialErrNbrDl TB.TotNbrDl.1 TB.ErrTotNbrDl.1 TB.ResidualErrNbrDl") \
        == [2, 1, 3, 1, 0]
    assert values(m, span, "ScheduledTxTimeDl FailedTxTimeDl ScheduledReTxTimeDl") == [3000, 1000, 1000]


def test_uplink_packet():
    """The phone asks, gets 200 bytes, reports the rest and gets two more blocks, of which the first is repeated."""
    b = scripted(packets("up", [0.1], direction="UL"), {"up": 1}, fails=(1,))
    r = b.run()
    m, span = b.meter, (0.1, 0.11)
    assert [s[::3] for s in b.sent] == [(102, 1), (104, 1), (105, 1), (107, 2)]
    last = sum(len(x) - decode_header(x, "UM", 12)["size"] for x in _sdus(r, "UL", 4, slots=(105,)))
    assert m.value("DRB.UEThpUl", *span) == pytest.approx(8 * (1503 - last) / 6)      # from slot 102 to the end of 107
    assert m.value("DRB.RlcDelayUl", *span) == pytest.approx(50)                      # until the end of 107
    assert m.value("DRB.AirIfDelayUl", *span) == pytest.approx(10 * (1 + 4 + 1) / 3)  # per MAC SDU
    assert values(m, span, "DRB.PdcpSduVolumeUL DRB.PacketLossRateUl") == [12, 0]
    assert values(m, span, "TB.TotNbrUlInit TB.ErrNbrUlInitial") == [3, 1]


def _sdus(r, d, lcid, slots=None, user=None):
    """MAC SDUs of a logical channel in the record of the simulation."""
    return [x for t, way, u, _, n, pdu, *_ in r.driver.log if way == d and (slots is None or n in slots)
            and (user is None or u == user) for c, x in decode_mac_pdu(pdu, d == "UL")[0] if c == lcid]


def test_given_up():
    """Three small packets; the block of the second one fails twice, and HARQ sends nothing more often than that."""
    b = scripted(packets("up", [0.05, 0.10, 0.15], direction="UL", size=60), {"up": 1}, fails=(1, 2), harq_max_tx=2)
    r = b.run()
    m, whole = b.meter, (0.0, 0.2)
    assert np.isnan(r.driver.packets("UL")["done"]).tolist() == [False, True, False]
    assert values(m, whole, "TB.TotNbrUlInit TB.TotNbrUl.1 TB.ErrTotNbrUl.1 TB.ResidualErrNbrUl") == [3, 4, 2, 1]
    assert m.value("DRB.PacketLossRateUl", *whole) == round(1e6 / 3)


# -------------------------------------------------------------------------------------- against the simulation's record
FLOWS = {"web": 9, "voice": 1, "up": (9, Slice(1, 7)), "say": 1}


@pytest.fixture(scope="module")
def busy():
    """Three phones with four flows in a TDD cell with errors, and a second of silence for the last retransmissions."""
    T = 1.5
    t = Packets.concat([cbr("web", range(3), 12, 1.0), cbr("voice", range(3), 0.08, 1.0, size=100, start=0.003),
                        cbr("up", range(3), 3, 1.0, "UL"),
                        cbr("say", range(2), 0.08, 1.0, "UL", size=100, start=0.007)])
    args = dict(n_users=3, duration=T, dl_bits=[9000, 5000, 3000], ul_bits=4000, stack=dict(record=True))
    b = ProtocolBench(t, FLOWS, meter=Meter(), **args)
    return b, b.run(), ProtocolBench(t, FLOWS, **args).run()


def test_nothing_changes(busy):
    b, r, without = busy
    for d in ("DL", "UL"):
        a, c = r.driver.packets(d), without.driver.packets(d)
        assert all(np.array_equal(a[k], c[k], equal_nan=k != "names") for k in a)


def test_volumes(busy):
    """Every block has arrived in the end, so the meter has counted what the record holds."""
    b, r, _ = busy
    m = b.meter
    assert m.value("TB.ResidualErrNbrDl") == m.value("TB.ResidualErrNbrUl") == 0
    for d, x in (("DL", "Dl"), ("UL", "Ul")):
        mac = rlc = 0
        for u in range(3):
            for i, bearer in enumerate(r.driver.bearers):
                pdus = _sdus(r, d, 4 + i, user=u)
                data = [p for p in pdus if bearer.mode == "UM" or p[0] & 0x80]
                a = sum(map(len, pdus))
                c = sum(len(p) - decode_header(p, bearer.mode, bearer.rlc.sn_bits)["size"] for p in data)
                mac, rlc = mac + a, rlc + c
                of = dict(user=u, five_qi=bearer.qos.value, slice=bearer.slice)
                assert m.value(f"DRB.MacSduTransmittedVolume{d}", **of) == round(8e-3 * a)
                assert m.value(f"DRB.RlcSduTransmittedVolume{d}", **of) == round(8e-3 * c)
        assert m.value(f"DRB.RlcSduTransmittedVolume{d}") == round(8e-3 * rlc)
        assert m.value(f"DRB.MacSduTransmittedVolume{d}", slice=1) == round(8e-3 * mac)
        assert m.value(f"RRU.Prb{x}") == math.floor(100 * r.use[d]) == math.floor(100 * b.used[d][0] / b.avail[d][0])
        assert m.slots[d].sum() == 16 * b.used[d][0]
        assert m.value(f"RRU.PrbAvail{x}") == 272
    assert m.value("DRB.PdcpSduVolumeDL", five_qi=9) == round(8e-3 * 3 * 1000 * 1501)
    assert m.value("DRB.PdcpSduVolumeUL", five_qi=1) == round(8e-3 * 2 * 100 * 101)


def test_blocks(busy):
    b, r, _ = busy
    m = b.meter
    new = Counter(e[1] for e in r.driver.log)
    assert (m.value("TB.TotNbrDlInitial"), m.value("TB.TotNbrUlInit")) == (new["DL"], new["UL"])
    for first, bad, every, wrong in (("TB.TotNbrDlInitial", "TB.IntialErrNbrDl", "TB.TotNbrDl.1", "TB.ErrTotNbrDl.1"),
                                     ("TB.TotNbrUlInit", "TB.ErrNbrUlInitial", "TB.TotNbrUl.1", "TB.ErrTotNbrUl.1")):
        n, x, a, w = (m.value(k) for k in (first, bad, every, wrong))
        assert a - n == w and abs(x / n - 0.1) < 4 * math.sqrt(0.09 / n)              # every failed one is repeated
        assert sum(m.value(first, user=u) for u in range(3)) == n
    assert m.value("ScheduledTxTimeDl") == 500 * np.count_nonzero(m.slots["DL"][:, 0])
    assert m.value("ScheduledTxTimeDl", user=0) < m.value("ScheduledTxTimeDl")
    assert m.value("TB.TotNbrDlInitial.Qpsk") == 0                                    # this radio knows no modulation


def test_series(busy):
    b, r, _ = busy
    m = b.meter
    t, v = m.series("DRB.RlcSduTransmittedVolumeDL", user=1)
    assert np.allclose(t, 0.1 * np.arange(1, 16))
    assert abs(v.sum() - m.value("DRB.RlcSduTransmittedVolumeDL", user=1)) < 8        # every value is rounded
    t, v = m.series("DRB.AirIfDelayDl")
    assert np.isnan(v[-1]) and v[0] > 5
    with pytest.raises(ValueError, match="nothing was kept"):
        m.value("RRU.PrbDl", 0.05, 0.15)


def test_active_phones():
    """A packet of 1250 bytes every 20 ms takes two slots of 1 ms: a tenth of the time."""
    b = scripted(cbr("voice", range(2), 0.5, 8.0, size=1250), {"voice": 1}, T=8.0, users=2)
    b.run()
    m = b.meter
    assert all(abs(m.value("DRB.MeanActiveUeDl", user=u, five_qi=1) - 1.5) <= 1 for u in (0, 1))
    assert 2 <= m.value("DRB.MeanActiveUeDl") <= 4 and m.value("DRB.MaxActiveUeDl") == 2
    assert m.value("DRB.MeanActiveUeUl") == 0 and m.value("RRC.ConnMean") == 2


def test_dropped_packets():
    """Twice as much as fits: what waits longer than the discard timer is thrown away."""
    b = scripted(cbr("voice", (0,), 20, 2.0, size=1250), {"voice": 1}, T=2.0)
    r = b.run()
    came = np.count_nonzero(r.driver.packets("DL")["t"] <= 1.999)                     # until the last slot
    dropped = r.driver.stacks[0].pdcp["DL"][4].stats["discarded"]
    assert dropped > 800 and b.meter.value("DRB.PdcpPacketDropRateDl") == round(1e6 * dropped / came)


def test_wrong_use():
    m = Meter()
    ProtocolBench(cbr("web", (0,), 1, 0.2, size=60000), {"web": 9}, duration=0.2, meter=m).run()
    with pytest.raises(ValueError, match="unknown"):
        m.value("DRB.Nonsense")
    with pytest.raises(ValueError):
        Meter(sampling=0.2)
    assert m.value("PEE.AvgPower", user=0) is None and m.value("TB.TotNbrDl.1", five_qi=9) is None
    assert m.value("CARR.PDSCHMCSDist") is None and m.value("RRU.PrbDl", bins=(1, 1, 1)) is None
    assert m.value("DRB.UEThpDl_Filter") == m.value("DRB.UEThpDl") > 0
    for x in measurements().values():
        assert x.source.startswith(("TS 28.552 Clause 5.1.", "TS 104 300 Clause 7.10.")) and x.text and x.unit


# -------------------------------------------------------------------------------------------- connections and handovers
def test_connections():
    """Phones that connect, are suspended and come back, against the messages on the air."""
    T = 6.0
    t = Packets.concat([packets("up", [0.2, 2.5], 0, 200, "UL"), packets("down", [0.4, 4.5], 1, 200)])
    control = ControlConfig(inactivity=1.0, paging_cycle=0.32)
    b = ProtocolBench(t, {"up": 9, "down": 9}, 2, T, meter=Meter(period=0.5), control=control, seed=3)
    r = b.run()
    m, names = b.meter, Counter(s.name for s in r.messages())
    assert names["rrcSetupRequest"] == names["rrcResumeRequest"] == 2
    assert values(m, (0.0, T), "RRC.ConnEstabAtt.sum RRC.ConnEstabAtt.mo-Data RRC.ConnEstabAtt.mt-Access") == [2, 1, 1]
    assert values(m, (0.0, T), "RRC.ConnEstabSucc.sum RRC.ResumeAtt") == [2, 2]
    assert values(m, (0.0, T), "RRC.ResumeSucc RRC.ResumeSucc.mt-Access") == [2, 1]
    assert m.value("RRC.ResumeAtt", 0.0, 2.0) == 0 and m.value("RRC.ResumeAtt", 2.0, 4.0, user=0) == 1
    assert m.value("RRC.RelWithoutSuspendConfig") == m.value("RRC.ConnEstabFailCause.NoReply") == 0
    assert m.value("RACH.PreambleACell", 0.0, 2.0) == round(sum(c.preambles for c in r.connections()[:2]) / 2)
    on = sum(min(c.ended or T, T) - c.connected for c in r.connections()) / T          # connected phones on average
    assert abs(np.mean([(s == 2).sum() for _, _, s, _, _ in m.samples]) - on) < 0.1
    assert m.value("RRC.ConnMax") == 2 and m.value("RRC.InactiveConnMax", 4.0, 4.5) == 2
    assert values(m, (0.0, 0.0 + 0.5), "RRC.InactiveConnMean RRC.InactiveConnMax") == [0, 0]
    # without suspension
    b = ProtocolBench(packets("up", [0.2], 0, 200, "UL"), {"up": 9}, 1, 2.0, meter=Meter(period=0.5),
                      control=ControlConfig(inactivity=0.5, suspend=False))
    b.run()
    assert b.meter.value("RRC.RelWithoutSuspendConfig") == 1 and b.meter.value("RRC.InactiveConnMax") == 0


def ramp(*points, T):
    t, x = zip(*points)
    return np.interp(np.arange(round(T / 0.01)) * 0.01, t, x)


def drive(cells, levels, meter, **kw):
    T = len(levels[0]) * 0.01
    t = Packets.concat([packets("hello", [0.05], u, 100, "UL") for u in range(len(levels))]
                       + [cbr("x", range(len(levels)), 1, T - 0.2, start=0.1, size=1250)])
    return DriveTest(cells, t, {"hello": 9, "x": 9}, len(levels), T, traces=[RadioTrace(np.asarray(x)) for x in levels],
                     control=ControlConfig(inactivity=math.inf), meter=meter, **kw)


MOVES = "MM.HoPrepInterReq MM.HoPrepInterSucc MM.HoExeInterReq MM.HoExeInterSucc MM.HoExeIntraReq MM.HoExeIntraSucc"
CARRIERS = "MM.HoExeIntraFreqReq MM.HoExeIntraFreqSucc MM.HoExeInterFreqReq MM.HoExeInterFreqSucc"


def test_handovers():
    """There and back between two cells: of two base stations, of one, and on two carriers."""
    T = 12.0
    way = ramp((0, -80), (1.5, -80), (5.5, -100), (6.5, -100), (10.5, -80), (12, -80), T=T)
    levels = [np.c_[way, -180 - way]]
    for other, moves, carriers in ((dict(identity=0x20), [1, 1, 1, 1, 0, 0], [1, 1, 0, 0]),
                                   (dict(identity=0x11), [0, 0, 0, 0, 1, 1], [1, 1, 0, 0])):
        m = Meter(period=0.5)
        r = drive([NrCell(pci=1, identity=0x10), NrCell(pci=2, **other)], levels, m).run()
        assert [(x.source, x.target) for x in r.moves()] == [(1, 2), (2, 1)]
        for c in (0, 1):
            assert values(m, (0.0, T), MOVES, cell=c) == moves and values(m, (0.0, T), CARRIERS, cell=c) == carriers
        assert m.value("MM.HoResAlloInterSucc", cell=1, stop=6.0) == moves[0]
        assert m.value("MM.HoResAlloInterSucc", cell=0, stop=6.0) == 0
        assert m.events[1, -1, "RACH.PreambleDedCell"] == m.events[0, -1, "RACH.PreambleDedCell"] == 1
    m, T = Meter(period=0.5), 11.0
    cells = [NrCell(pci=1, identity=0x10), NrCell(pci=2, identity=0x20, fc=2.6e9, prbs=106, band=41)]
    far = np.c_[ramp((0, -90), (2, -90), (10, -116), T=T), np.full(1100, -100.0)]
    drive(cells, [far], m).run()
    assert values(m, (0.0, T), CARRIERS, cell=0) == [0, 0, 1, 1]
    assert values(m, (0.0, T), "RRU.PrbAvailDl", cell=1) == [104] and m.value("RRU.PrbAvailDl", cell=0) == 272


def test_failed_handover():
    """The serving cell fades so fast that the command does not arrive any more; the phone turns up in the other
    cell."""
    T = 5.0
    way = ramp((0, -80), (2, -80), (3, -100), (5, -100), T=T)
    m = Meter(period=0.5)
    r = drive([NrCell(pci=1, identity=0x10), NrCell(pci=2, identity=0x20)], [np.c_[way, -180 - way]], m).run()
    assert [x.kind for x in r.moves()] == ["reestablishment"]
    assert m.value("RRC.ReEstabAtt", cell=1) == m.value("RRC.ReEstabSuccWithUeContext", cell=1) == 1
    assert m.value("MM.HoExeInterReq", cell=0) == m.value("MM.HoExeInterFail.RetrUeCtxtReq", cell=0) == 1
    assert values(m, (0.0, T), "MM.HoExeInterSucc MM.HoExeInterFail.HoExeSupTimer RRC.ReEstabFallbackToSetupAtt") \
        == [0, 0, 0]


# ------------------------------------------------------------------------------------------------------ radio and power
def test_reported_levels():
    n = 200
    m = Meter()
    r = drive([NrCell(pci=1, identity=0x10), NrCell(pci=2, identity=0x20)],
              [np.c_[np.full(n, -80.0), np.full(n, -95.0)]], m, load=[0.5, 1.0]).run()
    assert m.value("L1M.DL-SS-RSRP.SSB", 1.0) == pytest.approx(rsrp_index(-80.0), abs=1.5)
    assert m.value("L1M.DL-SS-SINR.SSB", 1.0) == pytest.approx(sinr_index(r.sinr_db(0)[-1]), abs=0.01)
    assert m.value("L1M.DL-SS-RSRP.SSB", 1.0, cell=1) is None
    assert [sinr_index(x) for x in (-23.1, -23, -22.6, 39.9, 40)] == [0, 1, 1, 126, 127]    # TS 38.133
    dist = {(k, t, z): v for k in range(1, 9) for t in range(1, 5) for z in range(1, 33)
            if (v := m.value("CARR.PDSCHMCSDist", bins=(k, t, z)))}
    assert sum(dist.values()) == m.slots["DL"].sum() and all(k[:2] == (1, 1) for k in dist)
    parts = [m.value(f"TB.TotNbrDlInitial.{q}") for q in ("Qpsk", "16Qam", "64Qam", "256Qam")]
    assert sum(parts) == m.value("TB.TotNbrDlInitial") > 0


def test_power():
    """An empty cell, one that sleeps for half of the time, and one with traffic, by the model of TR 38.864."""
    n, model = 200, PowerModel()
    m = Meter(period=0.5, watts=10.0)
    idle = [np.c_[np.full(n, -80.0), np.full(n, -200.0)]]
    r = drive([NrCell(pci=1, identity=0x10), NrCell(pci=2, identity=0x20)], idle, m,
              actions=[(1.0, lambda test: test.sleep(1))]).run()
    slots = round(1.0 / r.driver.clock.slot_s)
    kinds = np.array(list("DDDSU"))[np.arange(slots) % 5][:, None]
    empty = energy(dict(dl_prb=np.zeros((slots, 1)), ul_prb=np.zeros((slots, 1)), n_prb=272, slot_s=0.5e-3,
                        special=[(11, 1, 2)]), kinds, model, CommonSignals(n_ssb=1), fc=3.5e9).total / 1000
    assert m.power(1, 0.0, 1.0) == pytest.approx(empty) and empty > 2
    asleep = float(model.idle(1000.0)[0]) / 1000                                      # with the way into sleep and back
    assert m.power(1, 1.0, 2.0) == pytest.approx(asleep) and asleep < empty / 2
    assert m.power(0) > empty
    assert m.value("PEE.AvgPower", 0.0, 1.0, cell=1) == pytest.approx(10 * empty)
    assert m.value("PEE.Energy", cell=1) == pytest.approx(2 / 3.6e6 * 10 * m.power(1))
    assert m.value("RRU.PrbAvailDl", 1.0, cell=1) == 0 and m.value("RRU.PrbDl", 1.0, cell=1) is None
    assert m.value("RRU.PrbAvailDl", 0.5, 1.5, cell=1) == 136
