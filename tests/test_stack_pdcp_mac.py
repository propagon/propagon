"""Tables, security, PDCP, SDAP and MAC of the protocol stack, with test
sequences of TS 38.523-1 V19.7.0."""
import math

import numpy as np
import pytest

from propagon.stack import mac
from propagon.stack.mac import LCID, LogicalChannel, UeMac, UeMacConfig, UplinkView
from propagon.stack.pdcp import PdcpConfig, PdcpEntity, Security
from propagon.stack.rlc import RlcAM, RlcConfig, RlcUM, encode_status
from propagon.stack.sdap import SdapEntity
from propagon.stack.security import nea2, nia2
from propagon.stack.tables import bsr_index, bsr_value, five_qi, l2_tables


# -------------------------------------------------------------- tables, security
def test_buffer_size_levels():
    for bits, n in ((5, 32), (8, 255)):
        for i in range(1, n - 1):
            v = bsr_value(i, bits)
            assert bsr_index(v, bits) == i and bsr_index(v + 1, bits) == i + 1
        assert bsr_index(0, bits) == 0 and bsr_index(10**9, bits) == n - 1
    assert bsr_value(4, 5) == 28                                      # the row the conformance test uses


def test_five_qi():
    q = five_qi(1)
    assert q.gbr and q.pdb_s == pytest.approx(0.1) and q.per == pytest.approx(1e-2)
    assert not five_qi(9).gbr and five_qi(9).per == pytest.approx(1e-6)
    with pytest.raises(ValueError):
        five_qi(250)


def test_security_vectors_of_ts_33_401():
    sec = l2_tables()["security"]
    assert len(sec["eea2"]) == 6 and len(sec["eia2"]) == 8
    b = bytes.fromhex
    for v in sec["eea2"]:
        assert nea2(b(v["key"]), int(v["count"], 16), v["bearer"], v["direction"], b(v["plaintext"]),
                    v["length"]).hex() == v["result"][:2 * math.ceil(v["length"] / 8)]
    for v in sec["eia2"]:
        assert nia2(b(v["key"]), int(v["count"], 16), v["bearer"], v["direction"], b(v["plaintext"]),
                    v["length"]).hex() == v["result"]


# --------------------------------------------------------------------------- PDCP
def pdu(sn, data=None):
    return bytes([0x80 | sn >> 16, (sn >> 8) & 255, sn & 255]) + (data or bytes([sn & 255]))


def test_pdcp_reordering_7_1_3_5_4():
    e = PdcpEntity(PdcpConfig(t_reordering=0.75))
    d = lambda sn: bytes([sn & 255])
    assert e.receive(pdu(131072), 0) == []                            # outside of the window
    assert e.receive(pdu(1), 1.0) == [] and e.receive(pdu(2), 1.0) == []
    assert e.receive(pdu(0), 1.1) == [d(0), d(1), d(2)]
    assert e.t_reordering == math.inf
    assert e.receive(pdu(4), 2.0) == [] and e.receive(pdu(7), 2.1) == []
    assert e.receive(pdu(3), 2.1) == [d(3), d(4)]                     # restarts the timer
    assert e.tick(2.84) == [] and e.tick(2.86) == [d(7)]
    assert e.stats["lost"] == 2
    assert e.receive(pdu(5), 2.9) == []                               # too late
    assert e.receive(pdu(9), 3.0) == [] and e.tick(3.76) == [d(9)]


def test_pdcp_out_of_order_delivery():
    e = PdcpEntity(PdcpConfig(out_of_order=True, t_reordering=0.1))
    assert e.receive(pdu(1), 0) == [b"\1"] and e.receive(pdu(1), 0) == []
    assert e.receive(pdu(0), 0) == [b"\0"] and e.rx_deliv == 2
    assert e.receive(pdu(4), 0) == [b"\4"] and e.tick(0.2) == [] and e.rx_deliv == 5


def test_pdcp_discard_7_1_3_5_1():
    e = PdcpEntity(PdcpConfig(discard_timer=0.5))
    for n in (46, 62, 78):
        e.submit(bytes(n), 0.0)
    e.tick(0.5)
    for n in (94, 110):
        e.submit(bytes(n), 0.6)
    a, b = e.next_pdu(0.7), e.next_pdu(0.7)
    assert (len(a), len(b), e.next_pdu(0.7)) == (97, 113, None)
    assert a[:3] == b"\x80\0\0" and b[:3] == b"\x80\0\1"              # no gap in the numbering
    assert e.stats["discarded"] == 3 and e.data_volume() == 0


@pytest.mark.parametrize("bits,srb", [(12, False), (18, False), (12, True)])
def test_pdcp_wraps_and_protects(bits, srb):
    keys = Security(bytes(range(16)), bytes(range(16, 32)), bearer=3)
    cfg = PdcpConfig(sn_bits=bits, srb=srb, security=keys, t_reordering=math.inf)
    ue, gnb = PdcpEntity(cfg, uplink=True), PdcpEntity(cfg)
    ue.tx_next = gnb.rx_next = gnb.rx_deliv = (3 << bits) - 2         # the SN wraps, the HFN counts on
    for i in range(4):
        ue.submit(b"packet %d" % i)
        p = ue.next_pdu(0)
        assert b"packet" not in p
        assert gnb.receive(bytes([*p[:-1], p[-1] ^ 1]), 0) == []      # tampered
        assert gnb.receive(p, 0) == [b"packet %d" % i]
        assert gnb.receive(p, 0) == []                                # replay
    assert gnb.stats["integrity_failures"] == 4
    assert gnb.rx_deliv == (3 << bits) + 2


def test_pdcp_status_report_and_recovery():
    a, b = PdcpEntity(PdcpConfig(), acknowledged=True), PdcpEntity(PdcpConfig(t_reordering=math.inf), uplink=True)
    for i in range(12):
        a.submit(bytes([i]))
    p = [a.next_pdu(0) for _ in range(12)]
    got = [x for i in (0, 1, 3, 4, 11) for x in b.receive(p[i], 0)]
    b.send_status_report()
    r = b.next_pdu(0)
    # first missing COUNT 2, then the bitmap of 3 ... 11
    assert r == bytes([0, 0, 0, 0, 2, 0b11000000, 0b10000000])
    a.receive(r, 0)
    assert sorted(a.unacked) == [2, 5, 6, 7, 8, 9, 10]
    a.recover()
    while (q := a.next_pdu(0)) is not None:
        got += b.receive(q, 0)
    assert got == [bytes([i]) for i in range(12)]
    assert b.receive(b"", 0) == [] and b.receive(b"\x80", 0) == []


def test_pdcp_over_rlc_am_acknowledges():
    p = PdcpEntity(PdcpConfig(), acknowledged=True)
    r = RlcAM(RlcConfig(), source=p, on_ack=p.acknowledge)
    for i in range(3):
        p.submit(bytes(50))
    polls = [r.pull(60, 0)[0] >> 6 & 1 for _ in range(3)]
    assert polls == [0, 0, 1] and len(p.unacked) == 3
    r.receive(encode_status(2, [], 12), 0)
    assert list(p.unacked) == [2]


# --------------------------------------------------------------------------- SDAP
def test_sdap():
    gnb = SdapEntity({1: "voice", 5: "web"}, default="web")
    ue = SdapEntity({1: "voice"}, default="web", uplink=True)
    assert gnb.pack(5, b"x", rdi=True, rqi=True) == ("web", bytes([0xC5]) + b"x")
    assert ue.unpack("voice", gnb.pack(5, b"x", rdi=True, rqi=True)[1]) == (5, b"x")
    assert ue.mapping[5] == "voice" and ue.rqi == [5]                 # reflective mapping
    assert ue.markers == [("web", bytes([5]))]
    assert gnb.unpack("web", ue.markers[0][1]) == (5, None)
    assert ue.pack(5, b"y") == ("voice", bytes([0x85]) + b"y")
    assert SdapEntity({}, default="d", headers=False).pack(7, b"z") == ("d", b"z")
    with pytest.raises(ValueError):
        SdapEntity({}).pack(3, b"")


# ---------------------------------------------------------------------- MAC PDUs
@pytest.mark.parametrize("uplink", [False, True])
def test_mac_pdu_round_trip(uplink):
    rng = np.random.default_rng(1)
    for size in [1, 2, 3, 257, 258, 259, 260, 5000]:
        sdus, room = [], size
        while (n := mac.sdu_room(room)) > 0 and rng.random() < 0.8:
            s = rng.bytes(int(rng.integers(1, n + 1)))
            sdus.append((int(rng.integers(1, 33)), s))
            room -= len(s) + (2 if len(s) < 256 else 3)
        ces = [(LCID.SHORT_BSR, b"\x21")] if uplink and room > 1 else []
        p = mac.encode_mac_pdu(size, sdus, ces, uplink)
        assert len(p) == size
        assert mac.decode_mac_pdu(p, uplink) == (sdus, ces, room - 2 * len(ces))
    for room in range(3, 600):                                        # the largest SDU always fits
        n = mac.sdu_room(room)
        assert n + (2 if n < 256 else 3) <= room
    with pytest.raises(ValueError):
        mac.encode_mac_pdu(5, [(4, bytes(4))])
    with pytest.raises(ValueError):
        mac.decode_mac_pdu(bytes([4, 9, 0]))


def test_bsr_formats():
    assert mac.encode_bsr(LCID.SHORT_BSR, {2: 28}) == bytes([2 << 5 | 4])
    assert mac.decode_bsr(LCID.SHORT_BSR, bytes([2 << 5 | 4])) == {2: 28}
    b = mac.encode_bsr(LCID.LONG_BSR, {6: 500, 1: 0})
    assert b[0] == 1 << 6 | 1 << 1 and b[1] == 0
    d = mac.decode_bsr(LCID.LONG_BSR, b)
    assert d[1] == 0 and 500 <= d[6] < 560
    b = mac.encode_bsr(LCID.LONG_TRUNCATED_BSR, {6: 500}, present=[1, 6])
    assert len(b) == 2 and mac.decode_bsr(LCID.LONG_TRUNCATED_BSR, b) == {1: None, 6: None}


# ------------------------------------------------------- logical channel sequences
def am_channel(lcid, priority, group):
    return LogicalChannel(lcid, RlcAM(RlcConfig(sn_bits=18, t_poll_retransmit=9)), group, priority, pbr=0.0)


@pytest.mark.parametrize("n,grant,t1,t2,expect", [
    ((13, 25, 50), 1153, 0.020, 0.5, (4160, 8000, 16000)),
    ((13, 25, 50), 576, 0.020, 0.7, (4160, 8000, 7790)),
    ((7, 50, 50), 1153, 0.020, 0.5, (2240, 10435, 16000)),
    ((104, 25, 50), 1153, 0.010, 0.5, (33350, 8000, 16000))])
def test_prioritization_7_1_1_3_2(n, grant, t1, t2, expect):
    ch = [LogicalChannel(4 + i, RlcUM(RlcConfig("UM")), 0, 6 + i, pbr=8000 * 2**i, bsd=0.1) for i in range(3)]
    for c, k in zip(ch, n):
        for _ in range(k):
            c.rlc.submit(bytes(320))
    got = dict.fromkeys((4, 5, 6), 0)
    for k in range(round(t2 / t1)):
        sdus, _ = mac.prioritize(ch, grant - 2, 0.15 + k * t1)
        for lcid, s in sdus:
            got[lcid] += len(s)
    for g, e in zip(got.values(), expect):
        assert g == pytest.approx(e, rel=0.10)


def test_regular_bsr_7_1_1_3_4():
    ch = [am_channel(4, 8, 2), am_channel(5, 7, 2), am_channel(6, 6, 1)]
    ue = UeMac(ch, UeMacConfig(periodic_bsr_timer=math.inf, retx_bsr_timer=0.32))

    def report(t, size=5):
        sdus, ces, _ = mac.decode_mac_pdu(ue.build(size, t), uplink=True)
        assert not sdus
        return ces[0]

    ch[0].rlc.submit(bytes(12))
    ch[0].rlc.submit(bytes(12))
    ue.tick(0)
    lcid, b = report(0)
    assert lcid == LCID.SHORT_BSR and b[0] >> 5 == 2 and b[0] & 31 >= 4
    ue.tick(0.3)
    assert not ue.scheduling_request(0.3)
    ue.tick(0.32)                                                     # retxBSR-Timer
    assert ue.scheduling_request(0.32)
    assert report(0.33) == (lcid, b)
    ch[1].rlc.submit(bytes(12))                                       # higher priority, same group
    ue.tick(0.4)
    assert ue.scheduling_request(0.4)
    lcid, b = report(0.4)
    assert lcid == LCID.SHORT_BSR and b[0] >> 5 == 2 and b[0] & 31 >= 5
    ch[2].rlc.submit(bytes(5))
    ch[2].rlc.submit(bytes(5))
    ue.tick(0.5)
    assert ue.scheduling_request(0.5)
    lcid, b = report(0.5)
    assert lcid == LCID.LONG_BSR and b[0] == 0b110 and b[1] >= 1 and b[2] >= 5
    ue.tick(0.9)
    assert ue.scheduling_request(0.9)
    sdus, ces, _ = mac.decode_mac_pdu(ue.build(76, 0.9), uplink=True)
    assert sorted((i, len(s) + 2) for i, s in sdus) == [(4, 17), (4, 17), (5, 17), (6, 10), (6, 10)]
    assert len(ces) == 1 and not ue.sr_pending


def test_padding_bsr_7_1_1_3_5():
    ch = [am_channel(4, 7, 2), am_channel(5, 6, 1)]
    ue = UeMac(ch, UeMacConfig(periodic_bsr_timer=math.inf))
    for _ in range(3):
        ch[1].rlc.submit(bytes(10))
    ch[0].rlc.submit(bytes(9))
    ue.tick(0)
    assert ue.scheduling_request(0)
    sizes = [(5, None, LCID.LONG_BSR), (17, 5, LCID.SHORT_TRUNCATED_BSR), (19, 5, LCID.LONG_TRUNCATED_BSR),
             (17, 5, LCID.SHORT_BSR), (20, 4, LCID.LONG_BSR)]
    out = []
    for size, sdu, kind in sizes:
        sdus, ces, _ = mac.decode_mac_pdu(ue.build(size, 0), uplink=True)
        assert [i for i, _ in sdus] == ([sdu] if sdu else [])
        assert [i for i, _ in ces] == [kind]
        out.append(ces[0][1])
    assert out[1][0] >> 5 == 1 and out[1][0] & 31 > 0
    assert out[2][0] == 0b110 and out[2][1] > 0
    assert out[3][0] >> 5 == 2 and out[3][0] & 31 > 0
    assert out[4] == b"\0"


def test_periodic_bsr_and_sr_limits():
    ch = [am_channel(4, 7, 2)]
    ue = UeMac(ch, UeMacConfig(periodic_bsr_timer=0.01, sr_prohibit_timer=0.004, sr_trans_max=3))
    ch[0].rlc.submit(bytes(5000))
    t = [k * 1e-3 for k in range(12) if ue.tick(k * 1e-3) or ue.scheduling_request(k * 1e-3)]
    assert t == pytest.approx([0, 0.004, 0.008]) and ue.stats["sr_failures"] == 0
    ue.build(100, 0.012)
    assert ue.stats["bsr_regular"] == 1
    ue.tick(0.021)
    assert ue.bsr is None
    ue.tick(0.022)
    assert ue.bsr == "periodic" and not ue.scheduling_request(0.022)
    ue.build(100, 0.022)
    assert ue.stats["bsr_periodic"] == 1


def test_demand_counts_only_what_can_be_sent():
    """A STATUS PDU held back by t-StatusProhibit and new data behind a full
    window must not attract grants."""
    pdcp = PdcpEntity(PdcpConfig(12), acknowledged=True)
    rlc = RlcAM(RlcConfig("AM", 12, t_status_prohibit=0.01, t_reassembly=0.02), pdcp)
    ch = LogicalChannel(4, rlc)
    poll = bytes([0xC0, 0]) + bytes(20)
    rlc.receive(poll, 0.0)
    assert ch.demand(0.0) == 3 + 8 and rlc.pull(100, 0.0) is not None
    rlc.receive(bytes([0xC0, 1]) + bytes(20), 0.001)
    assert ch.demand(0.001) == 0 and rlc.pieces() == 1               # it still waits
    assert ch.demand(0.010) == 3 + 8
    for i in range(rlc.window + 1):
        pdcp.submit(bytes(10), 0.0)
        rlc.pull(100, 0.02)
    rlc.pull(100, 0.02)
    assert rlc.stalled() and pdcp.queued > 0 and ch.demand(0.02) == 0


def test_uplink_view():
    v = UplinkView(sr_grant=100, margin=0.0)
    v.request()
    assert v.bytes == 100
    a = v.granted(100)
    b = v.granted(500)
    assert v.bytes == 0
    v.report(b, {0: 2000})
    assert v.bytes == 2016                                            # 16 bytes for headers
    v.report(a, {0: 9000})                                            # HARQ delivered the older PDU later
    assert v.bytes == 2016
    v.granted(600)
    c = v.granted(400)
    v.report(c - 1, {0: 1500})
    assert v.bytes == 1116
    v.report(c, {0: 0})
    assert v.bytes == 0 and v.since is None
