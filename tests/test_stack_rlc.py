"""RLC against the test sequences of TS 38.523-1 V19.7.0 and over random
lossy links."""
import math

import numpy as np
import pytest

from propagon.stack.rlc import (Nack, RlcAM, RlcConfig, RlcTM, RlcUM, decode_header, decode_status, encode_status,
                                make_rlc)


def am_pdu(sn, data, poll=0, si=0, so=None, bits=12):
    b0 = 0x80 | poll << 6 | si << 4
    h = bytes([b0 | sn >> 8, sn & 255]) if bits == 12 else bytes([b0 | sn >> 16, (sn >> 8) & 255, sn & 255])
    return h + (b"" if so is None else so.to_bytes(2, "big")) + data


def um_pdu(sn, data, si, so=None):
    return bytes([si << 6 | sn >> 8, sn & 255]) + (b"" if so is None else so.to_bytes(2, "big")) + data


def head(p, bits=12):
    return decode_header(p, "AM", bits)


def status_at(e, t, size=100):
    """The STATUS PDU the entity sends at ``t`` (decoded), or None."""
    e.tick(t)
    p = e.pull(size, t)
    assert p is None or not p[0] & 0x80
    return None if p is None else decode_status(p, e.cfg.sn_bits)


# --------------------------------------------------------------------- formats
@pytest.mark.parametrize("bits", [12, 18])
def test_status_round_trip(bits):
    top = (1 << bits) - 1
    nacks = [Nack(3), Nack(7, 4), Nack(20, 1, 5, 99), Nack(30, 3, 7, 65535), Nack(top)]
    pdu = encode_status(top - 1, nacks, bits)
    assert decode_status(pdu, bits) == (top - 1, nacks)
    assert len(pdu) == 3 + 5 * (2 if bits == 12 else 3) + 2 * 4 + 2
    with pytest.raises(ValueError):
        decode_status(pdu[:-1], bits)


def test_status_layout():
    # Figure 6.2.2.5-1: D/C CPT ACK_SN | ACK_SN | E1 R*7
    assert encode_status(0x0ABC, [], 12) == bytes([0x0A, 0xBC, 0x00])
    assert encode_status(5, [Nack(3)], 12) == bytes([0, 5, 0x80, 0x00, 0x30])


def test_config_checks():
    with pytest.raises(ValueError):
        RlcConfig("UM", sn_bits=18)
    with pytest.raises(ValueError):
        RlcConfig("XM")
    assert isinstance(make_rlc(RlcConfig("TM")), RlcTM)


def test_tm():
    e = RlcTM(RlcConfig("TM"))
    e.submit(b"abc")
    assert e.pull(2, 0) is None and e.data_volume() == 3
    assert e.pull(3, 0) == b"abc" and e.receive(b"xy", 0) == [b"xy"]


# --------------------------------------------------------------- UM sequences
def test_um_segmentation_numbering_7_1_2_2_4():
    tx, rx = RlcUM(RlcConfig("UM")), RlcUM(RlcConfig("UM"))
    for k in range(4097):
        sdu = bytes([k & 255] * 10)
        tx.submit(sdu)
        a, b = tx.pull(7, 0), tx.pull(9, 0)
        ha, hb = decode_header(a, "UM", 12), decode_header(b, "UM", 12)
        assert (ha["si"], ha["sn"], hb["si"], hb["sn"], hb["so"]) == (1, k % 4096, 2, k % 4096, 5)
        assert rx.receive(a, 0) == [] and rx.receive(b, 0) == [sdu]


def test_um_window_and_reassembly_timer_7_1_2_2_5():
    e, w = RlcUM(RlcConfig("UM", t_reassembly=0.1)), 2048
    seg = [bytes([i] * 7) for i in range(9)]
    end = [bytes([i] * 5) for i in range(9)]
    out = {}

    def rx(t, sn, i, last):
        e.tick(t)
        return e.receive(um_pdu(sn, end[i], 2, 7) if last else um_pdu(sn, seg[i], 1), t)

    rx(0.00, 0, 1, False)
    rx(0.02, 1, 2, False)
    out[2] = rx(0.04, 1, 2, True)
    rx(0.06, w, 5, False)                                             # moves the window past SN 0
    out[5] = rx(0.08, w, 5, True)
    assert out == {2: [seg[2] + end[2]], 5: [seg[5] + end[5]]}
    assert rx(0.16, 0, 1, True) == []                                 # SDU 1 was dropped
    rx(1.2, 5, 3, False)
    assert rx(1.4, 5, 3, True) == []                                  # t-Reassembly expired
    rx(2.5, 8, 6, False)
    assert rx(2.5, 8, 6, True) == [seg[6] + end[6]]


# --------------------------------------------------------------- AM sequences
@pytest.mark.parametrize("bits", [12, 18])
def test_am_window_7_1_2_3_5(bits):
    e = RlcAM(RlcConfig(sn_bits=bits, t_poll_retransmit=10.0))
    w = e.window
    for i in range(w + 1):
        e.submit(i.to_bytes(4, "big"))
    for i in range(w):
        h = head(e.pull(20, 0), bits)
        assert h["sn"] == i and h["poll"] == (i == w - 1)
    assert e.pull(20, 0) is None and e.stalled()
    e.receive(encode_status(w, [], bits), 0.1)
    h = head(e.pull(20, 0.1), bits)
    assert (h["sn"], h["poll"]) == (w, 1)


def test_am_receive_window_7_1_2_3_5():
    e = RlcAM(RlcConfig())
    w = e.window
    for i in range(w + 1):
        assert e.receive(am_pdu(i, b"data"), 0) == [b"data"]
    assert e.receive(am_pdu((2 * w + 1) % 4096, b"old!", poll=1), 0) == []           # outside of the window
    assert status_at(e, 0) == (w + 1, [])
    assert e.receive(am_pdu(w + 1, b"new!", poll=1), 0) == [b"new!"]
    assert status_at(e, 0) == (w + 2, [])


def test_am_polling_7_1_2_3_6():
    sdu = bytes(122)
    e = RlcAM(RlcConfig(sn_bits=18, t_poll_retransmit=0.4, poll_pdu=256, poll_byte=25_000))
    for _ in range(4):
        e.submit(sdu)
    p = [head(e.pull(125, 0.02 * i), 18) for i in range(4)]
    assert [h["poll"] for h in p] == [0, 0, 0, 1]
    e.tick(0.45)
    assert e.pull(125, 0.45) is None
    e.tick(0.46)                                                      # t-PollRetransmit after the poll at 0.06
    h = head(e.pull(125, 0.46), 18)
    assert h["poll"] == 1 and h["sn"] in range(4)
    e.receive(encode_status(4, [], 18), 0.5)
    e.tick(1.5)
    assert e.pull(125, 1.5) is None
    e.cfg.poll_pdu = 4
    for _ in range(8):
        e.submit(sdu)
    assert [head(e.pull(125, 2.0), 18)["poll"] for _ in range(8)] == [0, 0, 0, 1] * 2
    e.receive(encode_status(12, [Nack(4, 3), Nack(8, 2)], 18), 2.1)
    p = [head(e.pull(125, 2.1), 18) for _ in range(5)]
    assert [(h["sn"], h["poll"]) for h in p] == [(4, 0), (5, 0), (6, 0), (8, 0), (9, 1)]
    assert e.pull(125, 2.1) is None
    e.receive(encode_status(12, [], 18), 2.2)
    e.cfg.poll_pdu = 256
    for _ in range(412):
        e.submit(sdu)
    polled = [i + 1 for i in range(412) if head(e.pull(125, 3.0), 18)["poll"]]
    assert polled == [205, 410, 412]


def test_am_status_triggers_7_1_2_3_7():
    e = RlcAM(RlcConfig(t_reassembly=0.15, t_status_prohibit=0.3))
    d = bytes(100)

    def rx(t, sn, poll=0):
        e.tick(t)
        e.receive(am_pdu(sn, d, poll), t)

    for i, sn in enumerate((0, 1, 2, 4)):
        rx(0.02 * i, sn)
    assert status_at(e, 0.20) is None
    assert status_at(e, 0.21) == (5, [Nack(3)])                       # t-Reassembly after SN 4 at 0.06
    for i, sn in enumerate((5, 6, 8, 9)):
        rx(0.31 + 0.02 * i, sn)
    assert status_at(e, 0.50) is None
    assert status_at(e, 0.51) == (7, [Nack(3)])                       # t-StatusProhibit
    rx(0.71, 3)
    rx(0.73, 7, 1)
    assert status_at(e, 0.83) == (10, [])
    rx(1.5, 11)
    rx(1.52, 12, 1)
    assert status_at(e, 1.57) is None                                 # the poll waits for the gap
    rx(1.595, 10)
    assert status_at(e, 1.65) == (13, [])
    rx(2.2, 17)
    rx(2.22, 19, 1)
    assert status_at(e, 2.36) == (18, [Nack(13, 4)])
    rx(2.67, 16, 1)
    assert status_at(e, 2.70) == (20, [Nack(13, 3), Nack(18)])


def test_am_reassembly_7_1_2_3_9():
    e = RlcAM(RlcConfig(t_reassembly=0.15, t_status_prohibit=0.3))
    s = [None] + [bytes([i]) + bytes(range(88)) for i in range(1, 7)]

    def rx(t, sn, sdu, a, b, poll=0):
        e.tick(t)
        si = (0 if a == 0 else 2) if b == 89 else (1 if a == 0 else 3)
        return e.receive(am_pdu(sn, sdu[a:b], poll, si, a or None), t)

    assert rx(0, 3, s[4], 0, 89) == [s[4]]
    assert rx(0, 0, s[1], 45, 89) == [] and rx(0, 1, s[2], 45, 89) == []
    assert rx(0, 1, s[2], 0, 45) == [s[2]] and rx(0, 0, s[1], 0, 45) == [s[1]]
    assert status_at(e, 0.15) == (4, [Nack(2)])
    assert rx(0.27, 2, s[3], 0, 45) == [] and rx(0.29, 2, s[3], 0, 45) == []
    assert rx(0.31, 2, s[3], 45, 89, 1) == [s[3]]
    assert status_at(e, 0.46) == (4, [])
    rx(1.0, 4, s[5], 45, 89)
    assert status_at(e, 1.15) == (5, [Nack(4, 1, 0, 44)])
    assert rx(1.31, 4, s[5], 0, 45, 1) == [s[5]]
    assert status_at(e, 1.46) == (5, [])
    rx(2.0, 5, s[6], 60, 89)
    assert status_at(e, 2.15) == (6, [Nack(5, 1, 0, 59)])
    rx(2.2, 5, s[6], 40, 89)
    assert status_at(e, 2.5) == (6, [Nack(5, 1, 0, 39)])
    assert rx(2.66, 5, s[6], 0, 40, 1) == [s[6]]
    assert status_at(e, 2.81) == (6, [])


def test_am_retransmission_and_resegmentation_7_1_2_3_10():
    bad = []
    e = RlcAM(RlcConfig(sn_bits=18, t_poll_retransmit=0.15, max_retx=4), on_failure=bad.append)
    sdu = [bytes([i]) + bytes(range(90)) for i in range(4)]
    for i in (0, 1):
        e.submit(sdu[i])
        assert e.pull(94, 0)[3:] == sdu[i]
    e.receive(encode_status(2, [Nack(0)], 18), 0)
    p = e.pull(94, 0)
    assert head(p, 18)["sn"] == 0 and p[3:] == sdu[0]
    e.receive(encode_status(2, [], 18), 0)
    e.submit(sdu[2])
    e.pull(94, 0)
    for _ in range(4):
        e.receive(encode_status(3, [Nack(2)], 18), 0)
        assert e.pull(94, 0)[3:] == sdu[2]
    assert not bad and not e.failed                                   # RETX_COUNT = maxRetxThreshold - 1 ... 
    e.receive(encode_status(3, [Nack(2)], 18), 0)
    assert bad == [2] and e.failed                                    # ... and then the threshold
    e.receive(encode_status(3, [], 18), 0)
    e.submit(sdu[3])
    e.pull(94, 0)
    e.receive(encode_status(4, [Nack(3)], 18), 0)
    a, b = e.pull(47, 0), e.pull(52, 0)
    assert (head(a, 18)["si"], a[3:]) == (1, sdu[3][:44])
    assert (head(b, 18)["si"], head(b, 18)["so"], b[5:]) == (2, 44, sdu[3][44:])
    e.receive(encode_status(4, [Nack(3, 1, 0, 43)], 18), 0)
    a, b = e.pull(26, 0), e.pull(26, 0)
    assert (head(a, 18)["si"], a[3:]) == (1, sdu[3][:23])
    assert (head(b, 18)["si"], head(b, 18)["so"], b[5:]) == (3, 23, sdu[3][23:44])
    assert e.pull(94, 0) is None


# ------------------------------------------------------------------ properties
@pytest.mark.parametrize("seed", range(6))
def test_am_delivers_everything_over_a_lossy_reordering_link(seed):
    rng = np.random.default_rng(seed)
    bits = 12 if seed % 2 else 18
    cfg = RlcConfig(sn_bits=bits, t_reassembly=0.01, t_poll_retransmit=0.03, t_status_prohibit=0.002 * (seed % 3),
                    poll_pdu=16, max_retx=1000)
    acked = []
    a, b = RlcAM(cfg, on_ack=acked.append), RlcAM(cfg)
    sdus = [i.to_bytes(4, "big") + rng.bytes(int(rng.integers(1, 1500))) for i in range(400)]
    got, air, t = [], [], 0.0
    for s in sdus:
        a.submit(s)
    while (len(got) < len(sdus) or a.sent) and t < 20:
        a.tick(t)
        b.tick(t)
        for _, end, p in sorted(x for x in air if x[0] <= t):
            got += (b if end else a).receive(p, t)
        air = [x for x in air if x[0] > t]
        for end, e in ((1, a), (0, b)):
            room = int(rng.integers(3, 3000))
            while (p := e.pull(room, t)) is not None:
                assert len(p) <= room
                room -= len(p)
                if rng.random() > 0.2:
                    air.append((t + 0.001 * rng.integers(1, 6), end, p))
        t += 0.001
    assert len(got) == len(sdus) and set(got) == set(sdus)            # each SDU exactly once
    assert sorted(acked) == sorted(sdus) and a.data_volume(t) == 0
    assert a.stats["retx_pdus"] > 0


@pytest.mark.parametrize("bits", [6, 12])
def test_um_never_corrupts(bits):
    rng = np.random.default_rng(bits)
    cfg = RlcConfig("UM", sn_bits=bits, t_reassembly=0.01)
    a, b = RlcUM(cfg), RlcUM(cfg)
    sdus = [i.to_bytes(4, "big") + rng.bytes(int(rng.integers(1, 900))) for i in range(1500)]
    got, air = [], []
    for s in sdus:
        a.submit(s)
    n = 0
    while a.data_volume() or air:
        t = 0.001 * n
        b.tick(t)
        for x in sorted(x for x in air if x[0] <= n):
            got += b.receive(x[1], t)
        air = [x for x in air if x[0] > n]
        p = a.pull(int(rng.integers(8, 700)), t)
        if p and rng.random() > 0.1:
            air.append((n + int(rng.integers(1, 4)), p))
        n += 1
    assert set(got) <= set(sdus) and len(set(got)) == len(got)
    assert 0.6 < len(got) / len(sdus) < 0.95
    assert not math.isnan(b.stats["rx_sdus"]) and len(b.rx) <= b.window


def test_garbage_does_not_crash():
    rng = np.random.default_rng(0)
    am, um = RlcAM(RlcConfig()), RlcUM(RlcConfig("UM"))
    for i in range(3000):
        p = rng.bytes(int(rng.integers(0, 12)))
        am.receive(p, i * 1e-3)
        um.receive(p, i * 1e-3)
        am.tick(i * 1e-3)
        um.tick(i * 1e-3)
