"""Direct links between devices: control information, MAC PDU, feedback
channel, zones and the RRC messages, against the texts of TS 38.212, 38.213,
38.214, 38.321 and 38.331."""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from propagon.link.sch import transport_block_size
from propagon.stack.asn1 import rrc_asn1
from propagon.stack.bearers import RadioBearer
from propagon.stack.pc5 import (
    RANGES, ResourcePool, Sci1, Sci2, TxSettings, bearer_message, decode_sl_pdu, encode_sl_pdu, read_bearer_message,
    read_sidelink, sidelink_config, zone_distance, zone_id)
from propagon.stack.pdcp import PdcpConfig
from propagon.stack.rlc import RlcConfig
from propagon.stack.rrc import enum_number, read_message, rrc_message
from propagon.stack.tables import pqi, sl_tables


def test_tables():
    t = sl_tables()
    q = pqi(91)
    assert (q.type, q.priority, q.pdb_s, q.per, q.max_burst_bytes) == ("Delay Critical GBR", 2, 0.003, 1e-5, 2000)
    assert pqi(21).gbr and not pqi(55).gbr and pqi(59).pdb_s == 0.5
    with pytest.raises(ValueError, match="PQI 1 "):
        pqi(1)
    assert t["beta_offset"][0] == 1.125 and t["beta_offset"][-1] == 20 and len(t["beta_offset"]) == 19
    assert t["traffic"]["periodic 2"]["sizes"] == [1200, 800] and t["traffic"]["periodic 2"]["share"] == [0.2, 0.8]
    assert len(t["study"]) == 79 and all(0 < x <= 1 for r in t["study"] for x in r[5:] if x is not None)


def test_settings_are_those_of_the_message():
    enum = rrc_asn1().enumeration
    numbers = lambda *path: tuple(int(enum_number(x)) for x in enum(*path))                       # noqa: E731
    for size in numbers("SL-ResourcePool-r16", "sl-SubchannelSize-r16"):
        assert ResourcePool(subchannel_prb=size, subchannels=1).n_prb == size
    assert numbers("SL-PSCCH-Config-r16", "sl-FreqResourcePSCCH-r16") == (10, 12, 15, 20, 25)
    assert set(RANGES) <= {int(x[1:]) for x in enum("SL-ZoneConfigMCR-r16", "sl-TransRange-r16") if x[0] == "m"}
    assert numbers("SL-TxPercentageConfig-r16", "sl-TxPercentage-r16") == (20, 35, 50)
    for bad in (dict(subchannel_prb=11), dict(pscch=(2, 25)), dict(psfch_period=3), dict(tables=("qam256",)),
                dict(bitmap="101"), dict(periods_ms=(150,)), dict(symbols=7, psfch_period=1), dict(subchannels=28)):
        with pytest.raises(ValueError):
            ResourcePool(**bad)


def test_first_stage_by_hand():
    """The fields of TS 38.212 Clause 8.3.1.1 one after the other."""
    pool = ResourcePool(subchannels=5, max_reserve=3, periods_ms=(0, 20, 100), dmrs=(2, 3), tables=("qam64", "qam256"),
                        psfch_period=2, reserved_bits=3)
    sci = Sci1(priority=3, subchannel=1, length=2, more=((4, 3), (9, 0)), period_ms=100, mcs=14, table="qam256", dmrs=3,
               second="2-B", beta=2, psfch=True)
    friv = 3 + 0 * (5 + 1 - 2) + (5 + 1 - 1) ** 2
    triv = 30 * (9 - 4 - 1) + 4 + 31
    want = "010" + f"{friv:06b}" + f"{triv:09b}" + "10" + "1" + "01" + "10" + "0" + "01110" + "1" + "1" + "000"
    assert math.ceil(math.log2(5 * 6 * 11 / 6)) == 6
    assert sci.encode(pool) == want and len(want) == pool.sci1_bits
    assert Sci1.decode(want, 1, pool) == sci


def test_first_stage_time_and_frequency_codes():
    for reserve, codes in ((2, 32), (3, 1 + 31 + 31 * 30 // 2)):
        pool = ResourcePool(max_reserve=reserve)
        later = [()] + [(a,) for a in range(1, 32)]
        if reserve == 3:
            later += list(itertools.combinations(range(1, 32), 2))
        seen = set()
        for gaps in later:
            sci = Sci1(1, 1, 2, tuple((t, 3) for t in gaps), 0, 5)
            bits = sci.encode(pool)
            assert Sci1.decode(bits, 1, pool) == sci
            seen.add(bits)
        assert len(seen) == codes
        for n in (1, 2, 5, 27):
            pool, seen = ResourcePool(max_reserve=reserve, subchannels=n), set()
            for length in range(1, n + 1):
                starts = range(0, n + 1 - length, 1 if n < 27 else 5)
                for start in itertools.product(starts, repeat=reserve - 1):
                    sci = Sci1(8, 0, length, tuple(zip((7, 31), start)), 100)
                    bits = sci.encode(pool)
                    assert len(bits) == pool.sci1_bits and Sci1.decode(bits, 0, pool) == sci
                    seen.add(bits[3:3 + pool.frequency_bits()])
            assert n == 27 or len(seen) == sum((n + 1 - x) ** (reserve - 1) for x in range(1, n + 1))
    pool = ResourcePool()
    for bad in (Sci1(1, 4, 2), Sci1(1, 0, 1, ((32, 0),)), Sci1(1, 0, 1, ((5, 0), (4, 0))), Sci1(9, 0, 1),
                Sci1(1, 0, 3, ((4, 3),))):
        with pytest.raises(ValueError):
            bad.encode(pool)
    with pytest.raises(ValueError, match="bits"):
        Sci1.decode("0", 0, pool)


def test_second_stage_by_hand():
    a = Sci2(process=9, ndi=1, rv=2, source=0xA5, destination=0x1234, feedback=True, cast="unicast", csi_request=True)
    bits = "1001" + "1" + "10" + "10100101" + "0001001000110100" + "1" + "10" + "1"
    assert a.encode() == bits and len(bits) == 35 and Sci2.decode(bits) == a and a.format == "2-A"
    b = Sci2(0, 0, 0, 1, 2, True, "nack only", zone=4095, range_index=7)
    bits = "0000" + "0" + "00" + "00000001" + "0000000000000010" + "1" + "1" * 12 + "0111"
    assert b.encode() == bits and len(bits) == 48 and Sci2.decode(bits) == b and b.format == "2-B"
    with pytest.raises(ValueError):
        Sci2.decode("0" * 36)
    with pytest.raises(ValueError):
        Sci2(16, 0, 0, 0, 0).encode()


def test_block_size_by_hand():
    """TS 38.214 Clause 8.1.3.2 with 16QAM, rate 490/1024 (MCS 13) on two
    sub-channels of 10 blocks, and a period of 4 for the feedback channel."""
    pool = ResourcePool(psfch_period=4, dmrs=(2, 3))
    for psfch, n_psfch in ((False, 0), (True, 3)):
        n_re = (12 * (14 - 2 - n_psfch) - 15) * 20 - 12 * 2 * 10
        q2 = math.ceil(Fraction(35 + 24) * Fraction("1.625") / (2 * Fraction(490, 1024)))
        assert pool.sci2_symbols(13, 2, psfch=psfch) == q2 == 101
        assert pool.block_bytes(13, 2, psfch=psfch) == transport_block_size(4, Fraction(490, 1024), n_re=n_re - q2) // 8
    assert ResourcePool(psfch_period=1).block_bytes(13, 2) < ResourcePool().block_bytes(13, 2)
    # the share of the second stage is limited
    small = ResourcePool(scaling=0.5, beta=(18, 18, 18, 18), subchannels=1)
    assert small.sci2_symbols(0, 1) == math.ceil(0.5 * 12 * (10 * 12 - 2 * 10))
    assert small.block_bytes(0, 1) < ResourcePool().block_bytes(0, 1)
    # a slot with a feedback channel has fewer resource elements for the same block
    assert pool.data_re(13, 2, False, 3) - pool.data_re(13, 2, True, 3) == 3 * 12 * 20
    assert pool.data_re(13, 2, False, 4) == (12 * 12 - 24) * 20 - 240 - 101


def test_slots_of_a_pool():
    assert len(ResourcePool().slots()) == 20480 and ResourcePool().period_slots(100) == 200
    for scs, bitmap in ((15, "1101110111"), (30, "11011101110"), (30, "1" * 9 + "0" * 58)):
        pool = ResourcePool(scs_khz=scs, bitmap=bitmap)
        n, size = 10240 * scs // 15, len(bitmap)
        gone = {m * n // (n % size) for m in range(n % size)}
        left = [k for k in range(n) if k not in gone]
        assert len(left) % size == 0
        want = [k for i, k in enumerate(left) if bitmap[i % size] == "1"]
        assert pool.slots().tolist() == want
        assert pool.period_slots(100) == math.ceil(len(want) * 100 / 10240)


@pytest.mark.parametrize("period,gap,kinds", [(1, 2, "startSubCH"), (2, 3, "startSubCH"), (4, 2, "allocSubCH")])
def test_feedback_resources(period, gap, kinds):
    pool = ResourcePool(psfch_period=period, psfch_gap=gap, psfch_shifts=3, psfch_candidates=kinds, subchannels=5)
    m = pool.psfch_blocks // (5 * period)
    assert pool.psfch_blocks == 50 // (5 * period) * 5 * period
    seen: dict = {}
    for slot in range(40, 40 + 3 * period):
        for sub in range(5):
            r = 3 * m * (1 if kinds == "startSubCH" else 2)
            if sub + 2 > 5:
                continue
            fb = [pool.feedback(slot, sub, 2, q) for q in range(r)]
            at = next(k for k in range(slot + gap, slot + gap + 9) if pool.has_psfch(k))
            assert {f.slot for f in fb} == {at}
            # first over the blocks, then over the cyclic shifts, then from the start again
            assert [f.prb for f in fb[:r // 3]] == [f.prb for f in fb[r // 3:2 * r // 3]]
            assert [f.shift for f in fb[::r // 3]] == [0, 2, 4]
            assert pool.feedback(slot, sub, 2, r + 1) == fb[1] == pool.feedback(slot, sub, 2, 0, member=1)
            if kinds == "startSubCH":
                for f in {(f.slot, f.prb) for f in fb}:
                    assert seen.setdefault(f, (slot, sub)) == (slot, sub)              # nobody else answers there
    if kinds == "startSubCH":
        assert {p for _, p in seen} <= set(range(pool.psfch_blocks))
    with pytest.raises(ValueError):
        ResourcePool().feedback(0, 0, 1, 0)
    with pytest.raises(ValueError):
        ResourcePool(psfch_period=4, psfch_prb=19).feedback(0, 0, 1, 0)


def test_mac_pdu():
    pdu = encode_sl_pdu(20, 0xABCDEF, 0x123456, [(4, b"abc"), (3, b"d")], [(62, b"\x55"), (61, b"")])
    want = bytes.fromhex("00abcd12") + b"\x04\x03abc" + b"\x03\x01d" + b"\x3e\x55" + b"\x3d" + b"\x3f\x00\x00\x00\x00"
    assert pdu == want
    assert decode_sl_pdu(pdu) == (0xABCD, 0x12, [(4, b"abc"), (3, b"d")], [(62, b"\x55"), (61, b"")], 5)
    long = encode_sl_pdu(4 + 3 + 300, 0, 0, [(19, bytes(300))])
    assert long[4:7] == bytes([0x40 | 19, 1, 44]) and decode_sl_pdu(long)[4] == 0
    with pytest.raises(ValueError, match="do not fit"):
        encode_sl_pdu(8, 0, 0, [(4, b"abc")])
    with pytest.raises(ValueError, match="control element"):
        encode_sl_pdu(20, 0, 0, (), [(62, b"")])
    for bad in (b"\x00\x00", b"\x10\x00\x00\x00", pdu[:7], long[:6]):
        with pytest.raises(ValueError):
            decode_sl_pdu(bad)


def test_zones():
    assert zone_id(0, 0, 20) == 0 and zone_id(25, 45, 20) == 2 * 64 + 1 and zone_id(-1, -1, 20) == 4095
    assert zone_id(64 * 20 + 3, 0, 20) == 0
    rng = np.random.default_rng(0)
    for _ in range(50):
        length, x, y = float(rng.choice([5, 10, 50])), *rng.uniform(-3000, 3000, 2)
        z = int(rng.integers(4096))
        side = 64 * length
        near = min(math.hypot((z % 64 + 0.5) * length + i * side - x, (z // 64 + 0.5) * length + j * side - y)
                   for i in range(-20, 21) for j in range(-20, 21)) if side * 20 > 3000 else None
        if near is not None:
            assert zone_distance(x, y, z, length) == pytest.approx(near)
    # a sender is never further away from the centre of its zone than half a diagonal
    x, y = rng.uniform(-1e4, 1e4, (2, 200))
    z = np.array([zone_id(a, b, 20) for a, b in zip(x, y)])
    assert zone_distance(x, y, z, 20).max() <= 20 / math.sqrt(2) + 1e-9


def test_pool_in_an_rrc_message():
    pool = ResourcePool(psfch_period=4, psfch_shifts=2, psfch_prb=40, bitmap="1101101111",
                        periods_ms=(0, 20, 100, 1000), window=5, preemption=3, tables=("qam64", "qam256"),
                        percentage=(20, 20, 35, 35, 50, 50, 50, 50),
                        psfch_candidates="allocSubCH", beta=(0, 5, 9, 11), busy_dbm=-90.0, cbr_slots=True, zone_m=50,
                        threshold_dbm=tuple([-math.inf, math.inf] + [-128.0 + 2 * k for k in range(62)]))
    settings = TxSettings((3, 20), (1, 4), 5, 0.4, 3, (0.3, 0.65, 1.0), (0.1, 0.02, 0.005))
    for p, s in ((pool, settings), (ResourcePool(scs_khz=15, symbols=12, periods_ms=(), preemption=0), TxSettings())):
        v = {"sl-ConfigDedicatedNR-r16": {"setup": sidelink_config(p, s, arfcn=790000)}}
        for _ in range(4):
            v = {"nonCriticalExtension": v}
        name, got, number = read_message("DL-DCCH", rrc_message("DL-DCCH", "rrcReconfiguration", v, 2))
        for _ in range(4):
            got = got["nonCriticalExtension"]
        assert (name, number) == ("rrcReconfiguration", 2)
        assert read_sidelink(got["sl-ConfigDedicatedNR-r16"]["setup"]) == (p, s)
    assert pool.threshold(1, 1) == -math.inf and pool.threshold(2, 1) == math.inf and pool.threshold(1, 2) == -116
    assert settings.limit(0.2) == 0.1 and settings.limit(0.66) == 0.005 and TxSettings().limit(1) == math.inf
    for bad in (dict(attempts=0), dict(keep=0.3), dict(cbr=(1,), cr_limit=(0.1, 0.2))):
        with pytest.raises(ValueError):
            TxSettings(**bad)


def test_bearers_between_devices():
    bearers = [RadioBearer("DRB", 1, 4, RlcConfig("AM", 18), PdcpConfig(18), flows=(1, 2)),
               RadioBearer("DRB", 2, 5, RlcConfig("UM", 6), PdcpConfig(12, out_of_order=True), flows=(5,), sdap=False)]
    for both_ways, kind in ((True, "sl-UM-Bi-Directional-RLC-r16"), (False, "sl-UM-Uni-Directional-RLC-r16")):
        message = bearer_message(bearers, 3, csi_latency=20, both_ways=both_ways)
        got, latency, number = read_bearer_message(message)
        assert (latency, number) == (20, 3)
        for a, b in zip(bearers, got):
            assert (a.identity, a.lcid, a.flows, a.sdap) == (b.identity, b.lcid, b.flows, b.sdap)
            assert (a.rlc.mode, a.rlc.sn_bits) == (b.rlc.mode, b.rlc.sn_bits)
            assert (a.pdcp.sn_bits, a.pdcp.out_of_order) == (b.pdcp.sn_bits, b.pdcp.out_of_order)
        _, v, _ = read_message("SCCH", message)
        assert kind in v["slrb-ConfigToAddModList-r16"][1]["sl-RLC-ConfigPC5-r16"]
    done = rrc_message("SCCH", "rrcReconfigurationCompleteSidelink", {}, 3)
    assert read_message("SCCH", done) == ("rrcReconfigurationCompleteSidelink", {}, 3)
    with pytest.raises(ValueError, match="does not set up"):
        read_bearer_message(done)


def test_largest_blocks_against_the_highest_rate():
    """TS 38.306 V19.5.0 Clause 4.1.5: the approximate highest data rate of a
    direct link, with an overhead of 21.7 % below 7 GHz."""
    def highest(blocks, scs_khz, bits):
        return bits * 948 / 1024 * blocks * 12 * 14 * (scs_khz / 15) * 1e3 * (1 - 0.217)
    wide = dict(subchannels=5, subchannel_prb=50, tables=("qam64", "qam256"))
    for how, table, index, bits in ((dict(subchannels=10), "qam64", 28, 6), (wide, "qam256", 27, 8),
                                    (dict(subchannels=2, subchannel_prb=100), "qam64", 28, 6),
                                    (dict(subchannels=10, scs_khz=15), "qam64", 28, 6)):
        p = ResourcePool(dmrs=(2,), **how)
        rate = 8 * p.block_bytes(index, p.subchannels, table) / p.slot_s
        assert 0.96 < rate / highest(p.n_prb, p.scs_khz, bits) <= 1.0
