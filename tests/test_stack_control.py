"""Connection control: RRC messages, random access, sleep (v4.2)."""
import math

import numpy as np
import pytest

from propagon.stack import mac
from propagon.stack.asn1 import rrc_asn1, rrc_decode, rrc_encode
from propagon.stack.drx import (PDCCH, PDSCH, PUCCH, PUSCH, SSB, Drx, DrxConfig, PowerModel, compare_tr38840,
                                idle_study, sleep_study)
from propagon.stack.latency import tdd_masks
from propagon.stack.mac import LCID, UeMacConfig
from propagon.stack.pdcp import PdcpConfig, PdcpEntity, Security
from propagon.stack.rach_load import RachLoad, beta_arrivals, compare_tr37868
from propagon.stack.random_access import (PrachConfig, PrachOccasions, RaConfig, RandomAccess, Rar, RarGrant,
                                          decode_rar, encode_rar, msg3_offsets, prach_for, ra_rnti)
from propagon.stack.rrc import (NrCell, PagingConfig, RadioBearer, RlfTimers, arfcn, bearer_config, cell_group, choose,
                                enum_number, measurement_config, raster_frequency, read_bearers, read_cell_group,
                                read_message, read_service_request, rrc_message, service_request, short_mac_i,
                                signalling_bearer)
from propagon.stack.security import KeyChain, next_hop, nia2


# ---------------------------------------------------------------- RRC encoding
def test_uper_small_messages():
    # identity type 1 bit, 39 bits, cause 4 bits, spare 1 bit behind the 2-bit message choice
    m = {"message": {"c1": {"rrcSetupRequest": {"rrcSetupRequest": {
        "ue-Identity": {"randomValue": f"{5:039b}"}, "establishmentCause": "mo-Data", "spare": "0"}}}}}
    bits = "0" + "00" + "1" + f"{5:039b}" + f"{4:04b}" + "0"
    assert rrc_encode("UL-CCCH-Message", m) == int(bits, 2).to_bytes(6, "big")
    assert rrc_decode("UL-CCCH-Message", rrc_encode("UL-CCCH-Message", m)) == m


def test_uper_errors_name_the_field():
    with pytest.raises(ValueError, match="establishmentCause"):
        rrc_encode("UL-CCCH-Message", {"message": {"c1": {"rrcSetupRequest": {"rrcSetupRequest": {
            "ue-Identity": {"randomValue": "0" * 39}, "establishmentCause": "nonsense", "spare": "0"}}}}})
    with pytest.raises(ValueError):
        rrc_decode("DL-DCCH-Message", b"\x04")                         # a reconfiguration that ends too early


def test_enumeration_values_as_numbers():
    for name, value in (("ms2p5", 0.0025), ("sf10", 0.010), ("rf128", 1.28), ("kB125", 125e3), ("kBps8", 8e3),
                        ("n4", 4), ("dB2", 2), ("infinity", math.inf), ("ms1-v1610", 0.001), ("kHz30", 30), ("one", 1)):
        assert enum_number(name) == pytest.approx(value), name
    assert choose(0.041, "UL-AM-RLC", "t-PollRetransmit") == "ms45"
    assert choose(math.inf, "UL-AM-RLC", "pollPDU") == "infinity"
    assert choose(1e9, "PagingCycle") == "rf256"


@pytest.mark.parametrize("cell", [
    NrCell(),
    NrCell(pci=500, fc=2.14e9, prbs=106, scs_khz=15, pattern="FDD", plmn="26202", area=77, barring=(0.5, 8.0)),
    NrCell(pci=7, fc=28e9, prbs=66, scs_khz=120, beams=64, paging=PagingConfig(0.64, 0.25, 1, 2)),
    NrCell(pattern="DDDSUUDDDD", special=(6, 4, 4), timers=dict(t300=0.4, t301=0.6, t310=0.2, n310=10, t311=1.0, n311=2,
                                                                 t319=1.5))])
def test_cell_from_its_broadcast(cell):
    assert NrCell.read(cell.sib1(), cell.pci, cell.fc) == cell
    mib = rrc_decode("BCCH-BCH-Message", cell.mib(sfn=1000))["message"]["mib"]
    assert int(mib["systemFrameNumber"], 2) == 1000 >> 4
    other = NrCell.read_common(cell.common())
    assert (other.pci, other.access, other.pattern, other.special, other.prbs, other.arfcn_dl) == (
        cell.pci, cell.access, cell.pattern, cell.special, cell.prbs, cell.arfcn_dl)


def test_frequency_raster():
    # TS 38.104 Clause 5.4.2.1: F = F_offs + step (N - N_offs)
    assert arfcn(2.0e9) == 400000
    assert arfcn(3.0e9) == 600000
    assert arfcn(3.5e9) == 633333
    assert arfcn(24.25008e9) == 2016667
    assert [raster_frequency(n) for n in (400000, 633333, 2016667)] == pytest.approx([2.0e9, 3.499995e9, 24.25008e9])


def test_paging_occasions_follow_the_formula():
    p = PagingConfig(1.28, 1 / 4, 3, 2)
    for ue in (0, 1, 31, 32, 517, 1023):
        T, frame, i_s = p.occasion(ue)
        N = T // 4
        assert T == 128 and (frame + 3) % T == T // N * (ue % N) and i_s == ue // N % 2
    assert p.occasion(5, cycle=0.32)[0] == 32                          # the phone's own shorter cycle counts


def _bearers():
    from propagon.stack.bearers import bearer_for
    a, b = bearer_for(9), bearer_for(80)
    a.pdcp.sdap_header = b.pdcp.sdap_header = 1
    return [signalling_bearer(2),
            RadioBearer("DRB", 1, 4, a.rlc, a.pdcp, 8, 8000.0, 0.1, 2, (1, 3), integrity=True),
            RadioBearer("DRB", 2, 5, b.rlc, b.pdcp, 5, math.inf, 0.1, 1, (2,), ciphered=False)]


def test_bearers_and_cell_group_round_trip():
    bearers, drx = _bearers(), DrxConfig(1 / 60, 0.004, 0.004, start=2)
    group = cell_group(bearers, UeMacConfig(0.02, 0.32, sr_prohibit_timer=0.004, sr_trans_max=16), drx,
                       rlf=RlfTimers(0.5, 2, 3, 10.0))
    data = rrc_message("DL-DCCH", "rrcReconfiguration", {
        "radioBearerConfig": bearer_config(bearers, security=("nea2", "nia2")),
        "measConfig": measurement_config(NrCell()),
        "nonCriticalExtension": {"masterCellGroup": group}}, 2)
    name, v, transaction = read_message("DL-DCCH", data)
    assert (name, transaction) == ("rrcReconfiguration", 2)
    got = read_cell_group(v["nonCriticalExtension"]["masterCellGroup"])
    assert read_bearers(v["radioBearerConfig"], v["nonCriticalExtension"]["masterCellGroup"]) == bearers
    assert got["drx"] == drx and got["rlf"] == RlfTimers(0.5, 2, 3, 10.0)
    assert got["mac"] == UeMacConfig(0.02, 0.32, sr_prohibit_timer=0.004, sr_trans_max=16)
    assert v["radioBearerConfig"]["securityConfig"]["securityAlgorithmConfig"]["cipheringAlgorithm"] == "nea2"


def test_signalling_bearers_have_the_default_configuration():
    a, b = signalling_bearer(1), signalling_bearer(2)
    assert (a.lcid, b.lcid, a.priority, b.priority, a.rlc.max_retx, a.rlc.sn_bits) == (1, 2, 1, 3, 8, 12)
    assert (a.rlc.t_poll_retransmit, a.rlc.t_reassembly, a.rlc.t_status_prohibit) == (0.045, 0.035, 0.0)
    assert a.pdcp.srb and a.pdcp.t_reordering == math.inf


def test_service_request():
    data = service_request(0x123456789ABC, "mobile terminated services", 3)
    assert data[:4] == bytes([0x7E, 0, 0x4C, 0x23]) and data[7:] == bytes.fromhex("123456789abc")
    assert read_service_request(data) == dict(tmsi=0x123456789ABC, service="mobile terminated services", ksi=3,
                                              count=None)
    key = bytes(range(32))
    safe = service_request(0x123456789ABC, k_amf=key, count=261)       # only the low byte of the number travels
    assert safe[:2] == b"\x7e\x01" and safe[6] == 261 - 256
    assert read_service_request(safe, key, last=250)["count"] == 261
    for changed in (safe[:-1] + b"\0", safe[:6] + b"\x06" + safe[7:]):
        with pytest.raises(ValueError):
            read_service_request(changed, key, last=250)


# --------------------------------------------------------------------- security
def test_keys_of_a_connection():
    # values from an independent implementation of the key derivation function (free5GC, module util/ueauth)
    k_amf = bytes((7 * i + 3) % 256 for i in range(32))
    chain = KeyChain(k_amf, 261)
    assert chain.k_gnb.hex() == "afa28b360cdada1b136eafb90d1a4c8c36fe0a33ffa81a5302618501e55229db"
    first = next_hop(k_amf, chain.k_gnb)
    assert first.hex() == "d9535b494d0b91585c3919744d3fd3e3983354b4a5b4d49658a69c4a235f8caf"
    assert next_hop(k_amf, first).hex() == "c7494b2f8cc9e71492d1830f28c752c7039733653f67bee7861860a3abdac15c"
    assert {use: chain.key(use).hex() for use in ("RRC-enc", "RRC-int", "UP-enc", "UP-int")} == {
        "RRC-enc": "376d14e482a2e4370524f82ab6c6d07c", "RRC-int": "562b59f1c8669c83400f9490c93ea707",
        "UP-enc": "f94d127a392208573502debf4c87f18e", "UP-int": "c620b3f2d43e91c6f7b00a5e341ed2e3"}


def test_both_ends_follow_the_same_chain_of_keys():
    phone, network = KeyChain(), KeyChain()
    seen = {phone.k_gnb}
    for k in range(20):                                               # the counter has 3 bits and wraps
        before, ncc = network.ncc, network.offer()
        assert ncc == (before + network.fresh) % 8
        network.move(ncc, 10 + k, 630_000)
        phone.move(ncc, 10 + k, 630_000)
        assert phone.k_gnb == network.k_gnb and phone.ncc == network.ncc == ncc
        seen.add(phone.k_gnb)
        network.fresh = k % 5 != 4                                    # no path switch: the next key comes from this one
    assert len(seen) == 21


def test_short_mac_i():
    key = bytes(range(16))
    text = f"{501:010b}{0x123456789:036b}{0x4601:016b}"
    text = int(f"{text:0<64}", 2).to_bytes(8, "big")
    want = f"{int.from_bytes(nia2(key, 0xFFFFFFFF, 31, 1, text)[2:], 'big'):016b}"
    assert short_mac_i(key, 501, 0x4601, 0x123456789) == short_mac_i(key, 501, 0x4601, 0x123456789, True) == want


def test_security_starts_between_two_messages():
    keys = Security(bytes(range(16)), bytes(range(16, 32)))
    net, phone = (PdcpEntity(PdcpConfig(srb=True), uplink=u, acknowledged=True) for u in (False, True))

    def pass_on(a, b, sdu):
        a.submit(sdu)
        pdu = a.next_pdu(0.0)
        return pdu, b.receive(pdu, 0.0)

    assert pass_on(net, phone, b"setup")[1] == [b"setup"] and pass_on(phone, net, b"complete")[1] == [b"complete"]
    net.activate(keys, sent=1, received=1)
    pdu, got = pass_on(net, phone, b"command")
    assert got == [b"command"] and b"command" in pdu and pdu[-4:] != bytes(4)              # readable, but signed
    assert phone.verify(keys) and not phone.verify(Security(keys.key_enc, bytes(16)))
    phone.activate(keys, sent=1)
    pdu, got = pass_on(phone, net, b"done")
    assert got == [b"done"] and b"done" in pdu
    for a, b in ((net, phone), (phone, net), (net, phone)):
        pdu, got = pass_on(a, b, b"secret message")
        assert got == [b"secret message"] and b"secret" not in pdu
    broken = bytearray(net._build(net.tx_next, b"x"))
    broken[-1] ^= 1
    assert phone.receive(bytes(broken), 0.0) == [] and phone.stats["integrity_failures"] == 1


@pytest.mark.parametrize("seed", range(4))
def test_reestablishment_of_an_acknowledged_bearer(seed):
    """Nothing is lost and nothing comes twice when the keys change while
    packets and confirmations are missing."""
    rng = np.random.default_rng(seed)
    cfg = PdcpConfig(12, t_reordering=1.0)
    ends = [PdcpEntity(cfg, uplink=u, acknowledged=True) for u in (False, True)]
    got, n = [], 0
    for cell in range(4):
        keys = Security(bytes([cell] * 16), bytes([cell + 9] * 16), integrity=True)
        for e in ends:
            got += e.reestablish(keys)
        if cell:
            ends[1].send_status_report()
        report = ends[1].next_pdu(0.0)
        if report is not None:
            ends[0].receive(report, 0.0)
        for _ in range(60):
            ends[0].submit(n.to_bytes(4, "big"))
            n += 1
        while ends[0].waiting():
            pdu = ends[0].next_pdu(0.0)
            if cell == 3 or rng.random() < 0.7:                       # in the last cell everything arrives
                got += ends[1].receive(pdu, 0.0)
                if cell == 3 or rng.random() < 0.7:
                    ends[0].acknowledge(pdu)
    assert [int.from_bytes(x, "big") for x in got] == list(range(n))
    assert not ends[0].unacked and ends[1].stats["integrity_failures"] == 0


def test_reestablishment_of_other_bearers():
    um = [PdcpEntity(PdcpConfig(12, t_reordering=1.0), uplink=u) for u in (False, True)]
    for k in range(4):
        um[0].submit(bytes([k]))
    pdus = [um[0].next_pdu(0.0) for _ in range(3)]
    assert um[1].receive(pdus[0], 0.0) == [b"\0"] and um[1].receive(pdus[2], 0.0) == []
    assert um[1].reestablish() == [b"\2"] and um[0].reestablish() == []        # what waited for reordering comes out
    assert um[1].receive(um[0].next_pdu(0.0), 0.0) == [b"\3"] and um[1].rx_deliv == 1  # counts from 0, queue kept
    srb = PdcpEntity(PdcpConfig(srb=True), acknowledged=True)
    srb.submit(b"old")
    srb.reestablish(Security())
    assert srb.next_pdu(0.0) is None and srb.tx_next == 0
    am = PdcpEntity(PdcpConfig(18), acknowledged=True)
    for k in range(5):
        am.submit(bytes([k]))
    sent = [am.next_pdu(0.0) for _ in range(3)]
    am.acknowledge(sent[1])
    am.suspend(1.0)
    assert [x for x, _ in am.queue] == [b"\0", b"\2", b"\3", b"\4"] and am.queued == 4 and am.tx_next == 0


def test_common_channel_in_mac_pdus():
    for lcid, n in ((LCID.CCCH_48, 6), (LCID.CCCH, 8)):               # uplink: the size follows from the identity
        pdu = mac.encode_mac_pdu(20, [(lcid, bytes(range(n)))], [(LCID.SHORT_BSR, b"\x21")], uplink=True)
        assert pdu[0] == lcid and pdu[1:1 + n] == bytes(range(n))
        assert mac.decode_mac_pdu(pdu, True) == ([(lcid, bytes(range(n)))], [(LCID.SHORT_BSR, b"\x21")], 20 - n - 3)
    pdu = mac.encode_mac_pdu(60, [(LCID.CCCH, bytes(40))], [(LCID.CONTENTION_RESOLUTION, bytes(range(6)))])
    assert pdu[:9] == bytes([62, 0, 1, 2, 3, 4, 5, 0, 40])
    assert mac.decode_mac_pdu(pdu) == ([(0, bytes(40))], [(62, bytes(range(6)))], 11)


# ---------------------------------------------------------------- random access
def test_prach_occasions_in_tdd():
    ul = tdd_masks("DDDSU")[1]
    c = prach_for(ul, 30)
    assert c.format == "B4"
    occ = PrachOccasions(c, ul, 1e-3 / 28)
    slots = sorted({int(o.start / 0.5e-3 + 1e-6) % 5 for o in occ.list})
    assert slots == [4] and len(occ.list) == 32                        # one in the uplink slot of every 5 ms
    assert occ.next(0.0)[0].start == pytest.approx(occ.list[0].start)
    assert occ.next(0.160)[0].start == pytest.approx(0.160 + occ.list[0].start)
    beams = PrachOccasions(c, ul, 1e-3 / 28, n_ssb=8)
    assert sorted(s for o in beams.list[:8] for s in o.ssb) == list(range(8))


def test_ra_rnti_and_msg3_timing():
    assert ra_rnti(0, 0) == 1 and ra_rnti(13, 79, 7) == 1 + 13 + 14 * 79 + 14 * 80 * 7
    assert [k for _, k in msg3_offsets(30)] == sorted(k for _, k in msg3_offsets(30))


def test_response_round_trip():
    a = Rar(37, 1234, RarGrant(1, 9999, 5, 12, 6, 1), 0xBEEF)
    pdu = encode_rar([a, Rar(3)], backoff=7, size=40)
    assert len(pdu) == 40 and decode_rar(pdu) == ([a, Rar(3)], 7)
    with pytest.raises(ValueError):
        decode_rar(pdu[:12])


def test_procedure_ramps_power_and_reports_a_problem():
    slot, cfg = 0.5e-3, RaConfig(max_transmissions=3)
    occ = PrachOccasions(cfg.prach, tdd_masks("DDDSU")[1], slot / 14)
    ra, t, powers = RandomAccess(cfg, slot, 0.0, rng=1), 0.0, []
    while not ra.problem:
        o, preamble = ra.transmit(occ.next(max(t, ra.ready)))
        assert 0 <= preamble < 64
        powers.append(ra.target_power_dbm())
        t = ra.deadline
        ra.tick(t)
    assert len(powers) == 3 and np.allclose(np.diff(powers), cfg.ramping_db)
    o, preamble = ra.transmit(occ.next(t))                             # the procedure goes on
    pdu = encode_rar([Rar(preamble, tc_rnti=99)])
    assert ra.response(pdu, o.rnti + 1, o.end) is None
    assert ra.response(pdu, o.rnti, o.end).tc_rnti == 99 and ra.state == "msg3"
    ra.msg3_sent(t + 0.01)
    ra.resolved()
    assert ra.state == "done"


def test_dedicated_preamble_ends_with_the_response():
    occ = PrachOccasions(PrachConfig(), tdd_masks("DDDSU")[1], 0.5e-3 / 14)
    ra = RandomAccess(RaConfig(), 0.5e-3, preamble=61)
    o, preamble = ra.transmit(occ.next(0.0))
    assert preamble == 61
    ra.response(encode_rar([Rar(61)]), o.rnti, o.end)
    assert ra.state == "done"


def test_load_of_the_machine_type_study():
    rows = compare_tr37868(devices=(5000,), seed=1)
    assert len(rows) == 4 * 8
    for r in rows:
        if r["measure"] == "Access Success Probability":
            assert abs(r["propagon"] - r["tr"]) < 0.2
        if r["measure"] == "Access Delay (ms): Average" and r["duplex"] == "fdd":
            assert r["propagon"] == pytest.approx(r["tr"], rel=0.05)
    r = RachLoad.study_37868().run(beta_arrivals(30000, 10.0, 1)).summary()
    assert 0.25 < r["success"] < 0.37 and 0.42 < r["collision_probability"] < 0.52


def test_barring_spreads_the_load():
    t = beta_arrivals(30000, 10.0, 1)
    free, barred = RachLoad.nr().run(t), RachLoad.nr(barring=(0.1, 4.0)).run(t)
    assert free.success < 0.75 and barred.success > 0.99 and barred.barred_s.mean() > 10


# ------------------------------------------------------------------------ sleep
def _literal_drx(c: DrxConfig, events, symbols):
    """TS 38.321 Clause 5.7 with running timers, symbol by symbol (30 kHz);
    ``events``: symbol -> list of (kind, arguments)."""
    ms = 28
    timers, state = {}, dict(short=False)
    active = np.zeros(symbols, bool)
    on, inactivity, short = round(c.on_duration * 28e3), round(c.inactivity * 28e3), round((c.short_cycle or 0) * 28e3)
    start = -1
    for n in range(symbols):
        for k in [k for k, e in timers.items() if e == n]:
            del timers[k]
            if k == "inactivity" and short:
                timers["short"], state["short"] = n + c.short_cycles * short, True
            elif k == "short":
                state["short"] = False
            elif k[0] == "rtt" and (k[1] == "UL" or not k[3]):
                timers["retx", k[1], k[2]] = n + 14 * (c.retransmission_dl if k[1] == "DL" else c.retransmission_ul)
        if n % ms == 0:
            m = n // ms % 10240
            s = round((c.short_cycle or 0) * 1e3)
            if (m % s == c.start % s) if state["short"] else (m % round(c.cycle * 1e3) == c.start):
                start = n + round(c.slot_offset * 28e3)
        if n == start:
            timers["on"] = n + on
        for kind, *arg in events.get(n, []):
            if kind == "new":
                timers["inactivity"] = n + inactivity
            elif kind == "harq":
                d, pid, ok = arg
                timers = {k: e for k, e in timers.items() if not (k[0] in ("rtt", "retx") and k[1:3] == (d, pid))}
                timers["rtt", d, pid, ok] = n + (c.rtt_dl if d == "DL" else c.rtt_ul)
            elif kind == "command":
                timers.pop("on", None)
                timers.pop("inactivity", None)
                if arg[0]:
                    timers.pop("short", None)
                    state["short"] = False
                elif short:
                    timers["short"], state["short"] = n + c.short_cycles * short, True
        active[n] = any(k in ("on", "inactivity") or k[0] == "retx" for k in timers)
    return active


@pytest.mark.parametrize("c", [
    DrxConfig(0.040, 0.004, 0.010, start=7), DrxConfig(0.020, 0.003, 0.005, 4, 0.5e-3, rtt_dl=14, retransmission_dl=4),
    DrxConfig(0.080, 0.004, 0.006, 3, short_cycle=0.010, short_cycles=3),
    DrxConfig(0.064, 0.002, 0.008, 33, short_cycle=0.016, short_cycles=5, rtt_ul=28, retransmission_ul=8)])
def test_drx_timers_against_a_literal_state_machine(c):
    rng = np.random.default_rng(5)
    n, sym = 28 * 3000, 1e-3 / 28
    # what happens: scheduling in some of the slots where the phone listens, and commands to sleep
    events, drx, got = {}, Drx(c, 30), np.zeros(n, bool)
    for k in range(n):
        t = k * sym
        got[k], until = drx.state(t)
        assert until > t
        if k % 14 == 2 and got[k - 2] and rng.random() < 0.15:
            events.setdefault(k, []).append(("new",))
            drx.new_transmission(t)
            got[k] = True
            ok, pid = bool(rng.random() < 0.5), int(rng.integers(4))
            d = "DL" if rng.random() < 0.5 else "UL"
            events.setdefault(k + 14, []).append(("harq", d, pid, ok))
            events.setdefault("todo", []).append((d, pid, ok, k + 14))
        for d, pid, ok, when in [x for x in events.get("todo", []) if x[3] == k]:
            drx.harq(d, pid, t, ok)
            got[k] = drx.active(t)
        if k % 14 == 5 and got[k] and rng.random() < 0.03:
            long = bool(rng.random() < 0.5)
            events.setdefault(k, []).append(("command", long))
            drx.command(t, long)
            got[k] = drx.active(t)
    events.pop("todo", None)
    want = _literal_drx(c, events, n)
    assert (want == got).all(), np.flatnonzero(want != got)[:10]
    assert 0.05 < want.mean() < 0.95 and len(events) > 20


def test_cycles_of_video_frames():
    d = Drx(DrxConfig(1 / 60, 0.002, 0.004, start=3))
    starts, t = [], 0.0
    while len(starts) < 1300:
        a, until = d.state(t)
        if a:
            starts.append(round(t * 1e3))
        t = until
    assert starts[:4] == [3, 20, 37, 53] and starts[1200] == 20003       # no drift, also over the wrap at 10.24 s
    d = Drx(DrxConfig(0.060, 0.002, 0.004))                              # 60 ms does not divide 10.24 s
    t = 10.2005
    assert d.state(t) == (True, pytest.approx(10.202)) and d.state(10.203)[1] == pytest.approx(10.240)


def test_drx_message_round_trip():
    for c in (DrxConfig(), DrxConfig(0.04, 0.004, 0.01, 3, 0.25e-3, 0.02, 3, 0, 14, 0, 8),
              DrxConfig(1 / 90, 0.5e-3, 0.0), DrxConfig(1 / 30, 0.002, 0.004, 2, short_cycle=1 / 60, short_cycles=16)):
        assert DrxConfig.read(c.message(), c.extension()) == c
    with pytest.raises(ValueError):
        DrxConfig(0.033, 0.004).message()
    with pytest.raises(ValueError):
        DrxConfig(0.050, short_cycle=0.020)


def test_power_states():
    m = PowerModel()
    t = m.table
    assert (t[PDCCH], t[PDCCH | PDSCH], t[PDSCH], t[SSB], t[PUSCH]) == (100, 300, 280, 100, 250)
    assert t[PDCCH | SSB] == pytest.approx(170) and t[PDCCH | PUCCH] == pytest.approx(175)
    assert PowerModel(tx_dbm=23).table[PUSCH] == 700 and PowerModel(fr=2).table[PDCCH | PDSCH] == 350
    # a gap of 100 ms: deep sleep at power 1 plus 450; 10 ms: light sleep; 5 ms: micro sleep
    for ms, kind, energy in ((100, "deep", 450 + 100), (10, "light", 100 + 200), (5, "micro", 225)):
        a = np.r_[PDCCH, np.zeros(2 * ms, int), PDCCH]
        r = m.evaluate(a)
        assert r.gaps == ((1, 2 * ms, kind),)
        assert r.power == pytest.approx((energy + 100) / (ms + 1))
    assert m.evaluate(np.zeros(0, int)).power == 0


def test_calibration_of_tr38840():
    for r in compare_tr38840(users=40, duration=40.0):
        assert r["low"] - 0.05 <= r["propagon"] <= r["high"] + 0.05, r


def test_sleep_trades_power_for_delay():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 60.0, 300))
    awake = sleep_study(None, t, 60.0)
    runs = [sleep_study(DrxConfig(c, 0.008, 0.010), t, 60.0) for c in (0.04, 0.16, 0.64)]
    power = [awake.power] + [r.power for r in runs]
    delay = [np.nanmean(r.delay) for r in [awake] + runs]
    assert np.all(np.diff(power) < 0) and np.all(np.diff(delay) > 0)
    assert delay[0] < 1.1e-3 and np.nanmax(runs[2].delay) < 0.64
    assert sum(awake.share.values()) == pytest.approx(1) and awake.share["PDCCH only"] > 0.99
    # a packet larger than a slot takes several
    r = sleep_study(None, [0.0101], 0.1, size_bytes=300_000, capacity=100_000)
    assert r.delay[0] == pytest.approx(0.0115 + 0.5e-3 - 0.0101) and r.share["PDCCH + PDSCH"] == pytest.approx(3 / 200)


def test_idle_phone():
    p = [idle_study(c).power for c in (0.32, 0.64, 1.28, 2.56)]
    assert np.all(np.diff(p) < 0) and p[-1] < 2
    r = idle_study(1.28, paged=0.0)
    ms = 1280 * (1 + (100 * 0.5 + 100 * 0.5 + 100 + 20 * 9.5 + 450 - 10.5) / 1280)
    assert r.power * 1280 == pytest.approx(ms)


def test_asn1_table():
    a = rrc_asn1()
    assert len(a.types) == 2820
    assert a.enumeration("PagingCycle") == ["rf32", "rf64", "rf128", "rf256"]


@pytest.mark.parametrize("prbs", [11, 24, 51, 273])
def test_random_access_grants_fit_in_narrow_cells(prbs):
    for n in (7, 48, 100):                                            # 48 bytes: the end of a handover
        g = RarGrant.for_bytes(n, prbs)
        blocks = g.frequency // prbs + 1
        assert g.bytes(prbs) >= n and blocks <= prbs // 2 + 1 and RarGrant.unpack(g.pack()) == g
        assert g.mcs == 0 or RarGrant(frequency=prbs * (prbs // 2), mcs=g.mcs - 1).bytes(prbs) < n
    with pytest.raises(ValueError):
        RarGrant.for_bytes(10_000, prbs)
