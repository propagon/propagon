"""The protocol stacks over a radio: latency against TR 37.910, conservation
of packets, uplink grants, QoS scheduling, the network simulation and the
Wireshark export."""
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from propagon.stack import (ProtocolBench, StackDriver, StackSimulation, UserStack, bearer_for, compare_tr37910,
                            compare_tr37910_control, control_plane_latency, decode_mac_pdu, ip_packets, ip_tag,
                            latency_samples, processing_symbols, tdd_masks, user_plane_latency, wireshark_options,
                            write_pcap)
from propagon.stack.pdcp import Security
from propagon.system.duplex_sim import DuplexSimulation, FrameConfig, sbfd_scenario
from propagon.system.traffic import FTPModel3, Packets, PeriodicTraffic, XRTraffic


def poisson(rate, duration, n_bytes, direction, name="x", users=1, seed=0, pdb=math.inf):
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * duration * users)
    return Packets(rng.integers(0, users, n), np.sort(rng.uniform(0, duration - 0.1, n)), np.full(n, 8.0 * n_bytes),
                   np.full(n, pdb), np.zeros(n, int), [name], direction)


# ----------------------------------------------------------------------- latency
def test_latency_matches_tr_37910():
    err = defaultdict(list)
    rows = compare_tr37910()
    assert len(rows) == 685
    for r in rows:
        err[r["link"], r["pattern"]].append(abs(r["propagon_ms"] / r["ms"] - 1))
    for k, e in err.items():
        assert np.mean(e) < 0.03 and np.max(e) < 0.12, k
    # the requirements of ITU-R M.2410 (4 ms eMBB, 1 ms URLLC) as the TR concludes
    assert user_plane_latency("DL", "FDD", 15) < 4e-3 and user_plane_latency("DL", "FDD", 30, 2, "B", 2) < 1e-3


def test_control_plane_latency_matches_tr_37910():
    rows = compare_tr37910_control()
    assert len(rows) == 284
    err = np.array([r["propagon_ms"] - r["ms"] for r in rows])
    rel = abs(err) / [r["ms"] for r in rows]
    assert rel.mean() < 0.008 and rel.max() < 0.12 and np.mean(abs(err) <= 0.1) > 0.75
    # FDD, 15 kHz, type B, 7 symbols: preamble 2, N2 10, response 7, N1 + N2 + 0.5 ms = 30, request 7,
    # 3 ms = 42, resume 7, 7 ms = 98 symbols: 203, and the waits for a start in which 7 symbols fit
    assert 203 / 14 < 1e3 * control_plane_latency("FDD", 15, 1, "B", 7) < 203 / 14 + 0.5
    assert control_plane_latency("FDD", 15, phone=6e-3) == pytest.approx(control_plane_latency("FDD", 15) - 1e-3)
    wait = control_plane_latency("DSUUD", 15, any_slot=True) - control_plane_latency("DSUUD", 15)
    assert wait == pytest.approx(1.2e-3)
    # IMT-2020 asks for 20 ms (ITU-R M.2410)
    assert max(r["propagon_ms"] for r in rows) < 20
    with pytest.raises(ValueError, match="does not fit"):
        control_plane_latency("DDDSU", 30, prach_symbols=None)         # 1 ms preamble, 0.5 ms of uplink
    with pytest.raises(ValueError):
        control_plane_latency(mapping="C")


def test_latency_options():
    assert processing_symbols(30, 1) == (10, 12)
    dl, ul = tdd_masks("DSU", (10, 2, 2))
    assert dl.sum() == 24 and ul.sum() == 16 and len(dl) == 42
    asked = latency_samples("UL", "DDDSU", grant="dynamic")
    ready = latency_samples("UL", "DDDSU")
    assert np.all(asked >= ready) and asked.mean() > ready.mean() + 1e-3
    for bad in (dict(pattern="DXU"), dict(direction="SL"), dict(capability=2, scs_khz=120),
                dict(direction="UL", mapping="B", symbols=3), dict(grant="dynamic")):
        with pytest.raises(ValueError):
            latency_samples(**bad)


@pytest.mark.parametrize("pattern", ["FDD", "DDDSU", "DSUUD", "DUDU"])
@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_simulated_latency_equals_the_analysis(pattern, direction):
    b = bearer_for(85)
    b.pdcp.out_of_order = True                                        # no waiting for retransmitted packets in front
    pk = poisson(300, 10, 100, direction)
    for bler in (0.0, 0.2):
        r = ProtocolBench(pk, {"x": b}, pattern=pattern, duration=10, bler=bler, retx_gain=1e12,
                          stack=dict(grant="configured")).run()
        f = r.flows()["x"]
        assert f["delivered"] == 1.0
        assert f["mean_ms"] == pytest.approx(1e3 * user_plane_latency(direction, pattern, 30, p=bler), rel=0.03)


def test_scheduling_request_by_hand():
    """One uplink packet on DDDSU at 30 kHz (N1 = 10, N2 = 12 symbols), counted
    in symbols from the start of slot 0. The packet arrives at 2.8 and is
    ready after N2/2, so the UE finds it in slot 1. The request goes out in
    symbol 12 of slot 3 (54), is received at 55 + N1/2 = 60 and known to the
    scheduler at 65: after the start of slot 3, the grant slot of the PUSCH
    in slot 4. The PUSCH follows in slot 9 (126 to 140) and is decoded at
    145. With a configured grant slot 4 (56 to 70) is used: 75."""
    sym = 0.5e-3 / 14
    pk = Packets(np.zeros(1, int), np.array([0.1e-3]), np.array([800.0]), np.array([math.inf]), np.zeros(1, int), ["x"],
                 "UL")
    for grant, end in (("dynamic", 145), ("configured", 75)):
        r = ProtocolBench(pk, {"x": 85}, duration=0.05, bler=0.0, stack=dict(grant=grant, sr_period=1)).run()
        assert r.packets("UL")["done"][0] == pytest.approx(end * sym, abs=1e-9)


# ---------------------------------------------------------------------- packets
def test_ip_packets():
    p = ip_packets(3003, 77, user=5, flow=2)
    assert [len(x) for x in p] == [1500, 1496, 7]                     # no packet too short for its tag
    assert [ip_tag(x) for x in p] == [77, 78, 79] and min(map(len, p)) >= 4
    h = p[0][:20]
    s = sum(int.from_bytes(h[i:i + 2], "big") for i in range(0, 20, 2))
    assert (s & 0xFFFF) + (s >> 16) == 0xFFFF                         # the header checksum holds
    assert ip_packets(1, 9) == [(9).to_bytes(4, "big")]


@pytest.mark.parametrize("secure", [False, True])
def test_contents_survive_the_stack(secure):
    """Packets of every size arrive unchanged through SDAP, PDCP, RLC and
    MAC, with ciphering and integrity protection too."""
    rng = np.random.default_rng(3)
    b = [bearer_for(9), bearer_for(1)]
    if secure:
        b = [replace(x, pdcp=replace(x.pdcp, security=Security(rng.bytes(16), rng.bytes(16), i)))
             for i, x in enumerate(b)]
    got = {"DL": [], "UL": []}
    s = UserStack(b, deliver=lambda d, p, now: got[d].append(p))
    sent = {d: [rng.bytes(int(rng.integers(1, 300 if secure else 1500))) for _ in range(20 if secure else 80)]
            for d in ("DL", "UL")}
    for d, ps in sent.items():
        for i, p in enumerate(ps):
            s.send(d, i % 2, p, 0.0)
    t = 0.0
    while not s.idle() and t < 3:
        for d in ("DL", "UL"):
            pdu, used = s.build(d, 700, t)
            assert len(pdu) == 700 and used <= 700
            s.receive(d, pdu, t + 4e-4)
        t += 5e-4
        s.tick(t)
    for d in sent:
        assert sorted(got[d]) == sorted(sent[d])
    assert s.stats["malformed"] == 0


def mixed(users, t, files=2.0, seed=0):
    return Packets.concat([
        XRTraffic("VR", rate_mbps=15).arrivals(users, t, seed=seed).named("video"),
        PeriodicTraffic.pose_ul().arrivals(users, t, seed=seed + 1).named("pose"),
        FTPModel3(files, 1e6).arrivals(users, t, seed=seed + 2).named("file"),
        FTPModel3(files, 5e4).arrivals(users, t, seed=seed + 3).named("upload", "UL")])


FLOWS = dict(video=80, pose=3, file=9, upload=9)


def test_acknowledged_mode_recovers_what_harq_loses():
    pk = Packets.concat([poisson(300, 2, 1200, "DL", "am"), poisson(300, 2, 1200, "DL", "um", seed=1),
                         poisson(100, 2, 1200, "UL", "am_ul", seed=2)])
    r = ProtocolBench(pk, dict(am=9, um=2, am_ul=9), duration=2.3, bler=0.1, retx_gain=1.0, harq_max_tx=1).run()
    f, t = r.flows(), r.driver.totals()
    assert f["am"]["delivered"] == 1.0 and f["am_ul"]["delivered"] == 1.0
    assert 0.8 < f["um"]["delivered"] < 0.95                          # 10 % of the transport blocks are lost
    assert t["rlc_dl"]["retx_pdus"] > 20 and t["rlc_ul"]["status_tx"] > 10
    assert t["pdcp_ul"]["lost"] > 0                                   # the UE's PDCP gave up on UM packets
    assert t["lost_blocks"]["DL"] > 0


def test_uplink_needs_a_request_and_reports():
    pk = PeriodicTraffic(20, 200, 50, "UL").arrivals(3, 2.0, seed=1).named("x")
    asked = ProtocolBench(pk, {"x": 3}, n_users=3, duration=2.0, bler=0.0).run()
    free = ProtocolBench(pk, {"x": 3}, n_users=3, duration=2.0, bler=0.0, stack=dict(grant="configured")).run()
    a, b = asked.flows()["x"], free.flows()["x"]
    assert a["delivered"] == b["delivered"] == 1.0
    assert a["mean_ms"] > b["mean_ms"] + 1.5
    m = asked.driver.totals()["mac"]
    assert m["ue_sr"] >= 0.9 * len(pk) and m["ue_bsr_regular"] >= 0.9 * len(pk)
    assert free.driver.totals()["mac"]["ue_sr"] == 0


def test_periodic_uplink_does_not_stall():
    # new data joins waiting data, which triggers no report: the network has to keep asking
    pk = PeriodicTraffic.pose_ul().arrivals(1, 1.0, seed=2).named("pose")
    f = ProtocolBench(pk, {"pose": 3}, duration=1.0, bler=0.0).run().flows()["pose"]
    assert f["delivered"] == 1.0 and f["p99_ms"] < 10


def test_qos_scheduler_protects_the_deadline():
    U, T = 8, 1.0
    pk = mixed(U, T, files=6.0)
    out = {s: ProtocolBench(pk, FLOWS, n_users=U, duration=T, scheduler=s, dl_bits=np.linspace(9000, 36000, U),
                            ul_bits=8000).run() for s in ("pf", "qos")}
    pf, qos = (out[s].flows()["video"]["in_time"] for s in ("pf", "qos"))
    assert out["pf"].use["DL"] > 0.9
    assert qos > 0.97 and qos > pf + 0.03
    s = out["qos"].summary()
    assert 0 < s["overhead"]["DL"]["headers"] < 0.05


def test_driver_checks_its_input():
    pk = poisson(10, 1, 100, "DL")
    with pytest.raises(ValueError):
        StackDriver(pk, {}, 1)
    with pytest.raises(ValueError):
        StackDriver(pk, {"x": 9}, 1, grant="never")
    with pytest.raises(ValueError):
        StackDriver(pk, {"x": 9}, 2).attach(ProtocolBench(pk, {"x": 9}, n_users=1))


# ------------------------------------------------------------ network simulation
@pytest.fixture(scope="module")
def indoor():
    return sbfd_scenario("InH-FR1", per_cell=1)


@pytest.mark.parametrize("frame", [FrameConfig.tdd(), FrameConfig.sbfd(2), FrameConfig.dynamic()])
def test_stack_over_the_network(indoor, frame):
    radio = dict(indoor)
    lb = radio.pop("lb")
    U, n = len(lb.ues), 160
    pk = mixed(U, n * 5e-4 - 0.02, files=8.0)
    r = StackSimulation(lb, pk, FLOWS, n_slots=n, frame=frame, radio=radio).run()
    f = r.flows()
    assert set(f) == set(FLOWS)
    assert f["video"]["delivered"] > 0.9 and f["pose"]["delivered"] > 0.95 and f["file"]["delivered"] > 0.8
    assert r.radio.dl.packets["names"] == pk.names                    # the radio's own metrics work on them
    assert r.radio.latency("DL")["packet"].min() > 5e-4
    assert r.radio.dl.delivered_bits.sum() >= r.packets("DL")["acked_bits"].sum()
    assert r.driver.totals()["mac"]["malformed"] == 0


def test_the_hook_leaves_the_radio_alone(indoor):
    """Without stacks the duplex simulation still fills its own buffers."""
    pk = FTPModel3(20.0, 1e4).arrivals(len(indoor["lb"].ues), 0.03, seed=1).named("x")
    r = DuplexSimulation(traffic=pk, n_slots=60, **indoor).run()
    assert np.isfinite(r.dl.packets["done"]).any()


# ------------------------------------------------------------------------- pcap
def test_pcap(tmp_path):
    pk = Packets.concat([poisson(100, 0.5, 3000, "DL", "a"), poisson(100, 0.5, 400, "UL", "b", seed=1)])
    r = ProtocolBench(pk, dict(a=9, b=8), duration=0.5, stack=dict(record=[0])).run()
    n = write_pcap(tmp_path / "x.pcap", r.driver)
    raw = (tmp_path / "x.pcap").read_bytes()
    assert n == len(r.driver.log) > 50 and raw[:4] == bytes.fromhex("d4c3b2a1")
    size = int.from_bytes(raw[32:36], "little")
    pdu = r.driver.log[0][5]
    assert raw[40:40 + size].endswith(b"\1" + pdu) and raw[68:74] == b"mac-nr"
    assert sum(len(decode_mac_pdu(e[5], e[1] == "UL")[0]) for e in r.driver.log) >= n
    assert any("AM, SN Len=18" in o for o in wireshark_options(r.driver))


@pytest.mark.skipif(shutil.which("tshark") is None, reason="needs tshark")
def test_wireshark_reads_the_same_headers():
    tool = Path(__file__).parents[1] / "tools" / "check_wireshark.py"
    assert subprocess.run([sys.executable, str(tool)], capture_output=True, timeout=100).returncode == 0
