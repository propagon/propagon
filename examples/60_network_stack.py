"""The network stack, layer 2 (v4.1): real SDAP, PDCP, RLC and MAC packets
over a simulated radio.

Follows one packet through the layers, checks the latency against
TR 37.910, shows what scheduling requests, retransmissions and QoS-aware
scheduling do to real traffic, and ends with a network of 21 cells and a
capture for Wireshark. Runs in about 6 minutes; pass a file name to save the
results as JSON.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from propagon.stack import (LCID, ProtocolBench, StackSimulation, UserStack, bearer_for, compare_tr37910, decode_bsr,
                            decode_header, decode_mac_pdu, flow_statistics, ip_packets, latency_samples,
                            user_plane_latency, wireshark_options, write_pcap)
from propagon.system import DuplexSimulation, FTPModel3, Packets, PeriodicTraffic, XRTraffic
from propagon.system.duplex_sim import FrameConfig, sbfd_scenario

OUT = {}


def flow(model, users, duration, name, direction="DL", seed=0):
    """Arrivals of a traffic model as one named flow."""
    p = model.arrivals(users, duration, seed=seed)
    p.names, p.direction, p.flow_dir = [name], direction, [direction]
    return p


# 1. One packet through the layers: an uplink packet of 300 bytes in two transport blocks
user = UserStack([bearer_for(9)])
user.send("UL", 0, ip_packets(300, tag=1, uplink=True)[0], now=0.0)
user.tick(0.0)
print("scheduling request:", user.ue_mac.scheduling_request(0.0))
for size, now in ((200, 0.001), (200, 0.002)):
    pdu, used = user.build("UL", size, now)
    sdus, control, padding = decode_mac_pdu(pdu, uplink=True)
    for lcid, sdu in sdus:
        h = decode_header(sdu, "AM", 18)
        print(f"  {size}-byte block: LCID {lcid}, RLC SN {h['sn']} from byte {h['so']}, {len(sdu) - h['size']} bytes, "
              f"poll {h['poll']}, {padding} bytes of padding")
    for lcid, body in control:
        print(f"    buffer status report ({'short' if lcid == LCID.SHORT_BSR else 'long'}):", decode_bsr(lcid, body))
    user.receive("UL", pdu, now)

# 2. Latency of the air interface: every value of the 3GPP self evaluation (TR 37.910)
rows = compare_tr37910()
err = defaultdict(list)
for r in rows:
    err[r["link"], r["pattern"]].append(abs(r["propagon_ms"] / r["ms"] - 1))
OUT["tr37910"] = [dict(link=k[0], pattern=k[1], values=len(e), mean_error=round(float(np.mean(e)), 4),
                       max_error=round(float(np.max(e)), 4)) for k, e in err.items()]
for r in OUT["tr37910"]:
    print(f"{r['link']} {r['pattern']:6s} {r['values']:3d} values, mean difference {100 * r['mean_error']:.1f} %, "
          f"largest {100 * r['max_error']:.1f} %")

# 3. The simulated stack has the same latency, and shows what asking for uplink resources costs
OUT["latency"] = []
for pattern in ("FDD", "DDDSU", "DSUUD", "DUDU"):
    for direction, grant in (("DL", "configured"), ("UL", "configured"), ("UL", "dynamic")):
        rng = np.random.default_rng(1)
        n = 3000
        pk = Packets(np.zeros(n, int), np.sort(rng.uniform(0, 29.9, n)), np.full(n, 800.0), np.full(n, np.inf),
                     np.zeros(n, int), ["x"], direction)
        sim = ProtocolBench(pk, {"x": 85}, pattern=pattern, duration=30, bler=0.0, stack=dict(grant=grant)).run()
        got = sim.flows()["x"]
        row = dict(pattern=pattern, direction=direction, grant=grant, simulated_ms=round(got["mean_ms"], 3),
                   analysis_ms=round(1e3 * user_plane_latency(direction, pattern, 30, grant=grant), 3),
                   p99_ms=round(got["p99_ms"], 3))
        OUT["latency"].append(row)
        print(f"{pattern:6s} {direction} {grant:10s} simulated {row['simulated_ms']:.2f} ms, "
              f"analysis {row['analysis_ms']:.2f} ms")
print("(the simulated users may ask for uplink resources every 10 slots, the analysis lets them ask in any symbol)")
print("best case, 2-symbol mini-slots, FDD 30 kHz, fast UE:",
      f"{1e3 * latency_samples('DL', 'FDD', 30, 2, 'B', 2).mean():.2f} ms")

# 4. Acknowledged and unacknowledged mode when HARQ is not enough
OUT["rlc"] = []
rng = np.random.default_rng(2)
for tx in (1, 2, 3, 4):
    n = 4000
    pk = Packets(np.zeros(n, int), np.sort(rng.uniform(0, 19.0, n)), np.full(n, 9600.0), np.full(n, np.inf),
                 np.arange(n) % 2, ["am", "um"], "DL")
    r = ProtocolBench(pk, dict(am=9, um=2), duration=20, bler=0.1, retx_gain=1.0, harq_max_tx=tx).run()
    f = r.flows()
    OUT["rlc"].append(dict(harq_transmissions=tx, **{f"{m}_{k}": round(float(f[m][k]), 4) for m in ("am", "um")
                                                    for k in ("delivered", "mean_ms", "p99_ms")}))
    print(f"up to {tx} HARQ transmissions: AM {100 * f['am']['delivered']:.2f} % delivered (99 % within "
          f"{f['am']['p99_ms']:.0f} ms), UM {100 * f['um']['delivered']:.2f} % ({f['um']['p99_ms']:.0f} ms)")

# 5. QoS: video for ten headsets next to file downloads, with and without a scheduler that knows deadlines
OUT["qos"] = []
U, T = 10, 2.0
for files in (1.0, 2.0, 3.0, 4.0, 5.0):
    pk = Packets.concat([flow(XRTraffic("VR", rate_mbps=15), U, T, "video", seed=1),
                         flow(PeriodicTraffic.pose_ul(), U, T, "pose", "UL", seed=2),
                         flow(FTPModel3(files, 1e6), U, T, "files", seed=4)])
    row = dict(files_per_s=files)
    for sched in ("pf", "qos"):
        r = ProtocolBench(pk, dict(video=80, pose=3, files=9), n_users=U, duration=T, scheduler=sched,
                          dl_bits=np.linspace(12000, 40000, U), ul_bits=8000).run()
        f = r.flows()
        row[sched] = dict(load=round(r.use["DL"], 3), video_in_time=round(f["video"]["in_time"], 4),
                          video_p99_ms=round(f["video"]["p99_ms"], 2), files_mbps=round(f["files"]["goodput_mbps"], 1))
    OUT["qos"].append(row)
    print(f"{files:.0f} files/s per user, load {row['pf']['load']:.2f}: video in time "
          f"{100 * row['pf']['video_in_time']:.1f} % (proportional fair), "
          f"{100 * row['qos']['video_in_time']:.1f} % (QoS-aware)")

# 6. A network of 21 cells: ideal buffers, the real stack with the same scheduler and with the QoS-aware one,
#    TDD against subband full duplex (the first 0.2 s are left out: link adaptation has to settle)
radio = sbfd_scenario("UMa-FR1", per_cell=3)
lb = radio.pop("lb")
U, slots, warmup = len(lb.ues), 1000, 0.2
T = slots * 5e-4
pk = Packets.concat([flow(XRTraffic("VR"), U, T - 0.05, "video", seed=1),
                     flow(PeriodicTraffic.pose_ul(), U, T - 0.05, "pose", "UL", seed=2),
                     flow(FTPModel3(2.0), U, T - 0.05, "files", seed=3),
                     flow(FTPModel3(2.0, 5e4), U, T - 0.05, "uploads", "UL", seed=4)])
flows = dict(video=80, pose=3, files=9, uploads=9)
OUT["network"] = []
for name, frame in (("TDD DDDSU", FrameConfig.tdd()), ("SBFD XXXXU", FrameConfig.sbfd(2))):
    ideal = DuplexSimulation(lb, frame=frame, traffic=pk, n_slots=slots, **radio).run()
    runs = dict(ideal={**flow_statistics(ideal.dl.packets, T, warmup=warmup),
                       **flow_statistics(ideal.ul.packets, T, warmup=warmup)})
    for sched in ("pf", "qos"):
        real = StackSimulation(lb, pk, flows, n_slots=slots, frame=frame, scheduler=sched, radio=radio).run()
        runs["stack_" + sched] = real.flows(warmup)
    for f in flows:
        row = {f"{who}_{k}": round(float(x[f][k]), 4) for who, x in runs.items() for k in ("p50_ms", "p95_ms", "in_time")}
        OUT["network"].append(dict(frame=name, flow=f, packets=runs["ideal"][f]["packets"], **row))
        print(f"{name} {f}: median latency {row['ideal_p50_ms']:.2f} ms with ideal buffers, {row['stack_pf_p50_ms']:.2f} ms "
              f"with the stack, {row['stack_qos_p50_ms']:.2f} ms with the QoS-aware scheduler; in time "
              + ", ".join(f"{100 * row[who + '_in_time']:.1f} %" for who in runs))
    OUT.setdefault("overhead", {})[name] = {d: {k: round(v, 4) for k, v in x.items()}
                                            for d, x in real.overhead().items()}

# 7. A capture that Wireshark opens
drv = ProtocolBench(flow(FTPModel3(20.0, 2e4), 1, 0.5, "files"), dict(files=9), duration=0.5,
                    stack=dict(record=True, sdap=False)).run().driver
print(write_pcap("network_stack.pcap", drv), "MAC PDUs in network_stack.pcap; open it with")
print("  wireshark network_stack.pcap", " ".join(f"'{o}'" if " " in o else o for o in wireshark_options(drv)))

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, indent=1)
