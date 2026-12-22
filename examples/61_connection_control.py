"""The network stack, connection control (v4.2): phones that connect, sleep,
get paged and move between cells, with the real messages of TS 38.331.

Follows the messages of one phone, checks the set-up times, the random access
channel and the power of a phone against 3GPP reports, shows what sleep
cycles cost and save, and compares handovers with the calibrated mobility
model. Runs in about 4 minutes; pass a file name to save the results as JSON.
"""
import json
import math
import sys

import numpy as np

from propagon.stack import (ControlConfig, DriveTest, DrxConfig, NrCell, PowerModel, ProtocolBench, RachLoad,
                            RadioTrace, beta_arrivals, compare_tr37868, compare_tr37910_control, compare_tr38840,
                            read_message, write_rrc_pcap)
from propagon.system import Handover, MobilitySimulation, Packets, TapFading, network_36839
from propagon.system.mobility import Hotspot

OUT = {}


def packets(times, n_bytes, name, direction, users=0, budget=math.inf):
    """Packets of one flow at the given times."""
    n = len(times)
    return Packets(np.broadcast_to(users, n).astype(int), np.asarray(times, float),
                   np.broadcast_to(8.0 * np.asarray(n_bytes, float), n).copy(), np.full(n, budget), np.zeros(n, int),
                   [name], direction)


# 1. A message arrives for a phone in idle mode: paging, random access, connection, security, data
run = ProtocolBench(packets([0.5], 200, "chat", "DL"), {"chat": 9}, duration=2.0, control=ControlConfig()).run()
OUT["ladder"] = [dict(ms=round(1e3 * s.sent, 1), direction=s.direction, name=s.name, bytes=len(s.data))
                 for s in run.messages()]
for m in OUT["ladder"]:
    print(f"{m['ms']:8.1f} ms  {'network' if m['direction'] == 'DL' else 'phone  '}  {m['name']:28s} {m['bytes']:3d} "
          "bytes")
OUT["packet_ms"] = round(1e3 * float(run.packets("DL")["done"][0] - 0.5), 1)
print("the packet arrives after", OUT["packet_ms"], "ms; most of it is the wait for the paging occasion")
request = run.messages()[1]
print("inside the request:", read_message("UL-CCCH", request.data)[1])

# 2. Connection set-up times: every value of the 3GPP self evaluation (TR 37.910)
rows = compare_tr37910_control()
OUT["tr37910_control"] = []
for pattern in ("FDD", "DDDSU", "DSUUD", "DUDU"):
    e = [r["propagon_ms"] / r["ms"] - 1 for r in rows if r["pattern"] == pattern]
    OUT["tr37910_control"].append(dict(pattern=pattern, values=len(e), mean_error=round(float(np.mean(np.abs(e))), 4),
                                       max_error=round(float(np.max(np.abs(e))), 4)))
    print(f"{pattern:6s} {len(e):3d} values, mean difference {100 * np.mean(np.abs(e)):.1f} %, largest "
          f"{100 * np.max(np.abs(e)):.1f} %")

# 3. Thousands of devices ask for a connection within ten seconds: the simulation behind TR 37.868, then NR
OUT["tr37868"] = compare_tr37868()
for r in OUT["tr37868"]:
    if r["duplex"] == "fdd" and r["measure"].startswith(("Access Success", "Access Delay (ms): Av", "Collision")):
        when = "spread over 60 s" if r["model"] == 1 else "burst of 10 s"
        print(f"{when:16s} {r['devices']:6d} devices  {r['measure']:27s} 3GPP {r['tr']:6.2f}  "
              f"Propagon {r['propagon']:6.2f}")
OUT["nr_load"] = []
for devices, barring in ((10_000, None), (30_000, None), (30_000, (0.5, 4.0)), (30_000, (0.1, 4.0))):
    r = RachLoad.nr(barring=barring).run(beta_arrivals(devices, 10.0, 1), 1)
    x = r.summary()
    OUT["nr_load"].append(dict(devices=devices, barring=barring, success=round(x["success"], 4),
                               delay_ms=round(x["delay_ms"]["mean"], 1), barred_s=round(float(np.mean(r.barred_s)), 1)))
    print(OUT["nr_load"][-1])

# 4. The power of a phone: Propagon among the companies of TR 38.840
OUT["tr38840"] = compare_tr38840()
for r in OUT["tr38840"]:
    print(f"{r['case']:16s} {r['state']:12s} companies {r['low']:6.2f} to {r['high']:6.2f} %, median "
          f"{r['median']:6.2f} %, Propagon {r['propagon']:6.2f} %")

# 5. Sleep between video frames: 60 frames per second, 30 Mbit/s, 15 ms for every frame
rng, n = np.random.default_rng(1), 60 * 10
at = 1.010 + np.arange(n) / 60 + np.clip(rng.normal(0, 2e-3, n), -4e-3, 4e-3)                     # jitter of TR 38.838
video = packets(at, np.round(30e6 / 60 / 8 * np.clip(rng.normal(1, 0.105, n), 0.5, 1.5)), "video", "DL")
traffic = Packets.concat([video, packets([0.1], 100, "start", "UL")])                             # connects first
OUT["sleep"] = []
for name, drx in (("always awake", None),
                  ("cycle of 40 ms", DrxConfig(0.040, 0.010, 0.010)),
                  ("cycle of 10 ms", DrxConfig(0.010, 0.004, 0.004)),
                  ("one video frame, wakes with it", DrxConfig(1 / 60, 0.010, 0.004, start=6)),
                  ("one video frame, wakes too late", DrxConfig(1 / 60, 0.010, 0.004, start=15))):
    r = ProtocolBench(traffic, {"video": 80, "start": 9}, duration=11.2, bler=0.1,
                      control=ControlConfig(drx=drx, inactivity=math.inf)).run()
    p, slot = r.packets("DL"), r.driver.clock.slot_s
    late = np.where(np.isnan(p["done"]), math.inf, p["done"] - p["t"])
    power = PowerModel().evaluate(r.driver.activity[0][round(1 / slot):round(11 / slot)], slot).power
    OUT["sleep"].append(dict(setting=name, in_time=round(float(np.mean(late <= 0.015)), 4),
                             median_ms=round(1e3 * float(np.median(late)), 1), power=round(power, 1)))
    print(OUT["sleep"][-1])

# 6. A message every 8 seconds: how long should a phone stay connected after the last one?
users, seconds = 4, 60.0
n = rng.poisson(users * seconds / 8)
chat = packets(np.sort(rng.uniform(0.5, seconds - 2, n)), 1000, "chat", "DL", rng.integers(users, size=n))
OUT["stay"] = []
for wait, drx in ((0.5, DrxConfig()), (5.0, DrxConfig()), (20.0, DrxConfig()), (5.0, None)):
    r = ProtocolBench(chat, {"chat": 9}, users, seconds, control=ControlConfig(inactivity=wait, drx=drx)).run()
    f = r.flows()["chat"]
    OUT["stay"].append(dict(seconds=wait, drx=drx is not None, delay_ms=round(f["mean_ms"]), messages=len(r.messages()),
                            power=round(float(np.mean([r.power(u).power for u in range(users)])), 2)))
    print(OUT["stay"][-1])

# 7. A phone in a car passes two street sites during a call: 90 km/h, 500 m from site to site
seconds, metres = 20.0, 90 / 3.6 * np.arange(2000) / 100
trace = RadioTrace(np.stack([15 - 128.1 - 37.6 * np.log10(np.hypot(metres - x, 30) / 1000) for x in (0, 500)], 1))
call = Packets.concat([packets(np.arange(0.2, seconds - 0.2, 0.02), 160, d.lower(), d) for d in ("DL", "UL")])
cells = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]
OUT["drive"] = []
for name, how in (("own preamble in the new cell", {}), ("shared preambles", dict(dedicated=False)),
                  ("no handover: the link is lost", dict(offset_db=15.0, ttt=5.12))):
    drive = DriveTest(cells, call, {"dl": 1, "ul": 1}, duration=seconds, traces=[trace], seed=1,
                      control=ControlConfig(inactivity=math.inf, **how)).run()
    (move,), p = drive.moves(), drive.packets("DL")
    OUT["drive"].append(dict(case=name, kind=move.kind, interruption_ms=round(1e3 * move.interruption, 1),
                             lost=int(np.isnan(p["done"]).sum()),
                             longest_ms=round(1e3 * float(np.nanmax(p["done"] - p["t"])))))
    print(OUT["drive"][-1])

# 8. Handovers of the real messages and of the calibrated mobility model on the same ways and channels (TR 36.839)
OUT["handovers"] = []
for case, speed, number, users, seeds in (("macro-only", 30, 3, 8, (100, 101, 102, 103)),
                                          ("hotspot", 60, 1, 10, (100,)), ("hotspot", 60, 3, 10, (100,))):
    net, rule, seconds = network_36839(case), Handover.set_36839(number), 40.0
    around = Hotspot(net.cells[net.cells_in("pico")[0]].position[:2], 100.0) if case == "hotspot" else None
    ticks = np.arange(0.05, seconds - 0.05, 0.2)
    data = packets(np.tile(ticks, users), 500, "x", "DL", np.repeat(np.arange(users), len(ticks))).sort()
    count = dict(case=case, speed=speed, set=number, user_seconds=users * seconds * len(seeds), handovers=0,
                 lost_links=0, model_handovers=0, model_failures=0, delivered=[])
    for seed in seeds:
        r = DriveTest(net, data, {"x": 9}, users, seconds, around, speed, load=1.0, seed=seed,
                      radio=dict(fading=TapFading("ETU", 2, 15e3)),
                      control=ControlConfig(offset_db=rule.a3_offset_db, ttt=rule.ttt, filter_k=rule.filter_k,
                                            inactivity=math.inf)).run()
        m = MobilitySimulation(net, rule, around, speed_kmh=speed, duration=seconds, n_ues=users, seed=seed,
                               fading=TapFading("ETU", 2, 15e3)).run()
        count["handovers"] += sum(x.kind == "handover" and x.arrived is not None for x in r.moves())
        count["lost_links"] += sum(x.kind == "reestablishment" for x in r.moves())
        count["model_handovers"] += m.n_ho()
        count["model_failures"] += m.n_hof()
        count["delivered"].append(r.flows()["x"]["delivered"])
    count["delivered"] = round(float(np.mean(count["delivered"])), 4)
    OUT["handovers"].append(count)
    print(count)

# 9. The connection messages of the drive for Wireshark: no settings needed
print(write_rrc_pcap("connections.pcap", drive.driver), "messages in connections.pcap")

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
