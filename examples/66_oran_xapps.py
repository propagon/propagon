"""The network stack, O-RAN (v4.4): control programs (xApps) that watch and
steer a simulated 5G network over the E2 interface.

Writes a first xApp in 20 lines, looks at the messages between the controller
and a base station, keeps promises to network slices, finds out how quickly a
controller has to react, empties a full cell, saves energy over a day, follows
the wishes of an operator, and lets two xApps get in each other's way. Runs in
about 3 minutes; pass a file name to save the results as JSON.
"""
import json
import sys

import numpy as np

from propagon.oran import (EnergySaver, Label, LoadBalancer, Monitor, Ric, SliceAssurance, TrafficSteering, XApp,
                           slice_policy, steering_policy, write_e2_pcap)
from propagon.stack import Download, DriveTest, Meter, NrCell, ProtocolBench, RadioTrace, RrmPolicyRatio, Slice
from propagon.system import Packets, PeriodicTraffic, XRTraffic

OUT = {}
PUBLIC, WORK = Slice(1, 1), [Slice(2, i) for i in (1, 2, 3)]          # phones of everybody, customers with promises
DELAY, VOLUME, BLOCKS = "DRB.RlcSduDelayDl", "DRB.MacSduTransmittedVolumeDL", "RRU.PrbUsedDl"
CELLS = [NrCell(pci=i + 1, identity=1600 + i, prbs=24, fc=3.5e9 + i * 50e6) for i in range(3)]  # three carriers


def video(users, seconds, mbps, seed=1, name="video"):
    """60 pictures per second for every one of ``users`` phones."""
    return XRTraffic("VR", rate_mbps=mbps).arrivals(users, seconds, seed=seed).named(name)


def late(result, limit, start=1.0, end=np.inf):
    """Share of the pictures that arrive after more than ``limit`` seconds, or never."""
    p = result.packets()
    k = (p["t"] >= start) & (p["t"] < end)
    return float(np.mean(~(p["done"] - p["t"] <= limit)[k]))


# 1. A first xApp: more resources for a slice as long as its packets wait too long, slowly less when they do not
class KeepDelay(XApp):
    def __init__(self, slice, limit_ms):
        self.slice, self.limit, self.history = slice, limit_ms, []

    def on_node(self, node):                                          # a base station has connected
        self.share = 0
        self.measure({DELAY: [Label(slice=self.slice)]}, every=0.1, cell=node.cells[0].pci)

    def on_report(self, report):                                      # its measurements arrive every 100 ms
        delay = report.get(DELAY, slice=self.slice)                   # in units of 0.1 ms
        if delay is not None:
            self.share = min(self.share + 10, 100) if delay / 10 > self.limit else max(self.share - 1, 0)
            self.set_shares(report.cell, {self.slice: RrmPolicyRatio(minimum=self.share)})
            self.history.append((round(self.now, 2), round(delay / 10, 1), self.share))


OUT["first"] = []
for xapps in ([], [KeepDelay(WORK[0], limit_ms=10)]):
    ric = Ric(xapps)
    r = ProtocolBench(video(2, 6.0, 20), dict(video=(2, WORK[0])), n_users=6, duration=6.0, dl_bits=3000.0, ric=ric,
                      apps=[Download(user=u, qos=(9, PUBLIC)) for u in range(2, 6)]).run()
    f = r.flows(warmup=1.0)["video"]
    OUT["first"].append(dict(xapp=bool(xapps), complete=round(f["delivered"], 3), p50_ms=round(f["p50_ms"], 1),
                             p95_ms=round(f["p95_ms"], 1), others_mbps=round(sum(
                                 a.goodput(1.0) for a in r.apps.values()) / 1e6, 1)))
    print(OUT["first"][-1])
OUT["first_steps"] = xapps[0].history
print("time, delay (ms), share (%):", *OUT["first_steps"][::6])

# 2. What the base station and the controller said, and the same as a file for Wireshark
OUT["messages"] = [dict(ms=round(1e3 * m.sent, 1), to="controller" if m.up else "base station", name=m.name,
                        bytes=len(m.data)) for m in ric.log[:12]]
for m in OUT["messages"]:
    print(f"{m['ms']:7.1f} ms  to the {m['to']:12}  {m['name']:26} {m['bytes']:6} bytes")
OUT["traffic"] = {k: dict(number=n, bytes=b) for k, (n, b) in ric.traffic().items()}
print(write_e2_pcap("e2.pcap", ric), "messages in e2.pcap,", sum(len(m.data) for m in ric.log), "bytes")

# 3. Three customers were promised 15, 10 and 5 Mbit/s, but the cell only carries 22
OUT["promises"] = []
for rule in (None, "soft", "strict"):
    seen = Monitor({VOLUME: [Label(slice=s) for s in WORK]}, every=0.5)
    guard = [SliceAssurance(dict(zip(WORK, (15e6, 10e6, 5e6))), rule)] if rule else []
    ProtocolBench(apps=[Download(user=u, qos=(9, WORK[u])) for u in range(3)], n_users=3, duration=5.0, rbgs=16,
                  rbg_prbs=4, dl_bits=[1020.0, 970.0, 920.0], ric=Ric([seen, *guard])).run()
    mbps = [float(np.mean(seen.series(VOLUME, slice=s)[1][-5:])) / 0.5 / 1e3 for s in WORK]
    OUT["promises"].append(dict(rule=rule, mbps=np.round(mbps, 1).tolist(),
                                missing=round(sum(max(p - x, 0) for p, x in zip((15, 10, 5), mbps)), 1),
                                kept=sum(x > 0.95 * p for p, x in zip((15, 10, 5), mbps))))
    print(OUT["promises"][-1])


# 4. How quickly does a controller have to react? Two people with video glasses, 5 Mbit/s each, walk behind a wall
def behind_a_wall(first, seconds=12.0, dbm=-90.0, loss=25.0):
    """Received power every 10 ms: one second out of three in the shadow, with 100 ms to get there."""
    t = np.arange(0, seconds, 0.01)
    dark = (t >= first) & ((t - first) % 3.0 < 1.0)
    return RadioTrace((dbm - loss * np.convolve(np.r_[np.zeros(9), dark], np.ones(10) / 10, "valid"))[:, None])


glasses = Packets.concat([video(1, 12.0, 5, seed=1, name="a"), video(1, 12.0, 5, seed=2, name="b")])
glasses.ue[glasses.flow == glasses.names.index("b")] = 1
OUT["speed"] = []
for case, period in (("no guarantee", None), ("half of the cell for each", 0), *((None, x) for x in (
        2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02))):
    guard = [SliceAssurance({s: 5.5e6 for s in WORK[:2]}, every=period, memory=1)] if period else []
    r = DriveTest(CELLS[:1], glasses, dict(a=(2, WORK[0]), b=(2, WORK[1])), n_users=3, duration=12.0, load=0.0,
                  traces=[behind_a_wall(2.0), behind_a_wall(3.5), behind_a_wall(99.0)], scheduler="pf",
                  slices={s: RrmPolicyRatio(50) for s in WORK[:2]} if period == 0 else None,
                  apps=[Download(user=2, qos=(9, PUBLIC), start=0.5)], ric=Ric(guard)).run()
    OUT["speed"].append(dict(case=case or f"every {period:g} s", period=period or None,
                             later_50ms=round(late(r, 0.05, 1.5), 3), lost=round(late(r, 0.15, 1.5), 3),
                             download_mbps=round(r.apps["download"].goodput(1.5) / 1e6, 1)))
    print(OUT["speed"][-1])

# 5. A full cell next to an empty one: eight phones watch a video at 4.5 Mbit/s, and all of them prefer cell 1
levels = [RadioTrace(np.tile([-80.0 - 2 * u, -83.0 - 2 * u], (1400, 1))) for u in range(8)]
OUT["balance"] = []
for xapps in ([], [LoadBalancer(patience=2.0)]):
    seen = Monitor([BLOCKS, "RRC.ConnMean"])
    ric = Ric([seen, *xapps])
    r = DriveTest(CELLS[:2], video(8, 14.0, 4.5), dict(video=(2, PUBLIC)), n_users=8, duration=14.0, traces=levels,
                  load=0.0, scheduler="pf", ric=ric).run()
    OUT["balance"].append(dict(
        xapp=bool(xapps), in_time=[round(1 - late(r, 0.1, t, t + 2), 2) for t in range(2, 14, 2)],
        blocks={c: (seen.series(BLOCKS, cell=c)[1] / 24).round(2).tolist() for c in (1, 2)},
        phones={c: seen.series("RRC.ConnMean", cell=c)[1].tolist() for c in (1, 2)},
        moves=[(round(a.time, 2), a.what["phone"]) for a in ric.actions]))
    print({k: v for k, v in OUT["balance"][-1].items() if k != "blocks"})

# 6. A day of a base station with three carriers, with the loads and hours of ETSI ES 202 706-1; 2 Mbit/s per phone
rng, OUT["day"] = np.random.default_rng(4), []
strength = np.sort(rng.uniform(-100, -84, (18, 3)), 1)[:, ::-1]       # dBm, and every phone prefers another carrier
strength = np.array([np.roll(x, u) for u, x in enumerate(strength)])
for load, hours, phones in (("low", 6, 0), ("medium", 10, 11), ("busy hour", 8, 18)):
    row = dict(load=load, hours=hours, phones=phones)
    for name, xapps in (("on", []), ("saver", [EnergySaver(sleep_below=0.3, patience=2.0)])):
        ric = Ric([seen := Monitor([BLOCKS, "PEE.AvgPower"]), *xapps])
        r = DriveTest(CELLS, video(phones, 11.0, 2) if phones else None, dict(video=(2, PUBLIC)) if phones else None,
                      n_users=max(phones, 1), duration=11.0, load=0.0, scheduler="pf", ric=ric,
                      traces=[RadioTrace(np.tile(x, (1100, 1))) for x in strength[:max(phones, 1)]],
                      meter=Meter(watts=1.0)).run()                   # power in the units of TR 38.864
        end = [[seen.series(m, cell=c.pci)[1][-5:].mean() for c in CELLS] for m in (BLOCKS, "PEE.AvgPower")]
        done = r.packets()["done"] - r.packets()["t"] if phones else np.full(1, np.nan)
        row[name] = dict(blocks=np.round(np.array(end[0]) / 24, 2).tolist(), power=round(float(sum(end[1])), 1),
                         asleep=int(sum(ric.run.asleep)),
                         p95_ms=round(1e3 * float(np.nanpercentile(done[len(done) // 2:], 95)), 1) if phones else None)
    OUT["day"].append(row)
    print(row)
day = {k: sum(x["hours"] * x[k]["power"] for x in OUT["day"]) for k in ("on", "saver")}
OUT["day_saving"] = round(1 - day["saver"] / day["on"], 3)
print(f"energy of a day: {100 * OUT['day_saving']:.1f} % less")

# 7. The wishes of the operator arrive while the network runs: a promise after 3 s, a cell of its own after 6 s
promise = slice_policy(WORK[0], guaranteed_dl=15e6, id="promise")
own_cell = steering_policy(slice=WORK[0], shall=CELLS[1:2], id="own cell")
seen = Monitor({VOLUME: [Label(slice=s) for s in (WORK[0], PUBLIC)]}, every=0.5)
ric = Ric([seen, SliceAssurance(), TrafficSteering()])
DriveTest(CELLS[:2], n_users=3, duration=9.0, load=0.0, scheduler="pf", ric=ric,
          traces=[RadioTrace(np.tile([-80.0, -88.0], (900, 1)))] * 3,
          apps=[Download(user=u, qos=(9, WORK[0] if u == 0 else PUBLIC), start=0.5) for u in range(3)],
          actions=[(3.0, lambda _: ric.put_policy(promise)), (6.0, lambda _: ric.put_policy(own_cell))]).run()
OUT["wishes"] = []
for start, end in ((1.5, 3.0), (4.0, 6.0), (7.0, 9.0)):
    row = {}
    for name, s in (("customer", WORK[0]), ("others", PUBLIC)):
        got = [seen.series(VOLUME, cell=c, slice=s) for c in (1, 2)]
        row[name] = round(sum(float(np.nansum(v[(t > start + 0.1) & (t < end + 0.1)])) for t, v in got) / (
            end - start) / 1e3, 1)
    OUT["wishes"].append(dict(start=start, end=end, **row))
    print(OUT["wishes"][-1])
OUT["status"] = {p.id: [(round(t, 2), s["enforceStatus"]) for t, s in p.history] for p in (promise, own_cell)}
print(OUT["status"])

# 8. One xApp wants to send a phone to the cell that another one wants to switch off at the same moment
few = PeriodicTraffic(2.0, 1750, direction="DL").arrivals(2, 6.0, seed=1).named("data")
OUT["conflict"] = []
for xapps in ([LoadBalancer(high=0.5, patience=2.0), EnergySaver(patience=3.0)],
              [EnergySaver(patience=3.0), LoadBalancer(high=0.5, patience=2.0)]):
    ric = Ric(xapps)
    DriveTest(CELLS[:2], few, dict(data=9), n_users=2, duration=6.0, load=0.0, ric=ric,
              traces=[RadioTrace(np.tile([-80.0, -88.0], (600, 1)))] * 2).run()
    OUT["conflict"].append([dict(time=round(a.time, 3), xapp=a.xapp, kind=a.kind, outcome=a.outcome, reason=a.reason)
                            for a in ric.actions])
    print(*OUT["conflict"][-1], sep="\n")

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
