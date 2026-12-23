"""The network stack, servers at the edge (v4.5): computers next to the cells
that work for the phones.

Drives from one cell to the next while the server stays, is found again or
moves along; looks at the messages that tell the phone; moves a server in the
middle of a download; finds out where the time of a task goes when computers
are busy; and shares a neural network between a phone and a server. Runs in
about a minute; pass a file name to save the results as JSON.
"""
import json
import sys

import numpy as np

from propagon.stack import (Download, DriveTest, EdgeNetwork, EdgeSite, NrCell, Offload, Ping, Processor, ProtocolBench,
                            RadioTrace, WebPage, ip_text, network_splits, read_message, read_session_message,
                            write_ip_pcap)

OUT = {}


# 1. From the cell of one server to the cell of another, 10 ms away. What happens to the apps?
def drive(apps, seconds=4.6, **network):
    t = np.arange(round(100 * seconds)) / 100
    f = np.clip((t - 0.8) / 2.0, 0, 1)                                # on the way between 0.8 and 2.8 s
    levels = RadioTrace(np.stack([-80 - 25 * f, -105 + 25 * f], 1))
    cells = [NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=3.5e9, scs_khz=30, prbs=106) for i in range(2)]
    sites = [EdgeSite("west", cells=(0,)), EdgeSite("east", cells=(1,))]
    return DriveTest(cells, duration=seconds, traces=[levels], load=0.0, seed=1, apps=apps, p0_dbm=-90.0,
                     internet=EdgeNetwork(sites, between=0.010, **network), stack=dict(capture=True)).run()


time = np.arange(0.55, 4.6, 0.1)
OUT["drive"] = dict(time=time.round(2).tolist())
for follow in ("stay", "rediscover", "replace"):
    r = drive([Ping(interval=0.02, start=0.5), Offload(size=8000, work=5e9, period=0.05, start=0.5),
               WebPage(start=0.5, pages=40, reading=0.05, main=50e3, objects=[20e3] * 4, parsing=0.02)], follow=follow)
    ping, tasks, web = (r.apps[k] for k in ("ping", "offload", "web"))
    sent, rtt = np.array(ping.sent), 1e3 * np.array(ping.rtt)
    row = dict(ping_ms=[round(float(np.nanmedian(rtt[abs(sent - x) < 0.05])), 1) for x in time],
               before={k: round(1e3 * v, 1) for k, v in tasks.parts(0.7, 1.7).items()},
               after={k: round(1e3 * v, 1) for k, v in tasks.parts(3.0, 4.5).items()},
               page_ms=[round(1e3 * x) for x in web.loads if x == x],
               changes=[dict(source=c.source, target=c.target,
                             **{k: getattr(c, k) and round(getattr(c, k), 4)
                                for k in ("asked", "opened", "stopped", "ready", "used")}) for c in ping.changes])
    OUT["drive"][follow] = row
    print(follow, row)
    if follow == "rediscover":
        news = [m for m in r.messages() if m.name.endswith("InformationTransfer")]
        for m in news:                                                # from the core network to the phone, and back
            say = read_session_message(read_message(f"{m.direction}-DCCH", m.data)[1]["dedicatedNAS-Message"])
            print(round(m.sent, 4), say["name"], [tuple(map(ip_text, x)) for x in say.get("servers", ())])
        print("the server is now", ip_text(ping.server.address), "-", write_ip_pcap("edge.pcap", r.driver),
              "packets in edge.pcap")

# 2. A server moves along with what it knows about the phone: how long does it stand still, and who notices?
OUT["context"] = []
for megabytes in (1, 10, 50):
    r = drive([Download(start=0.5, size=float("inf")), Ping(start=0.5, interval=0.005, qos=1)], follow="replace",
              context=1e6 * megabytes)
    a, ping = r.apps["download"], r.apps["ping"]
    change = ping.changes[0]
    arrived, sent, rtt = np.array([x[0] for x in a.arrivals]), np.array(ping.sent), np.array(ping.rtt)
    there = (sent > change.stopped - 0.012) & (sent < change.ready)   # pings that find nobody
    gaps = np.diff(arrived[abs(arrived - change.stopped) < 0.1])
    OUT["context"].append(dict(megabytes=megabytes, still_ms=round(1e3 * change.interruption, 1),
                               longest_ping_ms=round(1e3 * float(rtt[there].max()), 1),
                               lost_pings=int(np.isnan(rtt[there]).sum()),
                               download_gap_ms=round(1e3 * float(gaps.max()), 1),
                               repeated=a.summary()["retransmissions"]))
    print(OUT["context"][-1])


# 3. Where the time of a task goes: a busy computer nearby or a free one far away?
def bench(app, seconds=6.0, up=50.0, **kw):
    """A cell in TDD that carries ``up`` Mbit/s from the phone."""
    return ProtocolBench(apps=[app], duration=seconds, ul_bits=1e6 * up * 2.5e-3 / 17, dl_bits=3000.0, bler=0.0, seed=1,
                         **kw).run()


OUT["tasks"] = []
for load in (0.0, 0.5, 0.8, 0.95):
    for name, sites in (("near", [EdgeSite("near", computer=Processor(1e12, load=load))]),
                        ("far", [EdgeSite("near", cells=(9,)), EdgeSite("far", cells=(0,), delay=0.021)])):
        if name == "far" and load:
            continue
        r = bench(Offload(size=50e3, work=5e9, period=0.1, deadline=0.05), 20.0, internet=EdgeNetwork(sites))
        a = r.apps["offload"]
        OUT["tasks"].append(dict(site=name, load=load, in_time=round(a.quality(0.5)["in_time"], 3),
                                 parts={k: round(1e3 * v, 1) for k, v in a.parts(0.5).items()}))
        print(OUT["tasks"][-1])

# 4. The computer is too busy, and somebody moves the server to another one
r = bench(Offload(size=8000, work=5e9, period=0.05), 6.0,
          actions=[(3.0, lambda net: net.relocate("offload", "second"))],
          internet=EdgeNetwork([EdgeSite("first", computer=Processor(1e12, load=0.95)),
                                EdgeSite("second", cells=(1,))]))
a = r.apps["offload"]
OUT["moved"] = {k: {n: round(1e3 * x, 1) for n, x in a.parts(*t).items()}
                for k, t in (("before", (0.5, 3)), ("after", (3.1, 6)))}
print(OUT["moved"])

# 5. A neural network finds out what is in a picture. Who computes which layers?
OUT["splits"] = dict(ways={n: [dict(name=s.name, phone=round(s.device), bytes=round(s.size), server=round(s.server))
                               for s in network_splits(n)] for n in ("AlexNet", "VGG-16")}, rows=[])
for up in (2, 5, 10, 20, 50, 100):
    row = dict(up=up)
    for use in ("server", "pool5", "phone", "auto"):
        app = Offload(splits=network_splits("AlexNet"), use=use, period=0.1, window=1, start=0.1,
                      device=Processor(1e10))
        q = bench(app, 4.0, up).apps["offload"].quality(1.0)
        row[use] = round(1e3 * q["median"], 1)
    row["chosen"] = max(q["use"], key=q["use"].get)
    OUT["splits"]["rows"].append(row)
    print(row)

# 6. One picture now and then: TCP starts with a small window again after every pause, a burst of UDP packets does not
OUT["pause"] = {}
for transport in ("tls", "udp"):
    for period in (0.1, 1.0):
        r = bench(Offload(size=150e3, work=7e8, period=period, transport=transport, start=0.1), 10 * period + 0.5, 100)
        OUT["pause"][f"{transport}, every {period:g} s"] = round(1e3 * r.apps["offload"].quality(0.15)["median"], 1)
print(OUT["pause"])

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
