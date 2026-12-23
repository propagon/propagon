"""The network stack, two base stations at once (v4.5): a phone that keeps a
connection to a large cell and uses a second base station next to it.

Adds up the speeds of both, sends important packets twice, looks at what the
two base stations tell each other and at the messages with which a second one
joins, drives past two millimetre-wave cells, and holds a hand in front of the
antenna. Runs in about 90 seconds; pass a file name to save the results as JSON.
"""
import json
import math
import sys

import numpy as np

from propagon.stack import (BearerPath, ControlConfig, Download, DriveTest, DualConnectivity, Internet, NrCell, Ping,
                            ProtocolBench, RadioTrace, Upload, XnLink, rrc_decode, write_rrc_pcap, write_xn_pcap)
from propagon.system import PeriodicTraffic

OUT = {}
NEAR = Internet(100)                                                  # servers 100 km away


def station(down, up, seconds, **kw):
    """A cell in TDD that carries ``down`` and ``up`` Mbit/s."""
    group = 0.5e-3 * 1e6 / 17 * 1.11                                  # 17 groups per 0.5 ms, 1.11 transmissions a block
    return ProtocolBench(duration=seconds, dl_bits=down * group / (53 / 70), ul_bits=up * group / (1 / 5), **kw)


# 1. The speeds add up, also when the two base stations are far apart
def speed(app, path=None, xn=0.005, seconds=2.5):
    first = station(35, 5, seconds, apps=[app(), Ping(interval=0.05, qos=5)], internet=NEAR, seed=1)
    if path is None:
        r = first.run()
    else:
        r = DualConnectivity(first, station(70, 5, seconds, seed=2), path=path, xn=XnLink(xn)).run()
    a = r.apps[app.kind]
    return round(a.goodput(0.5, seconds) / 1e6, 1)


OUT["speed"] = [dict(case=case, link_ms=1e3 * xn, down=speed(Download, path, xn), up=speed(Upload, path, xn))
                for case, path, xn in (
                    ("first base station alone", None, 0.005), ("second one alone", BearerPath("secondary"), 0.005),
                    ("both", BearerPath(), 0.0), ("both", BearerPath(), 0.005), ("both", BearerPath(), 0.02),
                    ("both", BearerPath(), 0.06), ("every packet twice", BearerPath("duplicate"), 0.005))]
for row in OUT["speed"]:
    print(row)

# 2. Every packet twice: a message of 100 bytes per millisecond, without time for a repetition
OUT["twice"] = []
news = PeriodicTraffic(period_ms=1.0, size_bytes=100, direction="DL").arrivals(1, 20.0, seed=1).named("news")
for errors in (0.1, 0.01):
    kw = dict(bler=errors, harq_max_tx=1, scheduler="pf")
    one = station(35, 5, 20.0, traffic=news, flows=dict(news=82), seed=1, **kw)
    two = DualConnectivity(station(35, 5, 20.0, traffic=news, flows=dict(news=82), seed=1, **kw),
                           station(70, 5, 20.0, seed=2, **kw), path=BearerPath("duplicate"), xn=XnLink(0.0005)).run()
    lost = [float(np.mean(~np.isfinite(r.packets("DL")["done"][:-100]))) for r in (one.run(), two)]
    OUT["twice"].append(dict(errors=errors, lost_one=round(lost[0], 5), lost_two=round(lost[1], 5)))
    print(OUT["twice"][-1])

# 3. What the two base stations tell each other: packets for the phone one way, reports of its state the other way
pair = DualConnectivity(station(35, 5, 1.5, apps=[Download(size=8e6)], internet=NEAR, seed=1),
                        station(70, 5, 1.5, seed=2), xn=XnLink(0.005, capture=True))
r = pair.run()
OUT["between"] = dict(ways=r.ways(), link=r.xn(), packets=write_xn_pcap("xn.pcap", r))
print(OUT["between"])


# 4. A second base station joins: a car comes into a 28 GHz cell and leaves it for the next one
def drive(points, seconds, app, second=True, seed=1, **control):
    """``points``: for every cell the (time, level in dBm) pairs along the way."""
    t = np.arange(round(100 * seconds)) / 100
    levels = RadioTrace(np.stack([np.interp(t, *zip(*p)) for p in points], 1))
    cells = [NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=28e9, scs_khz=120, prbs=32)
             for i in range(len(points))]                             # 50 MHz each
    first = station(35, 5, seconds, apps=[app], internet=NEAR, seed=seed)
    if not second:
        return first.run()
    return DualConnectivity(first, DriveTest(cells, duration=seconds, traces=[levels], load=0.0, seed=seed + 1,
                                             control=ControlConfig(**control))).run()


ROAD = [[(0, -125), (1.5, -85), (3, -85), (4.5, -125)], [(2.5, -125), (4, -85), (5.5, -85), (7, -125)]]
r = drive(ROAD, 8.0, Download())
OUT["messages"] = [dict(ms=round(1e3 * m.sent), to="phone" if m.direction == "DL" else "network", name=m.name,
                        bytes=len(m.data)) for m in r.messages()]
OUT["moves"] = [dict(kind=m.kind, source=m.source, target=m.target, left=round(m.left, 3),
                     arrived=None if m.arrived is None else round(m.arrived, 3)) for m in r.moves()]
for row in OUT["messages"] + OUT["moves"]:
    print(row)
print(write_rrc_pcap("second.pcap", r.second.driver), "messages in second.pcap. The one that adds the first cell says:")
print(str(rrc_decode("DL-DCCH-Message", next(m for m in r.messages() if len(m.data) > 100).data))[:700])

# 5. The same drive in numbers: a download with and without the second base station
OUT["road"] = dict(time=np.arange(0.1, 8.0, 0.2).round(1).tolist())
for name, second in (("one", False), ("two", True)):
    a = (r if second else drive(ROAD, 8.0, Download(), second=False)).apps["download"]
    OUT["road"][name] = [round(a.goodput(x - 0.1, x + 0.1) / 1e6, 1) for x in OUT["road"]["time"]]
    print(name, "base station(s):", *OUT["road"][name], "Mbit/s")

# 6. A hand in front of the antenna: how long should the phone wait before it gives the second way up?
OUT["hand"] = []
for gone in (0.1, 0.3, 1.0):
    points = [[(0, -80), (1.0, -80), (1.02, -140), (1.0 + gone, -140), (1.02 + gone, -80), (9, -80)]]
    row = dict(seconds=gone)
    for name, patience in (("at once", 0.0), ("0.1 s", 0.1), ("never", math.inf)):
        a = drive(points, 2.6, Upload(), patience=patience).apps["upload"]
        row[name] = round(a.goodput(0.9, 2.4) / 1e6, 1)
    OUT["hand"].append(row)
    print(row)

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
