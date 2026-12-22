"""The network stack, Internet and applications (v4.3): web pages, videos,
calls, games and downloads on phones, over the whole protocol stack, the core
network and the way to their servers.

Follows one web page step by step, checks TCP against the numbers of the
RFCs, shows what the queue in front of the radio does to a call next to a
download, how far away the servers of a call and of a game may be, a video
that drives through a dead spot, a handover during a call, and web pages in a
network of 21 cells. Runs in about 4 minutes; pass a file name to save the
results as JSON.
"""
import json
import math
import sys

import numpy as np

from propagon.stack import (AckSample, Call, ControlConfig, Cubic, Download, DriveTest, EventClock, Game, Host,
                            Internet, NrCell, Ping, ProtocolBench, QueueConfig, RadioTrace, Reno, StackSimulation,
                            TcpConfig, Video, WebPage, Wire, bearer_for, ip_address, write_ip_pcap)
from propagon.system import FrameConfig, sbfd_scenario

OUT = {}
PAGE = dict(main=30_000, objects=[20_000] * 20)                       # bytes: 430 kB in 21 parts


def cell(apps, seconds, mbps=50, **kw):
    """One cell that carries ``mbps`` Mbit/s in the downlink, half of it in
    the uplink; a tenth of the blocks has to be repeated."""
    bits = mbps * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11                # 17 groups, 53 of 70 symbols, 1.11 transmissions
    return ProtocolBench(apps=apps, duration=seconds, dl_bits=bits, ul_bits=bits / 2, scheduler="qos", **kw).run()


# 1. One web page, step by step: the name, the connection, the keys, the page, its objects
run = cell([WebPage(**PAGE)], 2.0, stack=dict(capture=True))
web = run.apps["web"]
OUT["page"] = [{k: (round(1e3 * v, 1) if isinstance(v, float) else v) for k, v in x.items()} for x in web.rows]
first, last = OUT["page"][0], max(x["done"] for x in OUT["page"])
print(f"name {first['found']:.0f} ms, connection {first['open']:.0f} ms, keys {first['secure']:.0f} ms, first byte "
      f"{first['first']:.0f} ms, page {first['done']:.0f} ms, last object {last:.0f} ms; opinion score {web.mos:.2f}")
OUT["page_time"] = dict(ms=round(1e3 * web.load_time, 1), mos=round(web.mos, 2))
print(write_ip_pcap("web_page.pcap", run.driver), "IP packets in web_page.pcap")

# 2. The same page: servers further away, HTTP/1.1, slower cells, and a phone without a connection
OUT["page_distance"], OUT["page_speed"] = [], []
for km in (0, 500, 2000, 8000):
    two, one = (cell([WebPage(http=h, **PAGE)], 4.0, internet=Internet(km)).apps["web"] for h in (2, 1))
    OUT["page_distance"].append(dict(km=km, http2_ms=round(1e3 * two.load_time), http1_ms=round(1e3 * one.load_time),
                                     http2_mos=round(two.mos, 2), http1_mos=round(one.mos, 2)))
    print(OUT["page_distance"][-1])
for mbps in (2, 5, 20, 100, 400):
    w = cell([WebPage(**PAGE)], 5.0, mbps).apps["web"]
    OUT["page_speed"].append(dict(mbps=mbps, ms=round(1e3 * w.load_time), mos=round(w.mos, 2)))
    print(OUT["page_speed"][-1])
w = cell([WebPage(start=1.0, **PAGE)], 3.0, control=ControlConfig()).apps["web"]
OUT["page_from_idle_ms"] = round(1e3 * w.load_time)
print("from a phone without a connection:", OUT["page_from_idle_ms"], "ms")


# 3. TCP against published numbers: the windows of RFC 8312 and the rate equation of RFC 5348
def average_window(cc, loss, rtt, epochs=30):
    """Mean window (segments) when exactly every 1/loss-th segment is lost."""
    cc.ssthresh = cc.cwnd = max(1.2 / math.sqrt(loss), 1.05 * (rtt / loss) ** 0.75)
    now, seen = 0.0, []
    for k in range(epochs):
        left = 1 / loss
        while left > 0:
            w, got = int(cc.cwnd), 0
            left -= w
            while got < w:
                a = min(max(1, w // 10), w - got)
                got, now = got + a, now + rtt * a / w
                cc.on_ack(AckSample(now, a, rtt=rtt, srtt=rtt))
            seen += [w] * (k >= epochs // 2)
        cc.reduce(now)
        cc.cwnd = cc.ssthresh
    return float(np.mean(seen))


def lossy_transfer(loss, rtt, seconds=50.0, seed=1):
    """Segments per second of one Reno connection over a path with random losses."""
    clock, ends = EventClock(), []
    a, b = (Host(clock, ip_address(x), config=TcpConfig("reno")) for x in ("198.18.0.1", "10.45.0.7"))
    a.output = Wire(clock, b.receive, delay=rtt / 2, loss=loss, seed=seed).send
    b.output = Wire(clock, a.receive, delay=rtt / 2).send
    a.listen(80, lambda e: (ends.append(e), e.write(1 << 40)))
    b.connect(a.address, 80)
    clock.run(seconds)
    return ends[0].acknowledged / 1448 / seconds


OUT["windows"], OUT["rate_equation"] = [], []
for name, rtt, row in (("standard TCP", 0.1, (12, 38, 120, 379, 1200)),
                       ("CUBIC", 0.1, (12, 38, 187, 1054, 5926, 33325, 187400)),
                       ("CUBIC", 0.01, (12, 38, 120, 379, 1200, 5926, 33325))):
    for k, rfc in enumerate(row):
        cc = Reno() if name == "standard TCP" else Cubic(hystart=False)
        w = average_window(cc, 10.0 ** -(k + 2), rtt)
        OUT["windows"].append(dict(control=name, rtt=rtt, loss=10.0 ** -(k + 2), rfc8312=rfc, propagon=round(w, 1)))
    worst = max(abs(x["propagon"] / x["rfc8312"] - 1) for x in OUT["windows"][-len(row):])
    print(f"{name}, {1e3 * rtt:.0f} ms: {len(row)} windows of RFC 8312, largest difference {100 * worst:.1f} %")
for loss in (0.003, 0.01, 0.03):
    rtt = 0.04
    want = 1 / (rtt * math.sqrt(2 * loss / 3) + 12 * rtt * math.sqrt(3 * loss / 8) * loss * (1 + 32 * loss ** 2))
    got = float(np.mean([lossy_transfer(loss, rtt, seed=s) for s in (1, 2)]))
    OUT["rate_equation"].append(dict(loss=loss, rfc5348=round(want), propagon=round(got)))
    print(OUT["rate_equation"][-1], "segments per second")

# 4. A download fills the queue in front of the radio, and everything else on this bearer waits
OUT["queues"] = []
for control, kind, queue in (("reno", "no limit", None), ("cubic", "no limit", None),
                             ("cubic", "500 kB", QueueConfig(limit=500_000)),
                             ("cubic", "CoDel", QueueConfig(aqm="codel")),
                             ("bbr", "no limit", None), ("bbr", "CoDel", QueueConfig(aqm="codel")),
                             ("l4s", "L4S marks", QueueConfig(aqm="l4s"))):
    b = bearer_for(9, queue=queue)
    x = cell([Download(qos=b, tcp=TcpConfig(control)), Ping(qos=b, interval=0.0503, start=2.0)], 8.0, 30).apps
    trip = np.percentile([v for v in x["ping"].rtt if math.isfinite(v)], [5, 50, 95])
    OUT["queues"].append(dict(control=control, queue=kind, mbps=round(x["download"].goodput(2.0, 8.0) / 1e6, 1),
                              ping_ms=[round(1e3 * float(v)) for v in trip],
                              repeated=x["download"].sender.stats["retransmissions"]))
    print(OUT["queues"][-1])

# 5. A call and a game next to that download: on bearers of their own, or in the same queue
OUT["neighbours"] = []
for case, bearers, control in (("alone", (1, 7, None), None), ("own bearers", (1, 7, 9), "cubic"),
                               ("one bearer", (9, 9, 9), "cubic"),
                               ("one bearer, CoDel", (bearer_for(9, queue=QueueConfig(aqm="codel")),) * 3, "cubic"),
                               ("one bearer, L4S", (bearer_for(9, queue=QueueConfig(aqm="l4s")),) * 3, "l4s")):
    apps = [Call(qos=bearers[0], start=1.0, seed=1), Game(qos=bearers[1], start=1.0, rate=10e6)]
    if control:
        apps.append(Download(qos=bearers[2], tcp=TcpConfig(control)))
    x = cell(apps, 8.0, 30).apps
    call, game = x["call"].quality("DL", 2.0), x["game"].quality(2.0)
    OUT["neighbours"].append(dict(case=case, call_ms=round(1e3 * call["delay"]), call_late=round(call["late"], 4),
                                  call_mos=round(call["mos"], 2), game_ms=round(1e3 * (game["up"] + game["down"])),
                                  game_shown=round(game["shown"], 1), game_mos=round(game["mos"], 2),
                                  download_mbps=round(x["download"].goodput(2.0, 8.0) / 1e6, 1) if control else None))
    print(OUT["neighbours"][-1])

# 6. How far away may the servers be?
OUT["distance"] = []
for km in (0, 500, 2000, 5000, 10000, 15000):
    x = cell([Call(start=0.2, seed=1), Game(start=0.2, rate=20e6)], 5.0, 60, internet=Internet(km)).apps
    call, game = x["call"].quality("DL", 1.0), x["game"].quality(1.0)
    OUT["distance"].append(dict(km=km, call_ms=round(1e3 * call["delay"]), call_mos=round(call["mos"], 2),
                                game_ms=round(1e3 * (game["up"] + game["down"])), game_mos=round(game["mos"], 2)))
    print(OUT["distance"][-1])

# 7. A video on the way through a dead spot: 10 MHz at 800 MHz, 25 s of poor signal
seconds, t = 50, np.arange(5000) / 100
low = NrCell(pci=10, identity=0x100, fc=0.8e9, scs_khz=15, pattern="FDD", prbs=52)
OUT["video"] = []
for dip, ahead in ((38, 8), (38, 15), (38, 30), (60, 8), (60, 30)):
    level = -85.0 - dip * np.clip(np.minimum(t - 10, 35 - t) / 5, 0, 1)
    v = DriveTest([low], duration=seconds, traces=[RadioTrace(level[:, None])], seed=1,
                  apps=[Video(ahead=ahead, ladder=(0.4e6, 0.8e6, 1.5e6, 3e6, 5e6, 8e6))],
                  control=ControlConfig(inactivity=math.inf)).run().apps["video"]
    OUT["video"].append(dict(dip_db=dip, ahead_s=ahead, stalls=len(v.stalls),
                             stalled_s=round(sum(x for _, x in v.stalls), 1),
                             mbps=round(v.average_rate / 1e6, 2), switches=v.switches,
                             rates=[s["rate"] / 1e6 for s in v.segments]))
    print({k: x for k, x in OUT["video"][-1].items() if k != "rates"})

# 8. A call and a download in a car that changes its cell, and in one that loses it
seconds, metres = 8.0, np.linspace(100, 400, 800)
trace = RadioTrace(np.stack([15 - 128.1 - 37.6 * np.log10(np.hypot(metres - x, 30) / 1000) for x in (0, 500)], 1))
cells = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]
OUT["move"] = []
for case, how in (("handover", {}), ("link lost", dict(offset_db=15.0, ttt=5.12))):
    r = DriveTest(cells, duration=seconds, traces=[trace], seed=1, apps=[Call(start=1.0), Download(start=1.0)],
                  control=ControlConfig(inactivity=math.inf, **how)).run()
    call, down = r.apps["call"].quality("UL"), r.apps["download"]     # the driver is the one who talks at that time
    OUT["move"].append(dict(case=case, interruption_ms=round(1e3 * r.moves()[0].interruption, 1),
                            call_lost=round(call["lost"] + call["late"], 4), call_mos=round(call["mos"], 2),
                            mbps=round(down.goodput(1.0) / 1e6, 1), repeated=down.sender.stats["retransmissions"]))
    print(OUT["move"][-1])

# 9. The page in a network of 21 cells and 63 phones: TDD against subband full duplex
OUT["network"] = []
for name, frame in (("TDD DDDSU", FrameConfig.tdd()), ("SBFD XXXXU", FrameConfig.sbfd(2))):
    radio = dict(sbfd_scenario("UMa-FR1", per_cell=3))
    lb = radio.pop("lb")
    apps = [WebPage(user=u, start=0.2, name=f"web {u}", **PAGE) for u in range(len(lb.ues))]
    r = StackSimulation(lb, n_slots=3000, frame=frame, radio=radio, apps=apps).run()
    times = np.array([1e3 * a.load_time for a in r.apps.values()])
    OUT["network"].append(dict(frame=name, phones=len(times), loaded=int(np.isfinite(times).sum()),
                               ms={str(q): round(float(np.nanpercentile(times, q))) for q in (5, 50, 95)}))
    print(OUT["network"][-1])

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
