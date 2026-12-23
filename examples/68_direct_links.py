"""The network stack, direct links (v4.5): devices that talk to each other
without a base station.

Lets 150 cars on a highway warn each other, compares ways to reach a group,
opens a connection from phone to phone and runs downloads, web pages, calls,
games and videos over it, puts a wall between the phones, and gives two cars a
video link in the middle of the traffic. Runs in about 3 minutes; pass a file
name to save the results as JSON.
"""
import json
import sys

import numpy as np

from propagon.stack import (Call, DeviceChannel, Download, Game, HighwayChannel, Internet, Messages, Ping, QueueConfig,
                            ResourcePool, Sidelink, SidelinkRadio, Upload, Video, WebPage, bearer_for, write_ip_pcap,
                            write_rrc_pcap)

OUT = {}

# 1. 150 cars on a highway, each with a message of 300 bytes for everybody, 20 times per second
OUT["cars"] = []
for mode in ("sensing", "random"):
    for receiver in ("irc", "mrc"):
        r = Sidelink(HighwayChannel(seed=1), Messages(size=300, period=0.05), ResourcePool(periods_ms=(0, 50)),
                     radio=SidelinkRadio(receiver=receiver), mode=mode, seed=1).run(3.0)
        edges, ratio, _ = r.reception()
        OUT["cars"].append(dict(choice=mode, receiver=receiver, distance=edges[1:].astype(int).tolist(),
                                reception=ratio.round(4).tolist(), busy=round(float(r.busy.mean()), 3),
                                losses={k: round(v, 4) for k, v in r.losses(320).items()},
                                delay_ms=round(1e3 * float(np.median(r.delays(320))), 1)))
        print(OUT["cars"][-1])

# 2. Groups of five cars: say everything several times, or answer and repeat only what is missing
OUT["groups"] = []
for name, how in (("sent once", dict(attempts=1)), ("sent twice", dict(attempts=2)), ("sent 4 times", dict(attempts=4)),
                  ("everybody confirms", dict(feedback="ack", attempts=4)),
                  ("who misses it complains", dict(feedback="nack", attempts=4))):
    cars = HighwayChannel(seed=1)
    order = np.argsort(cars.x)[:cars.n // 5 * 5]                      # five neighbours each
    r = Sidelink(cars, Messages(size=400, period=0.1, cast="groupcast", groups=order.reshape(-1, 5).tolist(), **how),
                 ResourcePool(psfch_period=1), seed=1).run(2.5)
    OUT["groups"].append(dict(how=name, reception=round(r.ratio(), 5), busy=round(float(r.busy.mean()), 3)))
    print(OUT["groups"][-1])


# 3. From phone to phone: how fast is a download, and how far does it reach?
def phones(apps, metres=40.0, seconds=2.0, walls=(), **kw):
    channel = DeviceChannel([0, metres], k_db=10.0)
    for start, stop in walls:
        channel.block(0, 1, start, stop, 80.0)
    return Sidelink(channel, apps=apps, seed=1, **kw).run(seconds)


OUT["distance"] = []
for metres in (40, 500, 1000, 1500, 2000, 3000, 4500, 6000):
    r = phones([Download(user=0, peer=1), Ping(user=0, peer=1, interval=0.05, qos=1)], metres)
    OUT["distance"].append(dict(metres=metres, mbps=round(r.apps["download"].goodput(0.5, 2.0) / 1e6, 1),
                                ping_ms=round(r.apps["ping"].summary()["median_ms"], 1)))
    print(OUT["distance"][-1])
short = bearer_for(9, queue=QueueConfig(aqm="codel"))                 # confirmations do not wait behind the other file
r = phones([Download(user=0, peer=1, qos=short), Upload(user=0, peer=1, qos=short)])
OUT["both_ways"] = {k: round(a.goodput(0.5, 2.0) / 1e6, 1) for k, a in r.apps.items()}
OUT["setup_ms"] = round(1e3 * r.links[0].setup, 1)
print(OUT["both_ways"], "connected after", OUT["setup_ms"], "ms")
print([(round(1e3 * t, 1), "phone" if who == 0 else "peer", name, f"{len(message)} bytes")
       for t, who, name, message in r.links[0].signals])

# 4. A wall between the phones for a second
r = phones([Download(user=0, peer=1), Ping(user=0, peer=1, interval=0.05)], seconds=4.0, walls=[(1.0, 2.0)],
           capture=True)
x = np.arange(0.05, 4.0, 0.1)
OUT["wall"] = dict(events=[(round(t, 3), who, what) for t, who, what in r.links[0].log], time=x.round(2).tolist(),
                   mbps=[round(r.apps["download"].goodput(a - 0.05, a + 0.05) / 1e6, 1) for a in x])
print(*OUT["wall"]["events"], sep="\n")
print(*OUT["wall"]["mbps"])
print(write_rrc_pcap("pc5.pcap", r), "RRC messages in pc5.pcap,", write_ip_pcap("peer.pcap", r),
      "IP packets in peer.pcap")

# 5. Apps: with the other phone itself, and with the internet that it shares (servers 500 km away)
OUT["apps"] = {}
for name, internet in (("between the phones", None), ("shared internet", Internet(500))):
    r = phones([WebPage(user=0, peer=1), Ping(user=0, peer=1)], seconds=2.0, internet=internet)
    call = phones([Call(user=0, peer=1)], seconds=8.0, internet=internet).apps["call"].quality()
    game = phones([Game(user=0, peer=1)], seconds=2.5, internet=internet).apps["game"].quality()
    video = phones([Video(user=0, peer=1)], seconds=6.0, internet=internet).apps["video"].summary()
    OUT["apps"][name] = dict(page_ms=round(1e3 * r.apps["web"].load_time),
                             ping_ms=round(r.apps["ping"].summary()["median_ms"], 1),
                             call_mos=round(call["mos"], 2), call_ms=round(1e3 * call["delay"]),
                             game_mos=round(game["mos"], 2), game_ms=round(1e3 * (game["up"] + game["down"]), 1),
                             video_start_s=round(video["startup"], 2), video_mbps=round(video["average_mbps"], 1))
    print(name, OUT["apps"][name])

# 6. A video from car to car, in the middle of everybody's messages
OUT["video"] = []
for link in (False, True):
    cars = HighwayChannel(seed=1)
    d = np.where(np.eye(cars.n, dtype=bool), np.inf, cars.distance)
    pool = ResourcePool(psfch_period=1, periods_ms=(0, 2, 5, 10, 20, 50, 100))
    r = Sidelink(cars, Messages(size=300, period=0.1), pool, seed=1,
                 apps=[Video(user=20, peer=int(np.argmin(d[20])))] if link else ()).run(4.0)
    OUT["video"].append(dict(link=link, reception=round(r.prr_at(310), 4), busy=round(float(r.busy.mean()), 3),
                             **({"mbps": round(r.apps["video"].average_rate / 1e6, 1)} if link else {})))
    print(OUT["video"][-1])

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
        f.write("\n")
