"""Co-simulation (v5.0): Propagon together with another simulator, step by step.

The other simulator leads. It asks for the channel between its nodes while
they move, and sends its packets through a 5G network of Propagon. Most of
this script needs nothing else and takes a minute. The last two parts start
ns-3 and OMNeT++, if they are installed with what ``propagon cosim ns3`` and
``propagon cosim omnetpp`` write, and if NS3 and OMNETPP name their folders:

    NS3=~/ns-3.49 OMNETPP=~/simulations/propagon python 71_cosimulation.py

Pass a file name to save the results as JSON.
"""
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from propagon import Scene
from propagon.cosim import Client, CoSimulation, LiveCells, LiveNetwork, RayTracedChannel
from propagon.stack import EventClock, ProtocolBench, udp_packet
from propagon.system import Network

OUT = {"walk": [], "vehicle": {}}

# 1. The channel between nodes that move
# The other simulator says where its nodes are now. Here one of them walks
# along a street and around a corner. A program of its own would ask over a
# socket; a client in the same process gets the function that answers.
street = Scene()
street.add_building([(15, 10), (70, 10), (70, 40), (15, 40)], 20.0)
street.add_building([(15, -40), (70, -40), (70, -10), (15, -10)], 15.0)
client = Client(exchange=CoSimulation(channel=RayTracedChannel(street, fc=3.5e9)).answer)
STATION, WALKER = 0, 1
for at in ((20, 0, 1.5), (60, 0, 1.5), (76, 4, 1.5), (76, 14, 1.5), (76, 24, 1.5)):
    gain, delay = client.gains([(STATION, (0, 0, 10), WALKER, at)])[0]
    rays = client.rays(STATION, (0, 0, 10), WALKER, at)
    OUT["walk"].append((*at[:2], gain, 1e9 * delay, len(rays)))
    print("at %2d m, %2d m: %6.1f dB, first path after %3.0f ns, %2d rays" % OUT["walk"][-1])


# 2. A simulator of your own
# This one simulates a vehicle that somebody steers from far away. It reports
# its position 50 times a second, and the answer says how to steer. It brakes
# when the last answer is older than 0.3 s. Its camera uses the same network.
# LiveNetwork carries the packets, in step with the clock of this simulator.
class Vehicle:
    def __init__(self, way, clock, network=None, flow="control", camera=4e6, speed=10.0):
        self.way, self.clock, self.network, self.flow, self.camera, self.top = way, clock, network, flow, camera, speed
        self.at, self.v, self.wheel, self.heard, self.n = np.array(way[0]), 0.0, 0.0, -1.0, 0
        self.heading, self.log, self.loop = math.atan2(*(way[1] - way[0])[::-1]), [], []
        clock.at(0.0, self.move)
        clock.at(0.0, self.report)
        clock.at(0.0, self.picture)

    def send(self, direction, size, flow, then):
        if self.network is None:                                      # a network that takes no time
            return then()
        self.n += 1
        ends = (0x0A2D0002, 5000, 0xC6120001, 5000)
        packet = udp_packet(*(ends if direction == "UL" else ends[2:] + ends[:2]), bytes(size), ident=self.n)
        self.network.send(0, direction, packet, lambda e: e.what == "dropped" or then(), flow)

    def move(self, dt=0.01):
        target = self.top if self.clock.now - self.heard < 0.3 else 0.0
        self.v += np.clip(target - self.v, -4.0 * dt, 1.5 * dt)
        self.heading += self.v * math.tan(self.wheel) / 2.8 * dt
        self.at = self.at + self.v * dt * np.array([math.cos(self.heading), math.sin(self.heading)])
        self.log.append((self.v, np.hypot(*(self.way - self.at).T).min()))
        self.clock.at(self.clock.now + dt, self.move)

    def report(self):
        now, at, heading, v = self.clock.now, self.at, self.heading, self.v
        self.send("UL", 100, self.flow, lambda: self.steer(now, at, heading, v))
        self.clock.at(now + 0.02, self.report)

    def steer(self, then, at, heading, v):                            # far away, with what the report said
        ahead = self.way[(np.argmin(np.hypot(*(self.way - at).T)) + int(6 + 1.2 * v)) % len(self.way)] - at
        side = math.sin(math.atan2(ahead[1], ahead[0]) - heading)
        wheel = np.clip(math.atan(5.6 * side / math.hypot(*ahead)), -0.6, 0.6)
        self.send("DL", 60, self.flow, lambda: self.obey(then, wheel))

    def obey(self, then, wheel):                                      # the answer has arrived in the vehicle
        self.heard, self.wheel = then, wheel
        self.loop.append(self.clock.now - then)

    def picture(self):
        for _ in range(round(self.camera / 30 / 8 / 1372)):
            self.send("UL", 1372, "camera", lambda: None)
        self.clock.at(self.clock.now + 1 / 30, self.picture)


# 3. The network and the vehicle change each other
# The way leads away from the base station, around two corners and back. Where
# the signal is weak, the pictures of the camera wait. If the reports wait behind them,
# the vehicle brakes, just where the signal is weak, and stays there. With a
# bearer of their own (5QI 3) the reports pass the pictures.
corners, way = np.array([(30, 30), (250, 30), (250, 130), (30, 130.0)]), []
for i, c in enumerate(corners):
    a, b = (15 * np.sign(corners[(i + k) % 4] - c) for k in (-1, 1))  # round corners
    t = np.linspace(0, 1, 50)[:, None]
    way.append(c + (1 - t) ** 2 * a + t ** 2 * b)
way = np.vstack([*way, way[0][:1]])
far = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
way = np.stack([np.interp(np.arange(0, far[-1], 0.5), far, x) for x in way.T], 1)   # a point every 0.5 m

SECONDS = 40.0
cells = Network.hexagonal(300.0, n_rings=0, scenario="UMi", h_bs=10.0, bandwidth=20e6, power_dbm=41.0)
for name, flow in (("without a network in between", None), ("in the queue of the camera", "camera"),
                   ("a bearer of their own", "control")):
    clock, network = EventClock(), None
    if flow:
        cosim = CoSimulation(network=LiveCells(net=cells, duration=SECONDS, seed=1), flows={"camera": 9, "control": 3})
        network = LiveNetwork(Client(exchange=cosim.answer), clock, lambda: {0: (*car.at, 1.5)})
    car = Vehicle(way, clock, network, flow)
    clock.run(SECONDS)
    v, off = np.array(car.log).T
    OUT["vehicle"][name] = x = {"metres": 0.01 * v.sum(), "stands_s": 0.01 * int((v[500:] < 0.1).sum()),
                                "beside_m": off.max(), "median_ms": 1e3 * np.median(car.loop),
                                "p99_ms": 1e3 * np.quantile(car.loop, 0.99)}
    print(f"{name:28s}: {x['metres']:3.0f} m, stands for {x['stands_s']:4.1f} s, at most {x['beside_m']:.2f} m beside "
          f"the way, answers after {x['median_ms']:3.0f} ms (99 %: {x['p99_ms']:4.0f} ms)")

# 4. Together with ns-3
# Now the internet is that of ns-3: a server, a cable and the TCP of ns-3 in
# front of the 5G network of Propagon. Then the other way round: 5G-LENA, the
# 5G network of ns-3, gets the rays of the street from Propagon.
ns3 = os.environ.get("NS3")
if ns3:
    ns3, OUT["ns3"], OUT["lena"] = Path(ns3).expanduser(), [], []
    for bits in (700, 2500):
        cosim = CoSimulation(network=ProtocolBench(duration=2.0, dl_bits=bits, bler=0.1))
        r = cosim.run(["./ns3", "run", "--no-build", "propagon-phones --seconds=2"], cwd=ns3)
        rate = float(re.search(r"received (\S+) Mbit/s", r.output).group(1))
        OUT["ns3"].append({"mbits": rate, "exchanges": r.asked["steps"], "seconds": r.seconds["all"]})
        print(f"ns-3 downloads with {rate:.1f} Mbit/s; {r.asked['steps']} exchanges, "
              f"{r.seconds['all']:.1f} s of computing")
    for y in (4, 14, 24):
        cosim = CoSimulation(channel=RayTracedChannel(street, fc=3.5e9))
        r = cosim.run(["./ns3", "run", "--no-build", f"propagon-nr --distance=76 --side={y} --seconds=0.5"], cwd=ns3)
        sinr, rate = map(float, re.search(r"sinr (\S+) dB, (\S+) Mbit/s", r.output).groups())
        OUT["lena"].append((y, sinr, rate))
        print(f"5G-LENA, phone at 76 m, {y:2d} m: SINR {sinr:4.1f} dB, {rate:.1f} Mbit/s")
else:
    print("this part needs ns-3: say where it is with NS3=folder")

# 5. Together with OMNeT++
# Wi-Fi of the INET framework in the same street. The phone crosses its end,
# and is in sight of the station for a few metres only.
project = os.environ.get("OMNETPP")
if project:
    OUT["wifi"] = []
    with tempfile.TemporaryDirectory() as folder:
        cosim = CoSimulation(channel=RayTracedChannel(street, fc=2.412e9))
        where = {"initialX": "76m", "initialY": "-25m", "speed": "5mps", "initialMovementHeading": "90deg"}
        r = cosim.run(["./run", "-u", "Cmdenv", "-c", "Walk", f"--result-dir={folder}", "--sim-time-limit=10s",
                       "--**.minSnir.result-recording-modes=+vector",
                       *(f"--*.phone.mobility.{k}={v}" for k, v in where.items()),
                       "simulations/wifi/omnetpp.ini"], cwd=Path(project).expanduser())
        text = next(Path(folder).glob("*.vec")).read_text()
    k = re.search(r"^vector (\d+) \S*phone\.wlan\[0\]\.radio minSnir:vector", text, re.M).group(1)
    t, snir = np.array([x.split()[2:] for x in re.findall(rf"^{k}\t.*", text, re.M)], float).T
    for y in range(-20, 25, 5):
        here = np.abs(5 * t - 25 - y) < 2.5
        OUT["wifi"].append((y, int(here.sum()), 10 * np.log10(np.median(snir[here])) if here.any() else None))
        level = f"signal to noise {OUT['wifi'][-1][2]:.1f} dB" if here.any() else "the signal is too weak"
        print(f"Wi-Fi in OMNeT++, phone at 76 m, {y:3d} m: {here.sum():3d} packets, {level}")
else:
    print("this part needs OMNeT++ and INET: say where the project is with OMNETPP=folder")

if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(OUT, indent=1) + "\n")
