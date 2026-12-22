"""Check the real-time emulation with real programs.

    python tools/check_emulation.py [docs/stack-emulation.json]

Programs of Linux (ping, iperf3) exchange packets through
:class:`propagon.stack.Emulation`, and the same things are done in the
simulation alone, where time is exact:

* ``replay``: everything that entered an emulation enters a simulation at the
  same times. Every packet has to come out at the same simulated time;
* ``ping``: round-trip times that ping shows, and those of the simulated app;
* ``udp``: delay of the packets of a steady stream;
* ``tcp``: goodput of downloads between two Linux kernels and between two
  simulated ends;
* ``load``: how punctual the emulation is with more and more to do, three
  times for each rate.

Needs Linux, network namespaces, ping and iperf3. The results of ``ping`` and
``load`` depend on the computer. Takes two minutes; do nothing else meanwhile.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.realtime import VirtualClock  # noqa: E402
from propagon.stack import Download, Emulation, Internet, NetworkSpace, Ping, Port, bearer_for  # noqa: E402
from propagon.stack.cli import bench_for  # noqa: E402
from propagon.system import Packets  # noqa: E402

NET = Internet(distance_km=300.0, core_delay=0.002)
PHONE, SERVER = "10.45.0.2", "10.45.0.1"


def emulate(down: float, up: float, work, **kw) -> tuple:
    """``work(phone, server)`` in an emulation; returns its result and the
    emulation."""
    with NetworkSpace(PHONE) as phone, NetworkSpace(SERVER) as server:
        with Emulation(bench_for(down, up, seconds=60.0), [phone.port], server.port, internet=NET, **kw) as e:
            out = work(phone, server)
    return out, e


def iperf(*args, seconds: float = 5.0):
    def work(phone, server):
        server.popen(["iperf3", "-s"], stdout=subprocess.DEVNULL)
        time.sleep(0.3)
        r = phone.run(["iperf3", "-c", SERVER, "-J", "-t", str(seconds), *args], capture_output=True, text=True)
        return json.loads(r.stdout)["end"]
    return work


def replay(e: Emulation, down: float, up: float) -> dict:
    """Put everything that entered ``e`` into a simulation at the same
    times."""
    phone, server = Port(), Port()
    again = Emulation(bench_for(down, up, seconds=60.0), [phone], server, internet=NET, clock=VirtualClock(),
                      capture=True)
    a, b = bytes(map(int, PHONE.split("."))), bytes(map(int, SERVER.split(".")))
    enters = [(t, place, p) for t, place, p in e.log if p[12:16] == (a if place == "phone" else b)]
    ports = {"phone": phone, "server": server}

    def feed(i: int):
        """All packets of one moment, and then the next moment."""
        t = enters[i][0]
        while i < len(enters) and enters[i][0] <= t:
            _, place, p = enters[i]
            again._from_phone(0, p) if ports[place] is phone else again._from_server(p)
            i += 1
        if i < len(enters):
            again.at(enters[i][0], lambda: feed(i))
    again.at(enters[0][0], lambda: feed(0))
    again._time = lambda: again.now
    again.run(e.result.duration)

    def leaves(log):
        return [(t, p) for t, place, p in log if p[12:16] == (b if place == "phone" else a)]
    x, y = leaves(e.log), leaves(again.log)
    n = min(len(x), len(y))
    gap = [abs(s[0] - t[0]) for s, t in zip(x, y)]
    return {"packets": len(x), "same_bytes": sum(s[1] == t[1] for s, t in zip(x, y)), "missing": len(x) - n,
            "worst_difference_us": 1e6 * max(gap)}


def ping_times(n: int = 150, every: float = 0.0317) -> dict:
    def work(phone, server):
        text = phone.run(["ping", "-c", str(n), "-i", str(every), SERVER], capture_output=True, text=True).stdout
        return [float(x) for x in re.findall(r"time=([\d.]+)", text)]
    real, _ = emulate(50.0, 10.0, work)
    b = bench_for(50.0, 10.0, seconds=n * every)
    b.apps, b.internet = [Ping(interval=every)], NET
    app = b.run().apps["ping"]
    sim = [1e3 * x for x in app.rtt if x == x]
    return {k: {"answers": len(v), **{f"p{q}_ms": float(np.percentile(v, q)) for q in (10, 50, 90)}}
            for k, v in (("ping", real), ("simulation", sim))}


def steady(rate: float = 20.0, size: int = 1200, seconds: float = 5.0) -> dict:
    out, e = emulate(50.0, 10.0, iperf("-u", "-R", "-b", f"{rate}M", "-l", str(size), seconds=seconds))
    c = e.summary()["phones"][0]["DL"]
    n = int(rate * 1e6 * seconds / 8 / size)
    t = np.arange(n) * 8 * size / rate / 1e6
    b = bench_for(50.0, 10.0, seconds=seconds + 0.5)
    b.traffic = Packets(np.zeros(n, int), t, np.full(n, 8.0 * (size + 28)), np.full(n, np.inf), np.zeros(n, int), ["x"])
    b.flows = {"x": bearer_for(9)}
    x = 1e3 * b.run().ip_latency("x")
    return {"iperf3": {"mbps": out["sum"]["bits_per_second"] / 1e6, "lost_percent": out["sum"]["lost_percent"],
                       "p50_ms": c["p50_ms"], "p99_ms": c["p99_ms"]},
            "simulation": {"mbps": 8e-6 * size * n / seconds, "lost_percent": 100 * float(np.isnan(x).mean()),
                           "p50_ms": float(np.nanpercentile(x, 50)), "p99_ms": float(np.nanpercentile(x, 99))}}


def speed(n: int = 3_000_000) -> float:
    """Million rounds of an empty loop per second: how fast the computer is
    at this moment. Virtual machines share theirs with others."""
    t, x = time.perf_counter(), 0
    for i in range(n):
        x += i & 7
    return 1e-6 * n / (time.perf_counter() - t)


def download(down: float, seconds: float = 4.0, runs: int = 3) -> dict:
    """The same download ``runs`` times: how punctual the packets are
    depends on what else the computer has to do."""
    b = bench_for(down, down / 5, seconds=seconds)
    b.apps, b.internet = [Download(size=int(1e10))], NET
    rate = b.run().apps["download"].summary()["goodput_mbps"]
    out = {"peak_mbps": down, "simulated_mbps": rate, "linux_mbps": [], "speed": [], "release": [],
           "slots": [], "slipped_s": []}
    for _ in range(runs):
        out["speed"].append(speed())
        end, e = emulate(down, down / 5, iperf("-R", "-l", "4K", seconds=seconds))       # iperf3 counts whole blocks
        s = e.summary()
        out["linux_mbps"].append(end["sum_received"]["bits_per_second"] / 1e6)
        for k in ("release", "slots", "slipped_s"):
            out[k].append(s[k])
    return out


def main():
    out: dict = {"computer": {"system": platform.platform(), "python": platform.python_version(),
                              "processors": os.cpu_count()}}
    _, e = emulate(30.0, 10.0, iperf("--bidir", "-b", "12M", seconds=4.0), capture=True)
    out["replay"] = replay(e, 30.0, 10.0)
    print(out["replay"])
    out["ping"] = ping_times()
    print(out["ping"])
    out["udp"] = steady()
    print(out["udp"])
    out["tcp"] = [download(x) for x in (5.0, 20.0, 50.0, 100.0, 200.0)]
    for row in out["tcp"]:
        print(f"{row['peak_mbps']:.0f} Mbit/s: simulation {row['simulated_mbps']:.2f}, Linux "
              + ", ".join(f"{m:.2f} (99 % at most {r['p99_ms']:.2f} ms late, {x:.2f} s given up, computer {v:.0f})"
                          for m, r, x, v in zip(row["linux_mbps"], row["release"], row["slipped_s"], row["speed"])),
              flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
