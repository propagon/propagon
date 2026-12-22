"""Compare a server next to the base station and one far away with the
measurements in a private 5G network by Candal-Ventureira et al. (arXiv
2403.19729, Software: Practice and Experience 54, 2024).

    python3 tools/check_edge_testbed.py [result.json]

There a drone sends 30 pictures per second to a server, each as a burst of
UDP packets. The server looks for a person and sends back a command of 8 bytes
over TCP, either from the room of the base station or from a data centre in
Paris, about 1,100 km away.

Two numbers of the network are not in the paper. The way to Paris follows from
the difference of the mean pings. The time that phone, base station and core
network need beyond the processing times of 3GPP follows from the commands of
the near server. (With this traffic a round trip takes 8 ms longer than a
ping, which they sent once per second; the paper does not say why.) Everything
else is as published: 50 MHz at 30 kHz, slots DDDSU, and the cell carries as
much as they measured, 56.9 Mbit/s up and 374.9 Mbit/s down. The delays of the
pictures, and of the commands from Paris, are then predictions. They are taken
from the packets at both ends, as in the paper: the command has half the time
between its departure and the acknowledgement, and the picture what is left of
the time from its first packet to the command.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack import (App, EdgeNetwork, EdgeSite, Ping, Processor, ProtocolBench, TcpConfig,  # noqa: E402
                            read_packet)
from propagon.stack.offload import _Burst  # noqa: E402

# mean, median, minimum, maximum, 10th and 90th percentile, standard deviation (ms): Tables 3, 6, 7 and 9
PAPER = {"near": {"ping": (11.504, 10.8, 9.19, 18.8, 9.71, 14.8, 1.981),
                  "picture": (12.570, 12.149, 6.981, 29.423, 9.545, 16.695, 2.604),
                  "command": (9.841, 9.867, 8.555, 14.919, 9.786, 9.916, 0.321),
                  "computing": (34.942, 34.951, 10.528, 97.481, 32.396, 37.348, 2.274),
                  "service": (57.362, 57.052, 29.283, 126.764, 53.337, 61.949, 3.477)},
         "far": {"ping": (37.023, 36.3, 34.2, 73.9, 34.8, 40.7, 2.611),
                 "picture": (25.817, 25.594, 19.733, 48.692, 23.229, 28.675, 2.379),
                 "command": (22.554, 22.259, 20.908, 42.225, 22.159, 24.693, 0.993),
                 "computing": (58.580, 57.091, 22.092, 116.320, 54.377, 64.343, 5.152),
                 "service": (106.991, 105.632, 68.768, 162.182, 101.698, 114.018, 5.669)}}
PICTURE = 2.095e6 / 8 / 30                                            # bytes: Section 5.1
UP, DOWN = 56.9e6, 374.9e6                                            # Table 4


@dataclass(kw_only=True)
class FollowMe(App):
    """The pictures of the drone and the commands. ``takes``: mean and
    standard deviation of the computing time (s)."""
    takes: tuple = (0.035, 0.002)
    payload: int = 1200
    kind = "follow me"

    def begin(self):
        self.commands = None
        self.server.listen(5000, lambda end: setattr(self, "commands", end), self.tcp)
        self.phone.connect(self.server.address, 5000, self.tcp, on_open=self._go)

    def _go(self):
        self.burst, self.rng = _Burst(self), np.random.default_rng(3)
        self._picture()

    def _picture(self):
        mean, std = self.takes
        self.burst.send("UL", PICTURE, lambda: self.compute(max(self.rng.normal(mean, std), 0.005),
                                                            lambda: self.commands.write(8)))
        self.later(1 / 30, self._picture)


def cell(app, delay: float, duration: float, seed: int = 1, **kw):
    period, prbs, scale = 2.5e-3, 128, 1 / 16                         # 133 blocks, here eight groups of 16
    return ProtocolBench(apps=[app], duration=duration, pattern="DDDSU", special=(10, 2, 2), scs_khz=30, rbgs=8,
                         ul_bits=UP * period / prbs / scale, dl_bits=DOWN * period / (3 + 10 / 14) / prbs / scale,
                         internet=EdgeNetwork([EdgeSite("server", delay=delay, computer=Processor(1.0, 8))]),
                         seed=seed, stack=kw).run()


def numbers(x) -> tuple:
    x = 1e3 * np.asarray(x)
    return tuple(round(float(v), 2) for v in (x.mean(), np.median(x), x.min(), x.max(), *np.percentile(x, [10, 90]),
                                              x.std()))


def ping(delay: float) -> np.ndarray:
    r = np.array(cell(Ping(interval=0.2137), delay, 200.0).apps["ping"].rtt)
    return r[np.isfinite(r)]


def follow(delay: float, takes) -> dict:
    """The four delays, from the packets at both ends."""
    app = FollowMe(takes=takes, tcp=TcpConfig(ack_every=1))           # "acknowledges each command ... upon reception"
    r = cell(app, delay, 60.0, capture=True)
    log = [(t, at, read_packet(p)) for t, at, p in r.driver.gateway.log]
    me, base = r.apps["follow me"].phone.address, r.apps["follow me"].commands.iss + 1
    first, last, left, got, acks = [], [], [], [], []
    for t, at, p in log:
        if p.protocol == 17 and p.payload[1] >> 7:                    # the last packet of a picture has the marker
            (first if at == "phone" else last).append(t)              # all of a burst leave at the same moment
        elif p.protocol == 6 and p.payload:
            (left if at == "server" else got).append(t)
        elif p.protocol == 6 and at == "server" and p.src == me:
            acks.append((t, (p.ack - base) % 2**32))
    n = len(got) - 5                                                  # the last ones may still be on the way
    known, times = np.array([a for _, a in acks]), np.array([t for t, _ in acks])
    ack = times[np.searchsorted(known[1:], 8 * np.arange(1, n + 1)) + 1]                 # the first ends the handshake
    first, last, left, got = (np.array(x)[:n] for x in (first, last, left, got))
    service, command = got - first, (ack - left) / 2
    computing = left - last
    return dict(picture=service - command - computing, command=command, computing=computing, service=service)


def main(out: str | None = None) -> int:
    takes = {k: tuple(x / 1e3 for x in np.array(PAPER[k]["computing"])[[0, 6]]) for k in PAPER}
    with ProcessPoolExecutor(4) as pool:
        plain, first = pool.submit(ping, 0.0), pool.submit(follow, 0.0, takes["near"])
        extra = PAPER["near"]["command"][0] / 1e3 - first.result()["command"].mean()
        way = (PAPER["far"]["ping"][0] - PAPER["near"]["ping"][0]) / 2e3
        runs = {k: pool.submit(follow, d, takes[k]) for k, d in (("near", extra), ("far", extra + way))}
        res = {k: {n: numbers(x) for n, x in runs[k].result().items()} for k in runs}
        res["near"]["ping"] = numbers(plain.result())
    print(f"{1e3 * extra:.2f} ms each way beyond 3GPP's processing times (not in the pings), "
          f"{1e3 * way:.2f} ms to Paris")
    print(f"{'':24}{'mean':>8}{'median':>8}{'min':>8}{'max':>8}{'p10':>8}{'p90':>8}{'std':>8}")
    for k, rows in res.items():
        for name, mine in rows.items():
            for who, x in (("measured", PAPER[k][name]), ("Propagon", mine)):
                print(f"{k:5}{name:10}{who:9}" + "".join(f"{v:8.2f}" for v in x))
    for who, x in (("measured", PAPER), ("Propagon", res)):
        near, far = (x[k]["service"][0] - x[k]["computing"][0] for k in ("near", "far"))
        print(f"on the way, without computing: near {near:.2f} ms, far {far:.2f} ms, {who}")
    if out:
        Path(out).write_text(json.dumps(dict(extra_ms=1e3 * extra, way_ms=1e3 * way, measured=PAPER, propagon=res)))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
