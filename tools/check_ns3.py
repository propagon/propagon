"""Propagon and ns-3 at the same time, against Propagon alone and against
formulas.

    python tools/check_ns3.py ~/ns-3.49 [--json docs/cosim-ns3.json]

ns-3 needs the module that propagon.cosim.write_ns3_module writes, its
examples, and for the last check 5G-LENA (contrib/nr). Checks:

1. What ns-3 receives through isotropic antennas, over frequency and through
   its antenna arrays, is what Propagon computes from the same rays.
2. Wi-Fi of ns-3 receives the levels of Propagon.
3. The packets of ns-3 leave the 5G network at the times at which they leave
   it when Propagon runs alone.
4. A download with the TCP of ns-3 is as fast as one with that of Propagon.
5. 5G-LENA reports the SINR that its beam has over the rays of Propagon.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from propagon import AntennaArray, RayTracer, Scene
from propagon.cosim import Client, CoSimulation, LiveCells, RayTracedChannel, StatisticalChannel, response, wire
from propagon.geometry import SPEED_OF_LIGHT
from propagon.stack import Download, Internet, ProtocolBench
from propagon.system import Network

FC = 3.5e9
LIMITS = {"gain": 1e-3, "delay_ns": 0.51, "wideband": 1e-6, "arrays": 1e-6, "worst_db": 0.01, "worst_ns": 0.6,
          "off": 0.03}  # the largest differences allowed; "off" is relative


class Array:
    """The UniformPlanarArray of ns-3: columns first, then rows, then
    polarizations, and the first element at the node."""

    def __init__(self, rows, columns, bearing, downtilt, element, dual):
        self.turn = (np.degrees(bearing), np.degrees(downtilt), 0.0)
        self.one = AntennaArray(1, 1, "X" if dual else "V", element)
        row, column = np.divmod(np.arange(rows * columns), columns)
        self.at = np.tile(np.c_[np.zeros(len(row)), 0.5 * column, 0.5 * row], (1 + dual, 1))
        self.of = np.repeat(np.arange(1 + dual), rows * columns)

    def with_fc(self, fc):
        self.fc = fc
        return self

    def field_gcs(self, u, turn):
        return tuple(f[:, self.of] for f in self.one.with_fc(self.fc).field_gcs(u, self.turn))

    def positions_gcs(self, turn):
        from propagon.geometry import rotation_matrix
        return self.at @ rotation_matrix(*self.turn).T * SPEED_OF_LIGHT / self.fc

    def port_weights(self):
        return None


def program(ns3: Path, name: str) -> str:
    """The newest build of a program. ns-3 adds the profile to the name, except for ``release``."""
    folder = ns3 / "build" / "contrib" / "propagon" / "examples"
    found = [*folder.glob(f"ns3*-{name}"), *folder.glob(f"ns3*-{name}-*")]
    if not found:
        raise SystemExit(f"{name} is missing: write the module, configure ns-3 with --enable-examples and build it")
    return str(max(found, key=lambda f: f.stat().st_mtime))


def street() -> Scene:
    s = Scene()
    s.add_building([(10, 12), (60, 12), (60, 30), (10, 30)], 20.0)
    s.add_building([(10, -30), (60, -30), (60, -10), (10, -10)], 15.0)
    return s


def channels(ns3: Path) -> dict:
    """1. The largest differences in dB (relative to the strongest band)."""
    out = {}
    cases = {"ray tracing": lambda f: RayTracedChannel(RayTracer(street()), f, step=0.0),
             "UMi": lambda f: StatisticalChannel("UMi", f, seed=4, step=0.0),
             "InH-Office": lambda f: StatisticalChannel("InH-Office", f, seed=1, step=0.0)}
    for name, make in cases.items():
        for fc, dual in ((FC, False), (FC, True), (28e9, True)):
            r = CoSimulation(make(fc)).run([program(ns3, "propagon-channel"), f"--dual={int(dual)}", "--seconds=3"])
            rows = [line.split() for line in r.output.splitlines()]
            beams = [np.array(x[1:], float) for x in rows[:2]]
            w_s, w_p = (b[::2] + 1j * b[1::2] for b in beams)
            alone, far = make(fc), np.array([0.0, 0.0, 10.0])
            station, phone = Array(2, 4, 0.2, 0.1, "3gpp", dual), Array(1, 2, 2.0, 0.0, "omni", dual)
            f = fc + 10e6 * (np.arange(11) - 5)
            worst = dict.fromkeys(("gain", "delay_ns", "wideband", "arrays"), 0.0)
            for i in range(2, len(rows), 4):
                head, wide, beam, back = rows[i:i + 4]
                at = np.array(head[3:6], float)
                link = np.zeros(1, wire.LINK)
                link[0] = ((0, 1), (far, at))
                g, tau = alone.gains(float(head[1]), fc, link)[0]
                rays = alone.rays(float(head[1]), fc, link[0])
                one = AntennaArray.omni()
                h = response(rays, one, one, fc, f)[:, 0, 0]
                # a port per polarization, and all ports of an array steer alike
                n = 1 + dual
                H = response(rays, station, phone, fc, f).reshape(len(f), n, 2, n, 8)
                x = np.einsum("u,fpuqs,s->fpq", np.conj(w_p[:2]), H, w_s[:8])
                there = (np.abs(x.sum(2)) ** 2).sum(1) / n
                back_ = (np.abs(x.sum(1)) ** 2).sum(1) / n
                db = lambda p, q: float(np.abs(10 * np.log10(np.array(p, float) / q))[q > 1e-3 * q.max()].max())  # noqa
                worst["gain"] = max(worst["gain"], abs(float(head[7]) - g), abs(float(head[9]) - g))
                worst["delay_ns"] = max(worst["delay_ns"], abs(float(head[11]) - tau) * 1e9)
                worst["wideband"] = max(worst["wideband"], db(wide[1:], np.abs(h) ** 2))
                worst["arrays"] = max(worst["arrays"], db(beam[1:], there), db(back[1:], back_))
            out[f"{name}, {fc / 1e9:g} GHz, {'two polarizations' if dual else 'one polarization'}"] = worst
    return out


def wifi(ns3: Path) -> dict:
    """2. The largest difference in dB of the level at a phone that walks
    along the street."""
    out = {}
    for name, make in {"ray tracing": lambda: RayTracedChannel(street(), 2.412e9, step=0.0),
                       "UMi": lambda: StatisticalChannel("UMi", 2.412e9, seed=4, step=0.0)}.items():
        r = CoSimulation(make()).run([program(ns3, "propagon-wifi")])
        x, alone = np.array([line.split() for line in r.output.splitlines()], float), make()
        link = np.zeros(len(x), wire.LINK)
        link["ends"], link["at"][:, 0], link["at"][:, 1] = (0, 1), (0, 0, 10), x[:, 1:4]
        gain = np.array([alone.gains(t, 2.412e9, one)[0, 0] for t, one in zip(x[:, 0], link[:, None])])
        out[name] = {"packets": len(x), "worst_db": float(np.abs(x[:, 4] - 20.0 - gain).max())}
    return out


def replay(radio, record: Path, tick: float = 1e-9, walk=None) -> dict:
    """The packets of a record go through the same network in Propagon alone.
    ``tick``: of its times (s); ``walk(t)``: phone -> position at time ``t``,
    for a network that asks for it."""
    sends, seen, got = [], [], []
    for line in record.read_text().splitlines():
        kind, t, u, ul, *rest = line.split()
        if kind == "S":
            sends.append((int(t) * tick, int(u), "UL" if int(ul) else "DL", bytes.fromhex(rest[0])))
        else:
            seen.append((int(u), "UL" if int(ul) else "DL", int(rest[0]), int(t) * tick))
    cosim, sizes, i = CoSimulation(network=radio), {}, 0
    me = Client(exchange=cosim.answer)
    for t in np.arange(0.0, radio.duration, 0.01).tolist() + [radio.duration]:
        while i < len(sends) and sends[i][0] <= t:
            at, u, d, p = sends[i]
            sizes[me.send(u, d, p, at)], i = len(p), i + 1
        got += [(e.user, e.direction, sizes[e.number], e.time) for e in me.advance(t, walk and walk(t))[1]
                if e.what != "dropped"]
    if [x[:3] for x in got] != [x[:3] for x in seen]:
        raise SystemExit("not the same packets have crossed the network in both")
    out = {"packets": len(sends), "arrived": len(seen),
           "worst_ns": max(abs(a[3] - b[3]) for a, b in zip(got, seen)) * 1e9}
    if walk:
        out["cells"] = [len(set(c[c >= 0])) for c in cosim.result().network.serving]
    return out


def cells() -> LiveCells:
    """Two phones cross a street network of three sites at 30 m/s."""
    return LiveCells(net=Network.hexagonal(200.0, n_rings=1, scenario="UMi"), n_users=2, duration=4.0, seed=1)


def walk(t: float) -> dict:
    """Where the phones of the examples are in that network."""
    return {u: (60.0 + 40.0 * u + 30.0 * t, 20.0, 1.5) for u in range(2)}


def network(ns3: Path) -> dict:
    """3. The same packets, in a cell and with handovers."""
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, make, args in (("TCP download", lossy, ("--seconds=1",)),
                                 ("UDP echo", lossy, ("--seconds=1", "--tcp=0")),
                                 ("on the move", cells, ("--seconds=4", "--tcp=0", "--speed=30"))):
            record = Path(folder) / "record.txt"
            CoSimulation(network=make()).run(
                [program(ns3, "propagon-phones"), "--phones=2", *args, f"--record={record}"])
            out[name] = replay(make(), record, walk=walk if make is cells else None)
    return out


def lossy() -> ProtocolBench:
    """Two phones in one cell that loses 15 % of the blocks."""
    return ProtocolBench(n_users=2, duration=1.0, bler=0.15, seed=5)


def speeds(ns3: Path, seconds: float = 4.0) -> dict:
    """4. Mbit/s of a download, all of it over 10 ms of cable each way."""
    out = {}
    for bits, bler in ((250, 0.0), (700, 0.1), (2500, 0.1)):
        bench = dict(duration=seconds, seed=2, dl_bits=bits, bler=bler)
        r = CoSimulation(network=ProtocolBench(**bench)).run([program(ns3, "propagon-phones"), f"--seconds={seconds}"])
        cable = Internet(distance_km=0, core_delay=0.01, rate=1e9)
        own = ProtocolBench(apps=[Download(start=0.01)], internet=cable, **bench).run()
        own = next(iter(own.apps.values())).received * 8e-6 / seconds
        got = float(r.output.split("received")[1].split()[0])
        out[f"{bits} bits per PRB, {bler:.0%} of the blocks lost"] = {
            "ns3": got, "own": own, "off": abs(got / own - 1)}
    return out


def lena(ns3: Path) -> dict:
    """5. The mean SINR (dB) that 5G-LENA reports, against the power that a
    beam of 4 x 4 elements brings to the phone over the rays of Propagon:
    in free space, where that is the link budget, and in a street."""
    out = {}
    n = int(20e6 * 0.96 / 360e3)  # resource blocks of ns-3 in 20 MHz
    noise = -174 + 10 * math.log10(n * 360e3) + 5
    f = FC + 360e3 * (np.arange(n) - (n - 1) / 2)
    station, phone = Array(4, 4, 0.0, 0.0, "omni", False), Array(1, 1, 0.0, 0.0, "omni", False)
    for name, tracer in (("free space", RayTracer(Scene(), ground=False)), ("street", RayTracer(street()))):
        for at in ((60.0, 3.0, 1.5), (40.0, -8.0, 1.5), (200.0, 60.0, 1.5)):
            r = CoSimulation(RayTracedChannel(tracer, FC)).run(
                [program(ns3, "propagon-nr"), f"--distance={at[0]}", f"--side={at[1]}", "--speed=0", "--seconds=0.4"])
            link = np.zeros(1, wire.LINK)
            link[0] = ((0, 1), ((0, 0, 10), at))
            rays = RayTracedChannel(tracer, FC).rays(0.0, FC, link[0])
            h = response(rays, station, phone, FC, f)[:, 0]
            to = np.subtract(at, (0, 0, 10)) / math.dist(at, (0, 0, 10))
            w = np.exp(-2j * np.pi * station.at @ to) / 4
            words, own = r.output.split(), 30 - noise + 10 * math.log10(np.mean(np.abs(h @ w) ** 2))
            out[f"{name}, {at[0]:g} m, {at[1]:g} m aside"] = {
                "lena_db": float(words[3]), "own_db": own, "worst_db": abs(float(words[3]) - own),
                "mbits": float(words[5]), "asked": r.asked}
    return out


def together(checks, folder: Path, only, path, limits: dict, **about):
    """Run the checks at the same time, print and write what comes out, and
    stop with an error when a difference is larger than its limit."""
    out = dict(about)
    with ProcessPoolExecutor() as pool:
        for name, job in {f.__name__: pool.submit(f, folder) for f in checks if only in (None, f.__name__)}.items():
            out[name] = job.result()
            print(name, json.dumps(out[name], indent=1, default=str), flush=True)
    if path:
        path.write_text(json.dumps(out, indent=1, default=str) + "\n")
    bad = [f"{part}, {case}: {k} = {x[k]:.3g}, at most {limits[k]:g}" for part in out if part not in about
           for case, x in out[part].items() for k in limits if x.get(k, 0.0) > limits[k]]
    if bad:
        raise SystemExit("too far from Propagon alone:\n" + "\n".join(bad))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ns3", type=Path, help="the folder of ns-3")
    a.add_argument("--json", type=Path, help="write the results to this file")
    a.add_argument("--only", choices=("channels", "wifi", "network", "speeds", "lena"))
    a = a.parse_args()
    ns3 = a.ns3.expanduser().resolve()
    lena_is = ns3 / "contrib" / "nr" / "RELEASE_NOTES.md"
    found = re.search(r"Release NR-v([\d.]+)", lena_is.read_text()) if lena_is.exists() else None
    about = {"ns3": (ns3 / "VERSION").read_text().strip(), **({"nr": found.group(1)} if found else {})}
    together((channels, wifi, network, speeds, *([lena] if found else [])), ns3, a.only, a.json, LIMITS, **about)


if __name__ == "__main__":
    sys.exit(main())
