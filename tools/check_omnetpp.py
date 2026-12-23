"""Propagon and OMNeT++ with INET at the same time, against Propagon alone.

    python tools/check_omnetpp.py omnetpp/propagon [--json docs/cosim-omnetpp.json]

The folder is what propagon.cosim.write_omnetpp_project has written, built
with make. Start this in a shell where the setenv scripts of OMNeT++ and INET
have run. Checks:

1. The signal-to-noise ratio that a Wi-Fi radio of INET reports is the one
   that follows from the gain, and from the sum of the rays, of Propagon.
2. The packets of INET leave the 5G network at the times at which they leave
   it when Propagon runs alone, also with handovers.
3. A download with the TCP of INET is as fast as one with that of Propagon.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from check_ns3 import LIMITS, cells, lossy, replay, street, together, walk
from propagon import AntennaArray, RayTracer
from propagon.cosim import CoSimulation, RayTracedChannel, StatisticalChannel, response
from propagon.stack import Download, Internet, ProtocolBench

FC = 2.412e9                                                          # channel 1 of Wi-Fi


def go(project: Path, cosim: CoSimulation, config: str, ini: str, folder, **options):
    """Run a configuration; ``options`` with __ for a dot and ANY for *."""
    args = [f"--{k.replace('__', '.').replace('ANY', '*')}={v}" for k, v in options.items()]
    return cosim.run(["./run", "-u", "Cmdenv", "-c", config, f"--result-dir={folder}", "--cmdenv-express-mode=true",
                      *args, f"simulations/{ini}/omnetpp.ini"], cwd=project)


def vector(folder, module: str, name: str) -> np.ndarray:
    """(values, 2) time and value of a result vector."""
    text = next(Path(folder).glob("*.vec")).read_text()
    n = re.search(rf"^vector (\d+) \S*{re.escape(module)} {re.escape(name)} ", text, re.M).group(1)
    return np.array([x.split()[2:4] for x in re.findall(rf"^{n}\t.*", text, re.M)], float)


def wifi(project: Path) -> dict:
    """1. The largest differences: of the signal-to-noise ratio in dB, and of
    the place of the phone for which INET asks, in m."""
    out = {}
    for name, make in {"ray tracing": lambda: RayTracedChannel(RayTracer(street()), FC, step=0.0),
                       "UMi": lambda: StatisticalChannel("UMi", FC, seed=3, step=0.0),
                       "InH-Office": lambda: StatisticalChannel("InH-Office", FC, seed=1, step=0.0)}.items():
        for config, selective in (("Walk", False), ("Walk", True), ("Fading", True)):
            channel, asked = make(), []
            for f in ("gains", "rays"):
                def ask(time, fc, link, was=getattr(channel, f)):
                    asked.append((time, link.reshape(-1)[:1].copy()))
                    return was(time, fc, link)
                setattr(channel, f, ask)
            with tempfile.TemporaryDirectory() as folder:
                more = {"ANY__radioMedium__pathLoss__selective": str(selective).lower(), "sim-time-limit": "3s",
                        "ANY__station__app[0]__sendInterval": "150ms",
                        "ANYANY__minSnir__result-recording-modes": "+vector"}
                go(project, CoSimulation(channel), config, "wifi", folder, **more)
                got = vector(folder, "phone.wlan[0].radio", "minSnir:vector")
            alone, one, worst = make(), AntennaArray.omni(), {"packets": len(got), "worst_db": 0.0, "worst_m": 0.0}
            for t, snir in got:
                then, link = [a for a in asked if a[0] < t][-1]       # when the packet began
                if config == "Fading":
                    # a dimensional signal has 11 points in 20 MHz, means between them, and noise over 22 MHz
                    f = FC + np.linspace(-10e6, 10e6, 11)
                    gain = np.abs(response(alone.rays(then, FC, link[0]), one, one, FC, f)[:, 0, 0]) ** 2
                    gain = (gain[1:] + gain[:-1]) / 2 * 22 / 20
                elif selective:
                    gain = np.abs(response(alone.rays(then, FC, link[0]), one, one, FC)) ** 2
                else:
                    gain = 10 ** (alone.gains(then, FC, link)[:, 0] / 10)
                step = 1.5 * then * np.array([np.cos(np.radians(20)), np.sin(np.radians(20)), 0.0])
                off = min(np.abs(p - (20.0, 5.0, 1.5) - step).max() for p in link["at"][0])
                worst["worst_db"] = max(worst["worst_db"], float(abs(10 * np.log10(snir / (20 * gain.min() / 1e-11)))))
                worst["worst_m"] = max(worst["worst_m"], float(off))
            out[f"{name}, {config}, {'rays' if selective else 'gain'}"] = worst
    return out


def network(project: Path) -> dict:
    """2. The same packets, in a cell and with handovers."""
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        fast = {"sim-time-limit": "4s", "ANY__phone[*]__mobility__speed": "30mps"}
        for name, make, config, more in (("TCP download", lossy, "Download", {}), ("UDP echo", lossy, "Echo", {}),
                                         ("on the move", cells, "Echo", fast)):
            record = Path(folder) / "record.txt"
            go(project, CoSimulation(network=make()), config, "phones", folder,
               ANY__phones=2, ANY__propagon__packetLog=f'"{record}"', **more)
            out[name] = replay(make(), record, 1e-12, walk if make is cells else None)
    return out


def speeds(project: Path, seconds: float = 4.0) -> dict:
    """3. Mbit/s of a download, all of it over 10 ms of cable each way."""
    out = {}
    for bits, bler in ((250, 0.0), (700, 0.1), (2500, 0.1)):
        bench = dict(duration=seconds, seed=2, dl_bits=bits, bler=bler)
        with tempfile.TemporaryDirectory() as folder:
            go(project, CoSimulation(network=ProtocolBench(**bench)), "Download", "phones", folder,
               **{"sim-time-limit": f"{seconds}s", "**__vector-recording": "false"})
            text = next(Path(folder).glob("*.sca")).read_text()
        got = float(re.search(r"^scalar \S*phone\[0\]\.app\[0\] bytesRcvd (\S+)", text, re.M).group(1))
        cable = Internet(distance_km=0, core_delay=0.01, rate=1e9)
        own = next(iter(ProtocolBench(apps=[Download(start=0.01)], internet=cable, **bench).run().apps.values()))
        out[f"{bits} bits per PRB, {bler:.0%} of the blocks lost"] = {
            "omnetpp": got * 8e-6 / seconds, "own": own.received * 8e-6 / seconds, "off": abs(got / own.received - 1)}
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("project", type=Path, help="the folder propagon that write_omnetpp_project has written")
    a.add_argument("--json", type=Path, help="write the results to this file")
    a.add_argument("--only", choices=("wifi", "network", "speeds"))
    a = a.parse_args()
    version = subprocess.run(["opp_run", "-v"], capture_output=True, text=True).stdout
    together((wifi, network, speeds), a.project.expanduser().resolve(), a.only, a.json,
             {**LIMITS, "worst_db": 1e-6, "worst_m": 1e-6, "worst_ns": 1e-3},
             omnetpp=re.search(r"Version: ([\d.]+)", version).group(1),
             inet=".".join(str(int(x, 16)) for x in re.search(
                 r"INET_VERSION\s+0x(..)(..)",
                 Path(os.environ["INET_ROOT"], "src/inet/common/INETDefs.h").read_text()).groups()))


if __name__ == "__main__":
    sys.exit(main())
