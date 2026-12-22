"""Compare the traffic of propagon.multimodal with SUMO (pip install eclipse-sumo).

    python tools/compare_sumo.py          # writes docs/traffic-benchmark.json

1. Ten cars start from a standing queue on a straight road: Propagon's IDM
   against SUMO's IDM with the same parameters.
2. SUMO drives on the streets that StreetNetwork.to_sumo writes; its
   floating-car data read back with read_sumo_fcd must lie on those streets.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from propagon import multimodal as mm
from propagon.multimodal.streets import _distance

import sumo

BIN = Path(sumo.SUMO_HOME) / "bin"
ENV = dict(os.environ, SUMO_HOME=str(sumo.SUMO_HOME))


def run(*a):
    r = subprocess.run([str(a[0]), *map(str, a[1:])], capture_output=True, text=True, env=ENV)
    if r.returncode:
        sys.exit(r.stderr[-2000:])


def platoon(d, n=10, v0=13.9, T=60.0, dt=0.1):
    m = mm.IDM()
    net = mm.StreetNetwork([[0, 0], [2000, 0]], [mm.Street(0, 1, [[0, 0], [2000, 0]], 1, 0, speed=v0)])
    a, b = net.to_sumo(d)
    run(BIN / "netconvert", "-n", a, "-e", b, "-o", d / "net.xml", "--offset.disable-normalization")
    L = mm.DIMENSIONS["car"][0]
    x0 = 200.0 - np.arange(n) * (L + m.gap)
    (d / "r.xml").write_text("<routes><vType id='car' carFollowModel='IDM' length='4.5' minGap='2' accel='0.73' decel='1.67' tau='1.6' "
                             "delta='4' speedDev='0' speedFactor='1' sigma='0'/><route id='r' edges='f0'/>" + "".join(
                                 f"<vehicle id='c{i}' type='car' route='r' depart='0' departPos='{x:.3f}' departSpeed='0' insertionChecks='none'/>"
                                 for i, x in enumerate(x0)) + "</routes>")
    run(BIN / "sumo", "-n", d / "net.xml", "-r", d / "r.xml", "--step-length", dt, "--end", T, "--fcd-output", d / "f.xml",
        "--step-method.ballistic", "--precision", 4)
    s = mm.read_sumo_fcd(d / "f.xml")
    s = s.select([f"c{i}" for i in range(n)])
    xs = s.position[..., 0] + L / 2
    # the same update as simulate_traffic
    x, v, X = x0.copy(), np.zeros(n), []
    for _ in range(len(s)):
        X.append(x.copy())
        gap = np.r_[np.inf, x[:-1] - x[1:] - L]
        w = np.maximum(0, v + m.acceleration(v, v0, gap, np.r_[0, v[:-1]]) * dt)
        x, v = x + 0.5 * (v + w) * dt, w
    X = np.array(X)
    e = X - xs - (X[0] - xs[0])
    return dict(cars=n, seconds=T, distance_first_m=float(X[-1, 0] - X[0, 0]), max_abs_position_difference_m=float(np.abs(e).max()),
                final_speed_propagon=float(v[-1]), final_speed_sumo=float(s.speed[-1, -1]))


def streets(d):
    net = mm.grid_streets(4, 4)
    a, b = net.to_sumo(d)
    run(BIN / "netconvert", "-n", a, "-e", b, "-o", d / "g.xml", "--offset.disable-normalization")
    run(sys.executable, Path(sumo.SUMO_HOME) / "tools/randomTrips.py", "-n", d / "g.xml", "-o", d / "t.xml", "-r", d / "gr.xml", "-e", 120,
        "-p", 1.5, "--seed", 1, "--fringe-factor", 5)
    run(BIN / "sumo", "-n", d / "g.xml", "-r", d / "gr.xml", "--step-length", 0.5, "--end", 120, "--fcd-output", d / "g_fcd.xml")
    s = mm.read_sumo_fcd(d / "g_fcd.xml", every=2)
    P = s.position[..., :2][s.present]
    dist = np.min([_distance(P, t.line)[0] - t.half_width for t in net.streets], axis=0)
    return dict(vehicles=len(s.names), samples=len(P), on_street_share=float(np.mean(dist < 0)),
                worst_overlap_m=float(min(s.min_clearance(i) for i in range(len(s)))))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        out = dict(sumo="1.29.0", platoon=platoon(Path(t)), streets=streets(Path(t)))
    print(json.dumps(out, indent=1))
    (Path(__file__).resolve().parent.parent / "docs" / "traffic-benchmark.json").write_text(json.dumps(out, indent=1) + "\n")
