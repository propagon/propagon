"""Measures the time and memory of channel simulations (3GPP, ray tracing, coverage maps), for the same estimates.

    PYTHONPATH=cloud/worker:desktop:bot python cloud/tools/measure_channel.py

Run it alone on the computer, after measure_costs.py. It adds the part ``channel`` to ``propagon_worker/costs.json``."""
from __future__ import annotations

import json
import math
import subprocess
import sys

from measure_costs import ONE, OUT

import os

CHILD = """
import json, resource, sys, tempfile, time
from propagon_desktop import engine
engine.run(json.loads(sys.argv[2]), tempfile.mkdtemp())          # compiles, and loads everything
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
empty, t = rss(), time.perf_counter()
engine.run(json.loads(sys.argv[1]), tempfile.mkdtemp())
print(json.dumps([time.perf_counter() - t, rss(), empty]))
"""


def setup(model, n, blocks=4, method=None, **rays):
    """n receivers on a line-shaped grid through a street grid of blocks x blocks houses"""
    side = max(2, round(math.sqrt(n)))
    s = dict(simulation=dict(model=model, fc=3.5e9, scenario="UMi", seed=1), scene=dict(city_grid=dict(n_x=blocks, n_y=blocks)),
             transmitters=[dict(position=[0, 0, 10])], receivers=dict(grid=dict(x=[-150, 150, side], y=[-150, 150, side], z=1.5)), output=dict(formats=["json"]))
    if model == "coverage":
        s["coverage"] = dict(method=method or "raytrace")
    if rays:
        s["raytrace"] = dict(max_depth=2, diffraction=True, **{}) | rays
    return s, side * side


def measure(s, cores=1):
    small = json.loads(json.dumps(s))
    small["receivers"]["grid"].update(x=[-150, 150, 2], y=[-150, 150, 2])
    p = subprocess.run([sys.executable, "-c", CHILD, json.dumps(s), json.dumps(small)], capture_output=True, text=True,
                       env={**os.environ, **{k: str(cores) for k in ONE}, "JOB_CORES": str(cores)})
    if p.returncode:
        sys.exit(p.stderr[-2000:])
    return json.loads(p.stdout.splitlines()[-1])


def line(model, few, many, **o):
    """fixed time, time for one link and memory for one link"""
    (a, na), (b, nb) = setup(model, few, **o), setup(model, many, **o)
    ra, rb = measure(a), measure(b)
    link = (rb[0] - ra[0]) / (nb - na)
    print(model, o, [round(v, 3) for v in ra + rb], file=sys.stderr, flush=True)
    return dict(fixed=round(max(0.05, ra[0] - link * na), 3), link=link, mb=round(max(0.001, (rb[1] - rb[2]) / nb), 5))


def main():
    models = {"3gpp": line("3gpp", 25, 400), "tcsl": line("tcsl", 25, 400), "coverage": line("coverage", 400, 4000, method="3gpp")}
    base = line("raytrace", 100, 900, max_depth=2)
    big = line("raytrace", 100, 400, blocks=10, max_depth=2)
    depth = [line("raytrace", 100, 900 if d < 3 else 400, max_depth=d)["link"] / base["link"] for d in (0, 1)] + [1.0, line("raytrace", 100, 400, max_depth=3)["link"] / base["link"]]
    options = {}
    for k, o in dict(diffraction=dict(diffraction=False), refraction=dict(refraction=True), scattering=dict(scattering=True), mixed=dict(mixed=True), penetration=dict(penetration=True)).items():
        r = line("raytrace", 100, 400, max_depth=2, **o)
        t, m = r["link"] / base["link"], r["mb"] / base["mb"]
        options[k] = [round(1 / t if k == "diffraction" else t, 3), round(1 / m if k == "diffraction" else max(1.0, m), 3)]
    if options["diffraction"][0] != 1:            # `base` has diffraction on; the estimate starts without it
        for part in (base, big):
            part["link"] /= options["diffraction"][0]
            part["mb"] /= options["diffraction"][1]
    s, n = setup("raytrace", 900, max_depth=2)
    one, four = measure(s)[0], measure(s, min(4, os.cpu_count() or 1))[0]
    c = min(4, os.cpu_count() or 1)
    shared = max(0.0, min(1.0, (1 - four / one) / (1 - 1 / c))) if c > 1 else 0.0
    rays = dict(fixed=base["fixed"], link=base["link"], mb=base["mb"], buildings=16, buildingPower=round(math.log(big["link"] / base["link"]) / math.log(100 / 16), 3), depth=[round(d, 3) for d in depth],
                empty=100, shared=round(shared, 2), hybrid=round(line("hybrid", 100, 400, max_depth=2)["link"] / base["link"] / options["diffraction"][0], 3), options=options)
    costs = json.loads(OUT.read_text()) if OUT.exists() else {"studies": {}}
    costs["channel"] = dict(models=models, rays=rays)
    OUT.write_text(json.dumps(costs, indent=1) + "\n")
    print(json.dumps(costs["channel"], indent=1))


if __name__ == "__main__":
    main()
