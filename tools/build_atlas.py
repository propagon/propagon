"""Build Propagon Atlas library scenarios (2.13/2.14).

    python tools/build_atlas.py --out ~/propagon-atlas --backend torch
    python tools/build_atlas.py --only chicago-loop,tokyo-shinjuku --radius 150

Cities come from propagon/atlas/data/cities_v1.json (or --list FILE). Finished
files are skipped, so the command can be stopped and run again; progress goes
to OUT/build.log and the summary of every file to OUT/index.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import resources


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/propagon-atlas"))
    ap.add_argument("--list", help="JSON city list (default: the built-in list of --library)")
    ap.add_argument("--library", type=int, default=1, help="built-in list: 1 (100 cities) or 2 (508 places)")
    ap.add_argument("--only", help="comma-separated names")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--radius", type=float, default=200.0, help="half side of the square (m)")
    ap.add_argument("--spacing", type=float, default=5.0, help="user grid spacing (m)")
    ap.add_argument("--n-bs", type=int, default=3)
    ap.add_argument("--carriers", default="3.5,7,15,28,60,140", help="GHz")
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--max-paths", type=int, default=32)
    ap.add_argument("--no-scattering", action="store_true")
    ap.add_argument("--no-terrain", action="store_true")
    ap.add_argument("--source", default="overture", choices=["overture", "osm"])
    ap.add_argument("--backend", default="numpy", help="numpy, torch (CUDA/MPS/CPU) or cupy")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    import propagon as pg
    from propagon import atlas
    if a.backend != "numpy":
        be = pg.set_backend(a.backend, device=a.device)
        print("backend", be.name, be.device, be.precision)
    if a.list:
        cities = json.load(open(a.list))["cities"]
    else:
        cities = json.loads(resources.files("propagon.atlas").joinpath(f"data/cities_v{a.library}.json")
                            .read_text())["cities"]
    if a.only:
        want = set(a.only.split(","))
        cities = [c for c in cities if c["name"] in want]
    cities = cities[a.start:a.start + a.count if a.count else None]
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "build.log"), "a", buffering=1)

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")

    log(f"propagon {pg.__version__}: {len(cities)} cities -> {a.out}")
    tracer = dict(max_depth=a.max_depth, scattering=not a.no_scattering)
    atlas.build_cities(cities, a.out, log=log, radius_m=a.radius, grid_spacing=a.spacing, n_bs=a.n_bs,
                       carriers=[float(x) * 1e9 for x in a.carriers.split(",")], tracer=tracer,
                       max_paths=a.max_paths, terrain=not a.no_terrain, source=a.source)
    log("batch finished")


if __name__ == "__main__":
    sys.exit(main())
