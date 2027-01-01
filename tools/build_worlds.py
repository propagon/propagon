"""Build the Moon and Mars library: radio channels of real places on other worlds (propagon.atlas.worlds).

    python tools/build_worlds.py trace --out ~/propagon-worlds -j 3     # height maps and channels, one place per process
    python tools/build_worlds.py index --out ~/propagon-worlds          # library_worlds-1.json and a summary

The places come from propagon/atlas/data/world_sites.json. Finished files are skipped, so every command can be stopped and run again.
Needs ``pip install propagon[cities] numba scipy`` and the network for the height maps (read in pieces, kept in the cache).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

BASE = "https://github.com/propagon/propagon/releases/download/"


def names(a) -> list:
    from propagon.atlas import worlds
    return a.only.split(",") if a.only else list(worlds.world_places())


def entry(path, name) -> dict:
    """What the index says about one file."""
    import numpy as np
    from propagon import atlas
    from propagon.atlas.city import sha256_file
    sc = atlas.load(path)
    sky = atlas.Sky(sc)
    e = sc.summary()
    e.pop("materials", None)
    m = sc.meta
    e.update({k: m[k] for k in ("world", "title", "what", "fine", "map_spacing_m", "attribution")}, kind="world", lat=m["origin"][0], lon=m["origin"][1],
             city=m["title"], country={"moon": "Moon", "mars": "Mars"}[m["world"]], directions=len(sky.sky), users=len(sc.rx_sets["grid"]), file=os.path.basename(path),
             bytes=os.path.getsize(path), sha256=sha256_file(path), seconds=m["trace_seconds"],
             los_by_elevation={f"{r['elevation']:g}": r["los"] for r in sky.statistics(sky.carriers[0])},
             skyline_mismatch=float((sky.los(sky.azimuth, sky.elevation).T != sky._others(sky.carriers[0])[3]).mean()))
    e["skyline_median_deg"] = round(float(np.median(sky.skyline)), 2)
    return e


def trace_one(a, name):
    from propagon.atlas import worlds
    path = os.path.join(a.out, name + ".pgs")
    last = [0.0]

    def progress(i, n, what, *_):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            print(f"{name}: {i}/{n} {what}", flush=True)
    sc = worlds.world_scenario(name, progress=progress)
    sc.save(path + ".part.pgs")
    os.replace(path + ".part.pgs", path)
    e = entry(path, name)
    with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(e, f, indent=1, default=float)
    print(f"{name}: {e['bytes'] / 1e6:.1f} MB, {e['n_paths']} paths, {e['seconds']} s, skyline mismatch {e['skyline_mismatch']:.2%}", flush=True)


def trace(a):
    if a.one:
        return trace_one(a, a.one)
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def one(name):
        if os.path.exists(os.path.join(a.out, name + ".json")):
            return
        cmd = [sys.executable, os.path.abspath(__file__), "trace", "--out", a.out, "--one", name]
        with open(os.path.join(a.out, "trace.log"), "a", encoding="utf-8") as log:
            if subprocess.run(cmd, env=env, stdout=log, stderr=log).returncode:
                print(name, "FAILED", file=log, flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, names(a)))


def index(a):
    from propagon import __version__
    scen, credit = {}, []
    for n in names(a):
        f = os.path.join(a.out, n + ".json")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as g:
                e = json.load(g)
            credit += [x for x in e.pop("attribution", []) if x not in credit]
            scen[n] = e
    lib = a.library
    moon = sum(e["world"] == "moon" for e in scen.values())
    doc = dict(library=lib, title=f"Propagon Worlds: Radio Channels of {moon} Places on the Moon and {len(scen) - moon} on Mars", kind="world",
               base_url=BASE + lib, index_url=f"{BASE}{lib}/library_{lib}.json", doi=None, license="CC-BY-4.0", attribution=credit,
               built_with=a.built_with or f"propagon {__version__}", n_scenarios=len(scen), total_bytes=int(sum(e["bytes"] for e in scen.values())), scenarios=dict(sorted(scen.items())))
    with open(os.path.join(a.out, f"library_{lib}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"{len(scen)} places, {doc['total_bytes'] / 1e6:.0f} MB, {sum(e['n_paths'] for e in scen.values()) / 1e6:.1f} million paths")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["trace", "index"])
    ap.add_argument("--out", default=os.path.expanduser("~/propagon-worlds"))
    ap.add_argument("--only", help="comma-separated names")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--library", default="worlds-1")
    ap.add_argument("--built-with", help="the code the files were computed with, when it is not the release that is installed")
    ap.add_argument("-j", "--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    try:
        {"trace": trace, "index": index}[a.action](a)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
