"""Build the satellite library: the sky over real places (propagon.atlas.sky).

    python tools/build_sky.py fetch --out ~/propagon-sky           # maps, terrain and building heights of every place
    python tools/build_sky.py trace --out ~/propagon-sky -j 4      # trace them, one place per process
    python tools/build_sky.py index --out ~/propagon-sky           # library_sat-1.json and a summary per environment

The places come from propagon/atlas/data/sky_places.json (or --list FILE). Finished files are skipped, so every
command can be stopped and run again. Reading the maps needs ``pip install propagon[cities]``.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from importlib import resources

BASE = "https://github.com/propagon/propagon/releases/download/"


def places(a) -> dict:
    text = open(a.list, encoding="utf-8").read() if a.list else resources.files("propagon.atlas").joinpath("data/sky_places.json").read_text(encoding="utf-8")
    p = json.loads(text)
    return {k: p[k] for k in (a.only.split(",") if a.only else p)}


def scene_file(a, name):
    return os.path.join(a.out, "scenes", name + ".pkl")


def fetch_one(a, name, p):
    from propagon import atlas
    from propagon.atlas.heights import LIBRARY_HEIGHTS
    if os.path.exists(scene_file(a, name)):
        return "there"
    t = time.time()
    got = atlas.city_scene(p["lat"], p["lon"], a.reach, heights=LIBRARY_HEIGHTS)
    with open(scene_file(a, name) + ".part", "wb") as f:
        pickle.dump(got, f)
    os.replace(scene_file(a, name) + ".part", scene_file(a, name))
    return f"{got[0].n_buildings} buildings, {got[0].n_triangles} triangles, {time.time() - t:.0f} s"


def fetch(a):
    os.makedirs(os.path.join(a.out, "scenes"), exist_ok=True)

    def one(kv):
        try:
            print(kv[0], fetch_one(a, *kv), flush=True)
        except Exception as exc:  # noqa: BLE001 - go on with the next place
            print(kv[0], "FAILED", repr(exc), flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, places(a).items()))


def trace_one(a, name, p):
    from propagon import atlas
    from propagon.atlas.city import sha256_file
    from propagon.atlas.heights import LIBRARY_HEIGHTS
    with open(scene_file(a, name), "rb") as f:
        scene, attribution = pickle.load(f)
    path = os.path.join(a.out, name + "-sky.pgs")
    sc = atlas.city_sky(name + "-sky", p["lat"], p["lon"], reach_m=a.reach, scene=scene, attribution=attribution,
                        heights=LIBRARY_HEIGHTS, meta={k: v for k, v in p.items() if k not in ("lat", "lon")})
    sc.save(path + ".part.pgs")
    os.replace(path + ".part.pgs", path)
    sky = atlas.Sky.open(path)
    e = sc.summary()
    e.pop("materials", None)
    e.update({k: v for k, v in p.items()}, kind="satellite", directions=len(sky.sky), users=len(sky.street), file=os.path.basename(path),
             bytes=os.path.getsize(path), sha256=sha256_file(path), seconds=sc.meta["trace_seconds"], height_sources=sc.meta["height_sources"],
             attribution=attribution,
             los_by_elevation={f"{r['elevation']:g}": r["los"] for r in sky.statistics(sky.carriers[0])},
             blocked_excess_db={f"{fc / 1e9:g}GHz": {f"{r['elevation']:g}": r["blocked_excess_db"] for r in sky.statistics(fc)} for fc in sky.carriers},
             skyline_mismatch=float((sky.los(sky.azimuth, sky.elevation).T != sky._others(sky.carriers[0])[3]).mean()))
    with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(e, f, indent=1, default=float)
    print(f"{name}: {e['bytes'] / 1e6:.1f} MB, {e['n_paths']} paths, {e['seconds']} s", flush=True)


def trace(a):
    if a.one:
        return trace_one(a, a.one, places(a)[a.one])
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def one(name):
        if os.path.exists(os.path.join(a.out, name + ".json")) or not os.path.exists(scene_file(a, name)):
            return
        cmd = [sys.executable, os.path.abspath(__file__), "trace", "--out", a.out, "--reach", str(a.reach), "--one", name]
        with open(os.path.join(a.out, "trace.log"), "a", encoding="utf-8") as log:
            if subprocess.run(cmd + (["--list", a.list] if a.list else []), env=env, stdout=log, stderr=log).returncode:
                print(name, "FAILED", file=log)
    size = {n: os.path.getsize(scene_file(a, n)) for n in places(a) if os.path.exists(scene_file(a, n))}
    with ThreadPoolExecutor(a.jobs) as ex:                 # the small ones first
        list(ex.map(one, sorted(size, key=size.get)))


def index(a):
    from propagon import __version__
    scen, credit = {}, []
    for n in places(a):
        f = os.path.join(a.out, n + ".json")
        if os.path.exists(f):
            e = json.load(open(f, encoding="utf-8"))
            credit += [x for x in e.pop("attribution", []) if x not in credit]
            scen[e["name"]] = e
    lib = a.library
    doc = dict(library=lib, title=f"Propagon Sky: Ray-Traced Satellite Channels over {len(scen)} Real Places at 2, 20 and 30 GHz", kind="satellite",
               base_url=BASE + lib, index_url=f"{BASE}{lib}/library_{lib}.json", doi=None, license="ODbL-1.0", attribution=credit,
               built_with=f"propagon {__version__}", n_scenarios=len(scen), total_bytes=int(sum(e["bytes"] for e in scen.values())),
               scenarios=dict(sorted(scen.items())))
    with open(os.path.join(a.out, f"library_{lib}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"{len(scen)} places, {doc['total_bytes'] / 1e9:.2f} GB, {sum(e['n_paths'] for e in scen.values()) / 1e6:.0f} million paths")
    for env in ("dense-urban", "urban", "suburban", "rural"):
        m = [e for e in scen.values() if e["environment"] == env]
        if m:
            print(f"{env:12s} {len(m):3d} places, line of sight at", ", ".join(
                f"{k}: {sum(e['los_by_elevation'][k] for e in m) / len(m):.0%}" for k in m[0]["los_by_elevation"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fetch", "trace", "index"])
    ap.add_argument("--out", default=os.path.expanduser("~/propagon-sky"))
    ap.add_argument("--list")
    ap.add_argument("--only", help="comma-separated names")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--reach", type=float, default=400.0, help="half side of the scene (m)")
    ap.add_argument("--library", default="sat-1")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    try:
        {"fetch": fetch, "trace": trace, "index": index}[a.action](a)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
