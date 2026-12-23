"""Move places of a city list onto built-up ground.

    python tools/snap_places.py --library 2 --source osm --only isfahan,aden --write

For each named place, counts the buildings around it (Overture or
OpenStreetMap) and, if its square holds fewer than --min buildings, moves it to
the nearest square that is well built up (see propagon.atlas.city.snap_to_buildings).
Prints a table; with --write the list file is updated in place.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", help="JSON city list (default: the built-in list of --library)")
    ap.add_argument("--library", type=int, default=2)
    ap.add_argument("--only", required=True, help="comma-separated names")
    ap.add_argument("--source", default="overture", choices=["overture", "osm"])
    ap.add_argument("--radius", type=float, default=200.0, help="half side of the square (m)")
    ap.add_argument("--search", type=float, default=3000.0, help="search radius (m)")
    ap.add_argument("--min", type=int, default=20, help="buildings a square needs")
    ap.add_argument("--write", action="store_true", help="update the list file")
    a = ap.parse_args(argv)

    from propagon.atlas.city import snap_to_buildings
    path = a.list or os.path.join(ROOT, "propagon", "atlas", "data", f"cities_v{a.library}.json")
    text = open(path, encoding="utf-8").read()
    doc = json.loads(text)
    want = a.only.split(",")
    by = {c["name"]: c for c in doc["cities"]}
    missing = [n for n in want if n not in by]
    if missing:
        sys.exit(f"not in {path}: {', '.join(missing)}")
    print(f"{'name':28s} {'old lat, lon':>22s} {'new lat, lon':>22s} {'before':>6s} {'after':>6s} {'moved m':>8s}")
    changed = 0
    for n in want:
        c = by[n]
        try:
            r = snap_to_buildings(c["lat"], c["lon"], a.radius, a.search, a.source, a.min)
        except Exception as exc:  # noqa: BLE001 - report and go on
            print(f"{n:28s} {c['lat']:10.5f},{c['lon']:11.5f}  FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"{n:28s} {c['lat']:10.5f},{c['lon']:11.5f} {r['lat']:10.5f},{r['lon']:11.5f} "
              f"{r['n_before']:6d} {r['n_buildings']:6d} {r['moved_m']:8.0f}")
        if r["moved_m"] > 0:
            c["lat"], c["lon"] = r["lat"], r["lon"]
            changed += 1
    if a.write and changed:
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=1, ensure_ascii=False) + ("\n" if text.endswith("\n") else ""))
        print(f"wrote {changed} new points to {path}")


if __name__ == "__main__":
    main()
