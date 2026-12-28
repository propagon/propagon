"""Sum up a library remake: what tools/retrace_library.py --remake wrote in OUT.

    python tools/remake_summary.py ~/propagon-remake/atlas-1 ~/propagon-remake/atlas-2 [--fc 28GHz] [--json FILE]

From OUT/index.json and OUT/remake_report.json of each folder: the places done,
the size before and after, the paths and users, where the building heights come
from (shares of all buildings, before and after), the places that keep guessed
heights, and the places where the share of users in line of sight or without any
path changed most at one carrier. --json writes the numbers of every place.
No propagon import: it reads the two files only.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys


# Files made before 9.1.1 do not say where a height comes from: the remake marks the buildings
# exactly 10 m high as assumed, and the others got theirs from the map (height or levels).
SOURCE_NAMES = {"unknown": "map", "height": "map", "levels": "map"}


def load(folder: str) -> tuple[dict, dict]:
    folder = os.path.expanduser(folder)
    idx = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))["scenarios"]
    rep = json.load(open(os.path.join(folder, "remake_report.json"), encoding="utf-8"))
    return idx, rep


def per_place(idx: dict, rep: dict, fc: str) -> dict:
    out = {}
    for name, e in idx.items():
        r = rep.get(name, {})
        b, a = r.get("before", {}), r.get("after", {})
        hs = e.get("height_sources") or r.get("height_sources") or {}
        out[name] = dict(
            buildings=int(e.get("n_buildings", 0)), users=int((e.get("rx_sets") or {}).get("grid", 0)),
            bytes_before=int(r.get("bytes_before") or 0), bytes=int(e["bytes"]), paths=int(e.get("n_paths", 0)),
            paths_before=int(b.get("n_paths", 0)), seconds=float(e.get("seconds", 0)),
            assumed_before=float(r.get("assumed_before", 0)), assumed=float(hs.get("assumed", 0)), sources=hs,
            in_view_before=(b.get("in_view") or {}).get(fc), in_view=(a.get("in_view") or {}).get(fc),
            no_path_before=(b.get("no_path") or {}).get(fc), no_path=(a.get("no_path") or {}).get(fc),
            country=e.get("country", ""))
    return out


def summary(places: dict, fc: str = "28GHz", rise: float = 0.05, keep: float = 0.05) -> list:
    lines = []
    n = len(places)
    nb = sum(p["buildings"] for p in places.values())
    b0, b1 = sum(p["bytes_before"] for p in places.values()), sum(p["bytes"] for p in places.values())
    lines.append(f"{n} places, {sum(p['users'] for p in places.values()):,} users, {nb:,} buildings")
    lines.append(f"size {b0 / 1e9:.2f} -> {b1 / 1e9:.2f} GB (x{b1 / max(b0, 1):.2f}); paths "
                 f"{sum(p['paths_before'] for p in places.values()) / 1e6:.1f} -> "
                 f"{sum(p['paths'] for p in places.values()) / 1e6:.1f} million; worker time "
                 f"{sum(p['seconds'] for p in places.values()) / 3600:.1f} h")
    share: dict = {}
    for p in places.values():
        for k, v in p["sources"].items():
            k = SOURCE_NAMES.get(k, k)
            share[k] = share.get(k, 0.0) + v * p["buildings"]
    lines.append("height of all buildings from: " + ", ".join(
        f"{k} {100 * v / max(nb, 1):.1f} %" for k, v in sorted(share.items(), key=lambda kv: -kv[1])))
    a0 = sum(p["assumed_before"] * p["buildings"] for p in places.values()) / max(nb, 1)
    a1 = sum(p["assumed"] * p["buildings"] for p in places.values()) / max(nb, 1)
    lines.append(f"guessed (assumed) heights: {100 * a0:.1f} % -> {100 * a1:.1f} % of the buildings; places all "
                 f"guessed {sum(p['assumed_before'] >= 0.999 for p in places.values())} -> "
                 f"{sum(p['assumed'] >= 0.999 for p in places.values())}, at least half "
                 f"{sum(p['assumed_before'] >= 0.5 for p in places.values())} -> "
                 f"{sum(p['assumed'] >= 0.5 for p in places.values())}, at least 5 % "
                 f"{sum(p['assumed_before'] >= keep for p in places.values())} -> "
                 f"{sum(p['assumed'] >= keep for p in places.values())}")
    kept = sorted((p["assumed"], name) for name, p in places.items() if p["assumed"] >= keep)
    by_country: dict = {}
    for _, name in kept:
        by_country.setdefault(places[name]["country"], []).append(name)
    lines.append(f"places keeping at least {100 * keep:.0f} % guessed, by country: " + "; ".join(
        f"{c} {len(v)}" for c, v in sorted(by_country.items(), key=lambda kv: (-len(kv[1]), kv[0]))))
    lines.append("  " + ", ".join(f"{name} {100 * a:.0f} %" for a, name in reversed(kept)))
    iv = [(p["in_view_before"], p["in_view"]) for p in places.values() if p["in_view"] is not None
          and p["in_view_before"] is not None]
    npth = [(p["no_path_before"], p["no_path"]) for p in places.values() if p["no_path"] is not None
            and p["no_path_before"] is not None]
    if iv:
        lines.append(f"in line of sight at {fc}, median of the places: {100 * statistics.median(x for x, _ in iv):.1f}"
                     f" -> {100 * statistics.median(y for _, y in iv):.1f} %")
    if npth:
        lines.append(f"without any path at {fc}, median: {100 * statistics.median(x for x, _ in npth):.1f} -> "
                     f"{100 * statistics.median(y for _, y in npth):.1f} %, mean "
                     f"{100 * statistics.mean(x for x, _ in npth):.1f} -> {100 * statistics.mean(y for _, y in npth):.1f} %")
    up = sorted(((p["no_path"] - p["no_path_before"], name) for name, p in places.items()
                 if p["no_path"] is not None and p["no_path_before"] is not None
                 and p["no_path"] - p["no_path_before"] > rise), reverse=True)
    lines.append(f"places where users without any path at {fc} rose by more than {100 * rise:.0f} points: {len(up)}")
    for d, name in up:
        p = places[name]
        lines.append(f"  {name}: {100 * p['no_path_before']:.1f} -> {100 * p['no_path']:.1f} %, guessed heights "
                     f"{100 * p['assumed_before']:.0f} -> {100 * p['assumed']:.0f} %")
    big = sorted(places.items(), key=lambda kv: -kv[1]["bytes"])[:5]
    lines.append("largest files: " + ", ".join(f"{k} {v['bytes'] / 1e6:.1f} MB" for k, v in big))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--fc", default="28GHz")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    every = {}
    for folder in a.folders:
        idx, rep = load(folder)
        missing = sorted(set(rep) - set(idx))
        places = per_place(idx, rep, a.fc)
        print(f"== {folder}" + (f" (in the report, not the index: {', '.join(missing)})" if missing else ""))
        print("\n".join(summary(places, a.fc)))
        every.update(places)
    if len(a.folders) > 1:
        print("== all")
        print("\n".join(summary(every, a.fc)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(every, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
