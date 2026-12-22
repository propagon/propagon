"""Street-length statistics of a city from the open Overture Maps road network.

    python tools/measure_street_lengths.py --box 52.47 13.30 52.56 13.47

Reads the road segments of the box (motor roads of the city street classes), joins them
into a graph, treats junctions closer than ``--merge`` metres as one (the two sides of a
divided road) and measures the way between neighbouring crossings, where at least
three roads meet. Prints the statistics used by ``Track.street(street_length="berlin")``.

Needs ``pyarrow`` and ``shapely``. Data: Overture Maps Foundation, OpenStreetMap contributors
(ODbL).
"""
import argparse
import json
import math
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from propagon.scene import OVERTURE_S3, _HTTPRange, overture_releases

CLASSES = ("primary", "secondary", "tertiary", "residential", "unclassified", "living_street")


def fetch(south, west, north, east, release):
    import pyarrow.parquet as pq
    prefix = f"release/{release}/theme=transportation/type=segment/"
    with urllib.request.urlopen(f"{OVERTURE_S3}/?list-type=2&prefix={prefix}", timeout=60) as r:
        text = r.read().decode()
    keys = re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text)

    def groups(item):
        key, size = item
        md = pq.ParquetFile(_HTTPRange(f"{OVERTURE_S3}/{key}", int(size))).metadata
        names = [md.schema.column(i).path for i in range(md.num_columns)]
        ci = [names.index(f"bbox.{c}") for c in ("xmin", "ymin", "xmax", "ymax")]
        sel = []
        for g in range(md.num_row_groups):
            st = [md.row_group(g).column(i).statistics for i in ci]
            if st[2].max >= west and st[0].min <= east and st[3].max >= south and st[1].min <= north:
                sel.append(g)
        return key, int(size), sel

    with ThreadPoolExecutor(16) as ex:
        index = [x for x in ex.map(groups, keys) if x[2]]
    rows = []
    for key, size, sel in index:
        pf = pq.ParquetFile(_HTTPRange(f"{OVERTURE_S3}/{key}", size))
        for g in sel:
            t = pf.read_row_group(g, columns=["geometry", "bbox", "class", "subtype", "connectors"])
            for r in t.to_pylist():
                b = r["bbox"]
                if r["class"] in CLASSES and b["xmax"] >= west and b["xmin"] <= east \
                        and b["ymax"] >= south and b["ymin"] <= north:
                    rows.append(r)
    return rows


def block_lengths(rows, lat0, merge):
    """Lengths [m] of the ways between neighbouring crossings."""
    import shapely
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110574.0
    pos, edges = {}, []
    for r in rows:
        line = shapely.transform(shapely.from_wkb(r["geometry"]), lambda p: p * [kx, ky])
        con = sorted(r["connectors"], key=lambda c: c["at"])
        for c in con:
            p = line.interpolate(c["at"], normalized=True)
            pos[c["connector_id"]] = (p.x, p.y)
        for a, b in zip(con, con[1:]):
            d = (b["at"] - a["at"]) * line.length
            if d > 0:
                edges.append((a["connector_id"], b["connector_id"], d))
    deg = defaultdict(int)
    for a, b, _ in edges:
        deg[a] += 1
        deg[b] += 1
    # one crossing per group of junctions closer than ``merge``
    junction = [n for n in pos if deg[n] >= 3]
    tree = shapely.STRtree(shapely.points([pos[n] for n in junction]))
    parent = {n: n for n in pos}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    i, j = tree.query(shapely.points([pos[n] for n in junction]), predicate="dwithin",
                      distance=merge)
    for a, b in zip(i, j):
        parent[root(junction[a])] = root(junction[b])
    graph = defaultdict(dict)
    for k, (a, b, d) in enumerate(edges):
        a, b = root(a), root(b)
        if a != b:
            graph[a][k] = (b, d)
            graph[b][k] = (a, d)
    crossing = {n for n in graph if len(graph[n]) >= 3}
    out, seen = [], set()
    for n in crossing:
        for k in graph[n]:
            if k in seen:
                continue
            seen.add(k)
            m, d = graph[n][k]
            last = k
            while m not in crossing and len(graph[m]) == 2:
                last = next(q for q in graph[m] if q != last)
                if last in seen:
                    break
                seen.add(last)
                m, step = graph[m][last]
                d += step
            if m in crossing and m != n:
                out.append(d)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=float, nargs=4, required=True, metavar=("S", "W", "N", "E"))
    ap.add_argument("--merge", type=float, default=35.0)
    ap.add_argument("--release")
    a = ap.parse_args()
    release = a.release or overture_releases()[-1]
    rows = fetch(*a.box, release)
    d = block_lengths(rows, 0.5 * (a.box[0] + a.box[2]), a.merge)
    lg = np.log(d)
    print(json.dumps(dict(release=release, segments=len(rows), streets=int(d.size),
                          mean=round(float(d.mean()), 1), std=round(float(d.std()), 1),
                          quantiles={q: round(float(np.percentile(d, q)), 1)
                                     for q in (5, 10, 25, 50, 75, 90, 95)},
                          log_median=round(float(np.exp(lg.mean())), 1),
                          log_sigma=round(float(lg.std()), 3)), indent=1))


if __name__ == "__main__":
    main()
