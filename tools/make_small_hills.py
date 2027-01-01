"""How high are the small hills of Mars? Makes ``propagon/data/mars_small_hills.json`` for :mod:`propagon.small_hills` and tries it.

    python tools/make_small_hills.py            # the table and docs/small-hills.json, about 6 minutes, reads 10 GB
    python tools/make_small_hills.py --links    # the loss of radio links at the same places, 6 minutes more

The places: 240 of the 1,261 public 1 m maps of Mars (HiRISE, controlled, USGS Astrogeology), drawn by chance; 225 of them cover a square of 4.5 km.
Scientists choose what HiRISE looks at, and these places are somewhat rougher than the planet: the larger hills around have 15 m (rms, median) instead of 10 m
at 1,659 places with a 20 m map that are spread evenly. At the same larger hills the smaller ones agree within 12 % at 600 to 1,700 m.

The table: heights (rms) of the waves of each half octave from 2 km to 22 m, against the relief of the larger hills in the global map. The trial: the share of
the ground within 2 km that sees a mast of 2, 5, 10 or 30 m, on the 1 m map, on the global map and with drawn hills, whose table comes from the other half of
the places. Two numbers of the table are chosen with this trial: ``scale`` (hills by chance hide more than real hills with the same spectrum) and ``wider``
(real places differ more). The others are measured."""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from propagon import planets as pp
from propagon import small_hills as sh
from propagon import surface
from propagon.picture_maps import _BUCKET, average_maps

ROOT = Path(__file__).resolve().parents[1]
TABLE, FILE = ROOT / "propagon" / "data" / "mars_small_hills.json", ROOT / "docs" / "small-hills.json"
EDGES = np.array([2000, 1400, 1000, 707, 500, 354, 250, 177, 125, 88, 62.5, 44, 31.2, 22])
N, D, MASTS, PHONE = 448, 10.0, (2.0, 5.0, 10.0, 30.0), 1.5
# the maps to fill up: the waves that tell the strength of the smaller ones, the windows in which they are measured, and what is chosen with the trial
KINDS = {"global": dict(waves_m=[1400, 4000], step_m=200.0, window_m=4600.0, edges_m=EDGES.tolist(), wider=1.25, uneven=0.45, uneven_varies=0.4, scale=0.7, shorter=0.7),
         "mars-20m": dict(waves_m=[250, 500], step_m=20.0, window_m=2400.0, edges_m=EDGES[3:].tolist(), wider=1.25, uneven=0.45, uneven_varies=0.4, scale=0.7, shorter=0.7)}
G = (np.arange(N) - (N - 1) / 2) * D
COARSE = (np.arange(N // 2) - (N // 2 - 1) / 2) * 2 * D
WIDE = np.arange(-16, 17) * 200.0                                        # three windows of 4.6 km side by side each way


def ground(source, lat, lon, x, spacing):
    X, Y = np.meshgrid(x, x)
    return np.asarray(pp._heights(source, *pp.travel(pp.MARS, (lat, lon), np.degrees(np.arctan2(X, Y)), np.hypot(X, Y)), None, spacing, True), float)


def read(p):
    """The 1 m map every 10 m, the global map every 20 m and every 200 m, and the mean of the 20 m maps if there are any."""
    source = "mars-463m" if pp._wrong("mars-200m", p["lat"], p["lon"]) else "mars-200m"
    try:
        mean = ground(average_maps("mars", p["lat"], p["lon"], 6000.0), p["lat"], p["lon"], COARSE, 20.0)
    except ValueError:                                                     # no map, or none near the poles
        mean = np.full((N // 2, N // 2), np.nan)
    return pp._filled(ground(_BUCKET + p["map"], p["lat"], p["lon"], G, D)), ground(source, p["lat"], p["lon"], COARSE, 20.0), ground(source, p["lat"], p["lon"], WIDE, 200.0), mean


def spectrum(z, d):
    """log10 of the height (rms, m) of the waves in each band, without the slope of the square."""
    n = len(z)
    X, Y = np.meshgrid(np.arange(n) / n - 0.5, np.arange(n) / n - 0.5)
    P = np.c_[X.ravel(), Y.ravel(), np.ones(n * n)]
    w = np.outer(np.hanning(n), np.hanning(n))
    F = np.abs(np.fft.fft2((z - (P @ np.linalg.lstsq(P, z.ravel(), rcond=None)[0]).reshape(n, n)) * w / np.sqrt((w ** 2).mean()))) ** 2 / n ** 4
    wave = 1 / np.maximum(np.hypot(np.fft.fftfreq(n, d)[:, None], np.fft.fftfreq(n, d)[None]), 1e-12)
    return np.array([0.5 * np.log10(max(F[(wave < a) & (wave >= b)].sum(), 1e-12)) for a, b in zip(EDGES[:-1], EDGES[1:])])


def views(z, d):
    """Share of the 1,600 squares of 100 m within 2 km that see a mast in the middle, for each height of the mast."""
    c = np.arange(-1950.0, 2000.0, 100.0)
    X, Y = (q.ravel() for q in np.meshgrid(c, c))
    t, far, o, n = np.linspace(0, 1, 201)[1:-1], np.hypot(X, Y), (len(z) - 1) / 2, len(z)

    def at(x, y):
        x, y = x / d + o, y / d + o
        i, j = np.clip(x.astype(int), 0, n - 2), np.clip(y.astype(int), 0, n - 2)
        u, v = x - i, y - j
        return (z[j, i] * (1 - u) + z[j, i + 1] * u) * (1 - v) + (z[j + 1, i] * (1 - u) + z[j + 1, i + 1] * u) * v
    way = at(np.outer(X, t), np.outer(Y, t)) + (far ** 2)[:, None] * t * (1 - t) / (2 * pp.MARS.radius)
    need = ((way - (at(X, Y) + PHONE)[:, None] * t) / (1 - t)).max(1) - at(np.zeros(1), np.zeros(1))[0]                      # the mast that each square needs
    return [float((need < m).mean()) for m in MASTS]


def measure(maps):
    """The bands of the 1 m map and of the mean, the relief of the larger hills on both kinds of maps, and the shares in view of the 1 m map."""
    fine, _, wide, mean = maps
    kinds = {k: {a: np.array(v) if isinstance(v, list) else v for a, v in t.items()} for k, t in KINDS.items()}
    has = np.isfinite(mean).mean() > 0.95
    return (spectrum(fine, D), spectrum(pp._filled(mean), 2 * D) if has else np.full(len(EDGES) - 1, np.nan), float(sh._relief(wide[5:28, 5:28], kinds["global"])[0][0, 0]),
            float(sh._relief(pp._filled(mean), kinds["mars-20m"])[0].mean()) if has else np.nan, views(fine, D))


def fit(kind, level, relief, lat):
    """The table from the places: a line for each band, and how far each place lies from these lines."""
    level = level[:, len(EDGES) - len(KINDS[kind]["edges_m"]):]
    X = np.c_[relief, np.maximum(np.abs(lat) - 30, 0) / 10, np.ones(len(relief))]
    c, *_ = np.linalg.lstsq(X, level, rcond=None)
    return dict(places=len(level), **KINDS[kind], slope=c[0].round(3).tolist(), polar=c[1].round(3).tolist(), level=c[2].round(3).tolist(), most=level.max(0).round(2).tolist(),
                relief=relief.round(2).tolist(), apart=(level - X @ c).round(2).tolist())


def grounds(k, seeds, kind, maps, table, lat):
    """A map without the small hills, and the same with each of the drawn hills."""
    _, base, wide, mean = maps
    table = {a: np.array(v) if isinstance(v, list) else v for a, v in table.items()}
    larger, first = (wide, WIDE[0]) if kind == "global" else (pp._filled(mean), COARSE[0])
    base = base if kind == "global" else larger
    relief, has = sh._relief(larger, table)
    return base, [base + sh._draw(relief, has, table, (first, first), COARSE, COARSE, 1000 * k + s, lat) for s in range(seeds)]


def trial(q):
    """The share in view on a map, and with each of the drawn hills."""
    base, drawn = grounds(*q)
    return views(base, 2 * D), [views(z, 2 * D) for z in drawn]


def along(z, d):
    """Share in view, share with a loss of less than 20 dB below free space and mean loss in dB (up to 60), at 0.45 and at 2.4 GHz: from a mast of 10 m to 1.5 m,
    on four lines of 2 km from the middle."""
    c, n = len(z) // 2, int(2040 / d) + 1
    lines = surface.ground_lines("mars", fc=(450e6, 2.4e9), height=10.0, receiver=PHONE, step=20.0, detail=0.2,
                                 profiles=[(np.arange(n) * d, q[:n]) for q in (z[c, c:], z[c, c::-1], z[c:, c], z[c::-1, c])])
    return [[float(lines.visible.mean()), float((lines.loss_db[:, f] < 20).mean()), float(np.minimum(lines.loss_db[:, f], 60).mean())] for f in (0, 1)]


def links(q):
    """:func:`along` on the 1 m map, on the other map and with each of the drawn hills."""
    base, drawn = grounds(*q)
    return along(q[3][0], D), along(base, 2 * D), [along(z, 2 * D) for z in drawn]


def compared(real, base, drawn):
    """Means over the places, and how far a single place is off (the middle of its drawings)."""
    low, high = drawn.min(1), drawn.max(1)
    rows = {"1 m map": real.mean(0), "map": base.mean(0), "with small hills": drawn.mean((0, 1)), "error at one place, map": np.sqrt(((base - real) ** 2).mean(0)),
            "error at one place, with small hills": np.sqrt(((drawn.mean(1) - real) ** 2).mean(0)), f"places inside the range of {drawn.shape[1]} drawings": ((real >= low) & (real <= high)).mean(0)}
    return {k: np.round(v, 3).tolist() for k, v in rows.items()}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--links", action="store_true", help="try the loss of radio links with the table that is there")
    a.add_argument("--seeds", type=int, default=12, help="drawings for each place")
    a.add_argument("--keep", help="folder for the heights that were read, for another run")
    a = a.parse_args()
    start, d = time.time(), json.loads(FILE.read_text())
    places, kept, seeds = d["places"], a.keep and Path(a.keep), a.seeds

    def get(p):
        f = kept and kept / (p["map"].split("/")[-2] + ".npz")
        if f and f.exists():
            return tuple(np.load(f)[k].astype(float) for k in "abcd")
        r = read(p)
        if f:
            np.savez(f, **dict(zip("abcd", (q.astype(np.float32) for q in r))))
        return r
    with ThreadPoolExecutor(12) as pool:
        maps = list(pool.map(get, places))
    print(f"read in {time.time() - start:.0f} s", flush=True)
    with Pool(4) as pool:
        level, shown, large, medium, truth = (np.array(v) for v in zip(*pool.map(measure, maps, chunksize=4)))
        on, tables, lat = np.isfinite(medium), {}, np.array([p["lat"] for p in places])
        d["links" if a.links else "in_view"] = {}
        for kind, use, relief in (("global", np.ones(len(maps), bool), large), ("mars-20m", on, medium)):
            who = np.flatnonzero(use)
            tables[kind] = fit(kind, level[who], relief[who], lat[who])
            half = [fit(kind, *(v[who[1 - k::2]] for v in (level, relief, lat))) for k in (0, 1)]        # the hills of a place never come from its own map
            todo = [(int(k), seeds, kind, maps[k], half[i % 2], float(lat[k])) for i, k in enumerate(who)]
            if a.links:
                real, base, drawn = (np.array(v) for v in zip(*pool.map(links, todo, chunksize=2)))
                d["links"][kind] = dict(places=len(who), **{f"{f} GHz": compared(real[:, i], base[:, i], drawn[:, :, i]) for i, f in enumerate((0.45, 2.4))})
                continue
            base, drawn = (np.array(v) for v in zip(*pool.map(trial, todo, chunksize=4)))
            d["in_view"][kind] = dict(places=len(who), **{f"mast of {m:g} m": compared(truth[who][:, i], base[:, i], drawn[:, :, i]) for i, m in enumerate(MASTS)})
            for k, r, b, s in zip(who, truth[who], base, drawn):
                places[k]["relief_m" if kind == "global" else "relief_20m_m"] = round(float(10 ** relief[k]), 1)
                places[k]["in_view" if kind == "global" else "in_view_20m"] = [round(float(v), 2) for v in (r[2], b[2], s[:, 2].min(), s[:, 2].mean(), s[:, 2].max())]
    if not a.links:
        about = ("log10 of the height (rms, m) of waves of half an octave on Mars = slope times relief + polar times (degrees of latitude beyond 30) / 10 + level; relief: log10 of the height of the larger hills, waves of waves_m in windows of "
                 "window_m, on the global maps and on the mean of the 20 m maps; apart: how far each measured place lies from these lines")
        TABLE.write_text(json.dumps(dict(about=about, **tables), separators=(",", ":")).replace(',"', ',\n"') + "\n")
        gone = [np.std(tables["global"]["apart"], 0), np.r_[np.zeros(3), np.std(tables["mars-20m"]["apart"], 0)]]
        d["bands"] = [dict(from_m=float(u), to_m=float(v), median_m=round(float(10 ** np.median(q)), 2), ten_percent_m=round(float(10 ** np.percentile(q, 10)), 2),
                           ninety_percent_m=round(float(10 ** np.percentile(q, 90)), 2), shown_by_mean_of_20m_maps=round(float(10 ** np.median(w)), 2), scatter=round(float(10 ** x), 2),
                           scatter_with_20m_maps=round(float(10 ** y), 2)) for u, v, q, w, x, y in zip(EDGES[:-1], EDGES[1:], level.T, (shown - level)[on].T, *gone)]
        print(json.dumps(d["bands"]))
    print(json.dumps(d["links" if a.links else "in_view"], indent=1))
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", json.dumps(d, indent=1))        # each place and each list on one line
    FILE.write_text(re.sub(r"\{\s+([^{}]*?)\s+\}", lambda m: "{" + " ".join(m[1].split()) + "}", text) + "\n")
    print(f"{time.time() - start:.0f} s")
