"""Where should I put base stations, and how many do I need?"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .core import Setting, SettingError, bars, fmt, heat, lines, study, table

RANDOM_ORDERS = 300


def load_map(p, ctx):
    from ..scene import city_grid, from_geojson, from_mesh, from_osm
    if not p["map"]:
        return city_grid(6, 5, 80.0, 20.0, height=(12.0, 40.0), seed=3)
    f = ctx.path(p["map"])
    low = f.lower()
    if low.endswith((".obj", ".ply")):
        return from_mesh(f)
    return (from_geojson if low.endswith((".geojson", ".json")) and "overpass" not in low else from_osm)(f)


def spread(q, n):
    """``n`` of the points ``q``, far from each other: each next one is the furthest from those already taken."""
    if len(q) <= n:
        return q
    take = [int(np.argmin(np.linalg.norm(q[:, :2] - q[:, :2].mean(0), axis=1)))]
    d = np.linalg.norm(q[:, :2] - q[take[0], :2], axis=1)
    while len(take) < n:
        take.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(q[:, :2] - q[take[-1], :2], axis=1))
    return q[take]


def places(scene, p, area):
    """Candidate positions: the roof corner nearest the middle of the map, or poles in the streets."""
    x0, x1, y0, y1 = area
    mid, out = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), []
    if p["where"] in ("roofs", "both"):
        for b in scene.buildings:
            if b.top < p["lowest_roof_m"]:
                continue
            f = np.asarray(b.footprint, float)
            c = f.mean(0)
            q = f[np.argmin(np.linalg.norm(f - mid, axis=1))]
            q = q + (c - q) / max(np.linalg.norm(c - q), 1e-9) * min(0.7, np.linalg.norm(c - q))
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
                out.append([*q, b.top + p["mast_m"]])
    roofs = spread(np.array(out).reshape(-1, 3), p["candidates"] if p["where"] == "roofs" else (p["candidates"] + 1) // 2)
    poles = np.zeros((0, 3))
    if p["where"] in ("poles", "both"):
        step = max(5.0, min(x1 - x0, y1 - y0) / 25)
        X, Y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
        q = np.c_[X.ravel(), Y.ravel(), np.full(X.size, scene.ground_z + p["pole_m"])]
        poles = spread(q[scene.inside(q) < 0], p["candidates"] - len(roofs))
    q = np.vstack([roofs, poles])
    if len(q) < 2:
        raise SettingError("there are fewer than two places for a base station on this map. Lower lowest_roof_m, or set where to poles")
    return q


def order(ok, target):
    """Greedy choice: each next site covers most of what is still uncovered. Returns the sites and the shares."""
    left, have, picked, share = list(range(len(ok))), np.zeros(ok.shape[1], bool), [], []
    while left:
        gain = [int((ok[i] & ~have).sum()) for i in left]
        if max(gain) == 0:
            break
        i = left.pop(int(np.argmax(gain)))
        have |= ok[i]
        picked.append(i)
        share.append(100 * have.mean())
    n = next((k + 1 for k, s in enumerate(share) if s >= target), None)
    return picked, share, n


def smallest(ok, target, below, most=300_000):
    """The smallest set that reaches ``target`` with fewer than ``below`` sites, trying every set. Returns the set or
    ``None``, and whether everything smaller could be tried."""
    for k in range(1, below):
        if math.comb(len(ok), k) > most:
            return None, False
        for c in itertools.combinations(range(len(ok)), k):
            if 100 * ok[list(c)].any(0).mean() >= target:
                return list(c), True
    return None, True


@study("sites", "Where should I put base stations, and how many do I need?",
       "Traces rays from every possible place on a map, then picks the fewest base stations that give enough signal in the streets.",
       [Setting("map", "", "Map file: OpenStreetMap (.osm), GeoJSON, .obj or .ply. Empty: a made-up city of 30 blocks"),
        Setting("where", "roofs", "Where a base station can stand", options=("roofs", "poles", "both")),
        Setting("candidates", 14, "Number of possible places to try", lo=2, hi=60),
        Setting("lowest_roof_m", 12.0, "Lowest roof that can carry a base station", "m", 0, 500),
        Setting("mast_m", 3.0, "Height of the antennas above the roof", "m", 0.5, 50),
        Setting("pole_m", 8.0, "Height of the antennas on a pole", "m", 2, 50),
        Setting("frequency_ghz", 3.5, "Carrier frequency", "GHz", 0.5, 100),
        Setting("bandwidth_mhz", 100.0, "Bandwidth", "MHz", 5, 400),
        Setting("power_dbm", 49.0, "Transmit power of a sector over the whole bandwidth", "dBm", 0, 65),
        Setting("sectors", 3, "Sectors of a base station: 3, or 1 that sends in all directions", lo=1, hi=3),
        Setting("downtilt_deg", 8.0, "Downtilt of the sector antennas", "degrees", 0, 45),
        Setting("signal_dbm", -85.0, "Signal strength (SS-RSRP) a place needs, outdoors at 1.5 m", "dBm", -140, -20),
        Setting("target_share", 95.0, "Share of the outdoor area that needs this signal", "%", 1, 100),
        Setting("margin_db", 6.0, "Second look: the same if the signal is this much weaker than computed", "dB", 0, 30),
        Setting("reflections", 2, "Reflections that a ray can have", lo=0, hi=6),
        Setting("step_m", 10.0, "Distance between the points of the map", "m", 1, 100)],
       quick=dict(candidates=8, step_m=20.0), repeats=1, memory=3.0, minutes=0.5)
def sites(p, ctx):
    from ..antenna import AntennaArray
    from ..coverage import Site, coverage_map
    if p["sectors"] == 2:
        raise SettingError("sectors must be 1 or 3")
    scene = load_map(p, ctx)
    if not scene.n_buildings:
        raise SettingError("this map has no buildings with a footprint")
    f = np.vstack([b.footprint for b in scene.buildings])
    area = (*np.sort([f[:, 0].min(), f[:, 0].max()]), *np.sort([f[:, 1].min(), f[:, 1].max()]))
    xs, ys = (np.arange(a + p["step_m"] / 2, b, p["step_m"]) for a, b in (area[:2], area[2:]))
    if len(xs) * len(ys) > 60_000:
        raise SettingError(f"the map would have {len(xs) * len(ys):,} points. Take a larger step_m or a smaller map")
    spots = places(scene, p, area)
    if p["sectors"] == 3:
        ant = AntennaArray(8, 1, "V", "3gpp", v_spacing=0.8, electrical_tilt=90.0 + p["downtilt_deg"], fc=p["frequency_ghz"] * 1e9)
        cells = [s for q in spots for s in Site.tri_sector(q, p["power_dbm"], ant, downtilt_deg=0.0)]
    else:
        cells = [Site(q, p["power_dbm"]) for q in spots]
    ctx.progress(0.05, "Tracing rays from every possible place")
    m = coverage_map(cells, xs, ys, z=1.5 + scene.ground_z, fc=p["frequency_ghz"] * 1e9, scene=scene, bandwidth=p["bandwidth_mhz"] * 1e6,
                     max_depth=p["reflections"], diffraction=True)
    ctx.progress(0.9, "Choosing the sites")
    scs = 30e3 if p["frequency_ghz"] < 10 else 120e3
    n_sub = round(0.95 * p["bandwidth_mhz"] * 1e6 / scs)                                    # the carrier less its guard bands
    out = ~m.indoor
    rsrp = np.nan_to_num(m.rx_dbm[:, out], nan=-300.0, neginf=-300.0) - 10 * np.log10(n_sub)
    best = rsrp.reshape(len(spots), -1, rsrp.shape[1]).max(1)                               # (places, points), best sector
    ok = best >= p["signal_dbm"]
    picked, share, n = order(ok, p["target_share"])
    everywhere = 100 * ok.any(0).mean()
    proved = False
    if n is not None:
        fewer, proved = smallest(ok, p["target_share"], n)
        if fewer:                                           # the greedy choice was not the best one
            rest = np.zeros(ok.shape[1], bool)
            fewer.sort(key=lambda i: -ok[i].sum())
            share = []
            for i in fewer:
                rest = rest | ok[i]
                share.append(100 * rest.mean())
            picked, n = fewer, len(fewer)
    use = picked[:n] if n is not None else picked
    weak = best >= p["signal_dbm"] + p["margin_db"]
    _, share_w, n_w = order(weak, p["target_share"])
    rng = np.random.default_rng(ctx.seed)
    rnd = np.array([100 * np.maximum.accumulate(ok[rng.permutation(len(ok))], axis=0).mean(1) for _ in range(RANDOM_ORDERS)])
    hit = (rnd >= p["target_share"]).any(1)
    n_rnd = float(np.median(np.where(hit, (rnd >= p["target_share"]).argmax(1) + 1, np.inf)))
    of = f"{fmt(p['target_share'])} % of the streets and open places"
    if n is None:
        poles = ", poles in the streets," if p["where"] == "roofs" else ""
        text = (f"Even with base stations at all {len(spots)} places you allow, only {fmt(everywhere)} % of the outdoor area gets "
                f"{fmt(p['signal_dbm'])} dBm, and you asked for {fmt(p['target_share'])} %. Allow more places{poles} or more power.")
    else:
        s = "" if n == 1 else "s"
        text = f"{n} base station{s} give{'s' if n == 1 else ''} {of} at least {fmt(p['signal_dbm'])} dBm. The map shows where to put {'it' if n == 1 else 'them'}."
        if math.isfinite(n_rnd) and n_rnd > n:
            text += f" With places picked at random from the same list, you would need about {fmt(n_rnd)}."
        if p["margin_db"] > 0:
            text += (f" If the signal turns out {fmt(p['margin_db'])} dB weaker than computed, " +
                     ("the answer stays the same." if n_w == n else f"you need {n_w}." if n_w is not None else f"these places are not enough: all of them reach {fmt(100 * weak.any(0).mean())} %."))
    now = np.full(m.indoor.shape, np.nan)
    now[out] = best[use].max(0)
    count = np.arange(1, len(spots) + 1)
    pad = lambda v: (list(v) + [v[-1]] * len(count))[:len(count)] if len(v) else [0.0] * len(count)
    q = spots[use]
    alone = [100 * ok[i].mean() for i in use]
    k = [("Base stations", str(n) if n is not None else f"more than {len(spots)}")]
    if n is not None:
        k.append(("Area with enough signal", f"{fmt(share[n - 1])} %"))
    k += [("Picked at random", f"about {fmt(n_rnd)}" if math.isfinite(n_rnd) else f"more than {len(spots)}")]
    if p["margin_db"] > 0:
        k.append((f"If the signal is {fmt(p['margin_db'])} dB weaker", str(n_w) if n_w is not None else f"more than {len(spots)}"))
    return dict(
        answer=text, kpis=k,
        charts=[heat("Signal with the chosen base stations", "x (m)", "y (m)", now, xs, ys, "dBm", [("Base station", q[:, 0], q[:, 1])]),
                lines("Area with enough signal", "Base stations", "Share of the outdoor area (%)",
                      [("Chosen by this study", count, pad(share)), ("Picked at random, on average", count, rnd.mean(0)),
                       (f"Signal {fmt(p['margin_db'])} dB weaker", count, pad(share_w)), ("Target", count, [p["target_share"]] * len(count), "dash")], ylim=[0, 100]),
                bars("What each base station covers alone", "Share of the outdoor area (%)", [str(i + 1) for i in range(len(use))], [("Alone", alone)])],
        tables=[table("The base stations, the most useful first", ["Number", "x (m)", "y (m)", "Height (m)", "Covers alone (%)", "Together with those before (%)"],
                      [[str(i + 1), *(round(float(v), 1) for v in q[i]), alone[i], share[i]] for i in range(len(use))])],
        notes=[f"No smaller number is enough: every set of {n - 1} of the {len(spots)} places was tried." if n and n > 1 and proved else ""],
        assumptions=["The map is " + (f"{p['map']}" if p["map"] else "a made-up city of 30 blocks, each 80 m wide, with streets of 20 m. Put your own map file in the setup") +
                     f". {scene.n_buildings} buildings, all with the materials of the file or concrete.",
                     f"The ray tracer follows up to {p['reflections']} reflections and the bending around one edge. Trees, cars and people are not on the map.",
                     "Signal strength is SS-RSRP: the received power of one subcarrier at an antenna without gain, 1.5 m above the ground.",
                     f"A base station on a roof stands at the corner nearest the middle of the map, {fmt(p['mast_m'])} m above the roof.",
                     "Right below a base station the signal can be weaker than further away: the narrow beam of a sector antenna passes over it." if p["sectors"] == 3 else ""],
        limits=["Enough signal is not yet enough speed: that depends on how many people share a cell. The studies users and spacing look at that.",
                "Rent, power, cables and permits decide too. Take out places you cannot get by editing the map or the settings, and run it again.",
                "Ray tracing on a map without trees and street furniture is usually several dB off in single streets. That is why the answer comes with a second look."],
        data=dict(sites=q, n_sites=n, share=share[n - 1] if n else everywhere, n_random=n_rnd, n_weaker=n_w, proved=proved, candidates=spots))
