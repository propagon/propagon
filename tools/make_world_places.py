"""Radio maps, skylines and views of the sky for the places of propagon/data/world_places.json.

    python tools/make_world_places.py skylines                 # writes the skylines into the package
    python tools/make_world_places.py maps --out DIR [--only jezero gale]
    python tools/make_world_places.py index --out DIR          # DIR/index.json for the website

``maps`` writes one JSON file per place: heights, and the path gain at 450 MHz and 2.4 GHz from a mast of 10 m to
1.5 m above the ground, both antennas with a gain of 0 dBi, as the mean over the size of a map cell. About half a minute per place.
"""
import argparse
import base64
import json
import math
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import deepspace as ds
from propagon import planets as pp
from propagon.orbit import ecef_to_enu, lunar_relays

FILE = Path(pg.__file__).parent / "data" / "world_places.json"
FINE = {"jezero", "gale", "apollo17"}                                            # maps with a height every 1 to 1.5 m
# A place can have "maps" of its own, the finest first: the address, and latitude and longitude of the place on that map. Parts of the address -> spacing used in m, credit
KINDS = {"/hirise/": (5.0, "NASA/JPL-Caltech/University of Arizona, Mars Reconnaissance Orbiter HiRISE; USGS"),
         "/ctx/": (20.0, "NASA/JPL-Caltech/MSSS, Mars Reconnaissance Orbiter Context Camera; USGS"),
         "/lola/": (10.0, "NASA/GSFC/MIT, Lunar Orbiter Laser Altimeter")}
SIZE, CELLS, MAST = 8000.0, 80, 10.0


def places():
    return json.loads(FILE.read_text())["places"]


def pack(z, low, high, bits=8):
    top = 2 ** bits - 2                                                           # the last value means no data
    q = np.where(np.isfinite(z), np.clip(np.round((z - low) / (high - low) * top), 0, top), top + 1)
    return base64.b64encode(q.astype("<u2" if bits == 16 else "u1").tobytes()).decode()


def skylines():
    """The hills around every place that has no skyline yet; four places at a time."""
    from concurrent.futures import ThreadPoolExecutor
    data = json.loads(FILE.read_text())

    def one(p):
        # not from a map of the Context Camera close by: its noise of some metres looks like hills there
        source = [tuple(q) for q in p["maps"]] + [None] if "maps" in p and "/ctx/" not in p["maps"][0][0] else None
        p["skyline"] = [round(float(v), 1) for v in pp.skyline(p["world"], p["lat"], p["lon"], 2.0, 72, source=source)[1]]
        print(f"{p['id']:12s} {min(p['skyline']):5.1f} to {max(p['skyline']):5.1f} degrees", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, [p for p in data["places"] if "skyline" not in p]))
    rows = ",\n".join(json.dumps(p) for p in data["places"])
    FILE.write_text(f'{{"about": {json.dumps(data["about"])},\n"places": [\n{rows}\n]}}\n')


def maps(out, only):
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("error", RuntimeWarning)                                 # no map with large gaps
    for p in places():
        if only and p["id"] not in only:
            continue
        t, coarse = time.time(), 60.0 if p["world"] == "moon" else 200.0
        tries = [(*next(v for k, v in KINDS.items() if k in q[0]), *q) for q in p.get("maps", ())]
        for step, credit, source, *at in [*tries, *((s, None, None, p["lat"], p["lon"]) for s in (10.0 if p["id"] in FINE else 5.0 if p["lat"] < -87 else coarse, coarse))]:
            try:
                ground = pp.fetch_heights(p["world"], *at, SIZE + 4 * step, spacing=step, source=source)
                break
            except (ValueError, RuntimeWarning):                                   # the fine map ends within these 8 km
                continue
        scene = pg.Scene()
        ground.add_to(scene, mesh=False)
        cell = SIZE / CELLS
        grid = -SIZE / 2 + cell * (np.arange(CELLS) + 0.5)
        X, Y = np.meshgrid(grid, grid)
        z = ground.height(X.ravel(), Y.ravel()).reshape(X.shape)
        e = dict(id=p["id"], size_m=SIZE, cells=CELLS, mast_m=MAST, spacing_m=step,
                 credit=credit or ground.source, height=[float(z.min()), float(z.max())],
                 heights=pack(z, z.min(), z.max(), 16), gain_range=[-190, -50], gain={})
        mast = (0, 0, float(ground.height(0, 0)) + MAST)
        for name, fc in (("450 MHz", 450e6), ("2.4 GHz", 2.4e9)):
            m = pg.RayTracer(scene, terrain_waves=dict(average=cell)).coverage(mast, grid, grid, 1.5, fc)
            g = np.where(np.isfinite(m["gain_db"]), m["gain_db"], -190)
            e["gain"][name] = pack(g, -190, -50)
            e.setdefault("covered", {})[name] = round(float(np.mean(g > -135)), 3)
        e["in_view"] = round(float(m["los"].mean()), 3)
        (out / f"{p['id']}.json").write_text(json.dumps(e))
        print(f"{p['id']:12s} step {step:4.0f} m  in view {e['in_view']:.2f}  covered {e['covered']}  {time.time() - t:4.0f} s", flush=True)


def above(p, az, el):
    line = np.r_[p["skyline"], p["skyline"][0]]
    return el > np.interp(np.asarray(az) % 360, np.arange(73) * 5.0, line)


def index(out):
    start = datetime(2027, 1, 1, tzinfo=timezone.utc)
    rows = []
    for p in places():
        r = {k: p[k] for k in ("id", "world", "name", "lat", "lon", "what", "skyline")}
        e = json.loads((out / f"{p['id']}.json").read_text())
        r.update(in_view=e["in_view"], covered=e["covered"], spacing_m=e["spacing_m"], credit=e["credit"], height=e["height"])
        t = [start + timedelta(hours=7 * i) for i in range(2500)]                  # two years: one year of Mars, 26 months of the Moon
        s = ds.sky(p["world"], p["lat"], p["lon"], t)
        r["earth_visible"] = round(float(above(p, s["azimuth"], s["elevation"]).mean()), 3)
        r["earth_highest"] = round(float(s["elevation"].max()), 1)
        r["sun_visible"] = round(float(above(p, s["sun_azimuth"], s["sun_elevation"]).mean()), 3)
        world = pp._world(p["world"])
        ground = 0.0
        if p["world"] == "mars":
            c, sec = ds.mars_orbiters(), np.arange(0, 20 * 88775.0, 30.0)
            st = ds.mars_orbiters("stationary", longitudes=(p["lon"],))
            q = ecef_to_enu(st.ecef(np.array([0.0])), p["lat"], p["lon"], ground, world.radius)[0, 0]
            r["stationary_elevation"] = round(math.degrees(math.atan2(q[2], math.hypot(q[0], q[1]))), 1)
        else:
            c, sec = lunar_relays(["LCRNS"]), np.arange(0, 30 * 86400.0, 300.0)
        q = np.concatenate([ecef_to_enu(c.ecef(b), p["lat"], p["lon"], ground, world.radius) for b in np.array_split(sec, 20)], axis=1)
        az, el = np.degrees(np.arctan2(q[..., 0], q[..., 1])), np.degrees(np.arctan2(q[..., 2], np.hypot(q[..., 0], q[..., 1])))
        up = above(p, az, el) & (el > 10)
        any_ = up.any(0)
        gaps = np.flatnonzero(np.diff(np.r_[False, ~any_, False].astype(int)))
        r["relay"] = dict(names=list(c.names), share=round(float(any_.mean()), 3), longest_gap_h=round(float((gaps[1::2] - gaps[::2]).max() * (sec[1] - sec[0]) / 3600), 1) if len(gaps) else 0.0)
        rows.append(r)
        print(r["id"], r["earth_visible"], r["sun_visible"], r["relay"], r.get("stationary_elevation"), flush=True)
    (out / "index.json").write_text(json.dumps(dict(start=str(start.date()), places=rows)))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("job", choices=["skylines", "maps", "index"])
    a.add_argument("--out", type=Path)
    a.add_argument("--only", nargs="*")
    a = a.parse_args()
    skylines() if a.job == "skylines" else maps(a.out, a.only) if a.job == "maps" else index(a.out)
