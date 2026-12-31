"""Compares ray traces of Vienna with an open drive test of the 4G and 5G networks there, without and with trees, several bounces and roof waves.

    python tools/check_vienna.py Vienna-full-4G-5G-dataset-v1.0.5.zip --json docs/vienna-measurements.json

The file is "The Vienna 4G/5G Drive-Test Dataset" (W. Wiedner, TU Wien, CC BY 4.0, https://doi.org/10.5281/zenodo.18322065). Needs numba,
pandas, pyarrow and shapely, and fetches the maps. With 3 workers on 4 cores it takes some 40 minutes and 6 GB.

What is compared: the mean level of the pilot signals of a scanner in squares of 10 m, 20 to 500 m from the antenna, against the settings of the
city libraries (``atlas.LIBRARY_TRACER``), the same with ``atlas.TOWN_TRACER`` and the open map of trees, the urban macro path loss of
TR 38.901 with the view of the same scene, and the loss of free space.

How much this can tell: the positions, heights and directions of the antennas are estimates by the authors of the data, not those
of the operators, and nobody says how much power was sent. So for each cell the level (the median), the direction (within 40 degrees) and the
tilt (0 to 12 degrees) are fitted to the measured levels, in the same way for each of the four. What is left is how the level
changes from place to place, and which of the four follows it best. It is no measure of how far off a predicted level is. For that see
``tools/check_city.py``. Nothing in the ray tracer was chosen or changed because of this comparison.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_city import places_on_the_road  # noqa: E402

from propagon.atlas import city  # noqa: E402
from propagon.atlas.heights import LIBRARY_HEIGHTS  # noqa: E402
from propagon.raytrace import RayTracer  # noqa: E402
from propagon.scenarios import get_scenario  # noqa: E402
from propagon.wideband import _Memo  # noqa: E402

BANDS = np.array([810.0, 935.0, 1850.0, 2150.0, 2655.0, 3540.0])                # MHz: each cell is traced at the closest one
MODELS = {"ray tracer": city.LIBRARY_TRACER, "ray tracer with trees, bounces and roof waves": city.TOWN_TRACER}
TURNS, TILTS = (-40, -20, 0, 20, 40), (0, 3, 6, 9, 12)
AT, HALF = ["bx", "by"], 600.0


def measured(file):
    """The mean level of each cell in squares of 10 m around its antenna."""
    z, out = zipfile.ZipFile(file), []

    def read(name):
        return pd.read_parquet(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(name + ".parquet")))))
    for net, cell, site in (("lte", "cell_id", "enb_id"), ("5g", "cell_id_dummy", "gnb_id_dummy")):
        s = read(f"scanner_data_{net}").dropna(subset=[cell])
        if net == "5g":                                                        # the strongest beam of every snapshot
            s = s.sort_values("rsrp_dbm").groupby(["measurement_id", cell], as_index=False).last()
        c = read(f"cell_info_final_{net}").drop_duplicates(cell)[[cell, site, "latitude", "longitude", "height_m", "azimuth_deg"]]
        m = s[[cell, "latitude", "longitude", "rsrp_dbm", "frequency_khz"]].merge(c, on=cell, suffixes=("", "_site")).rename(columns={cell: "cell", site: "site"})
        m["x"] = (m.longitude - m.longitude_site) * 111_320.0 * np.cos(np.radians(m.latitude_site))
        m["y"] = (m.latitude - m.latitude_site) * 111_320.0
        m = m[np.hypot(m.x, m.y).between(20, 500)]
        m = m.assign(bx=np.floor(m.x / 10).astype(int), by=np.floor(m.y / 10).astype(int), site=net + " " + m.site.astype(str))
        g = m.groupby(["site", "cell", *AT]).agg(level=("rsrp_dbm", "mean"), f=("frequency_khz", "first"), lat=("latitude_site", "first"),
                                                 lon=("longitude_site", "first"), h=("height_m", "first"), azimuth=("azimuth_deg", "first")).reset_index()
        out.append(g.merge(m.groupby(["site", *AT])[["x", "y"]].mean().reset_index(), on=["site", *AT]))
    a = pd.concat(out)
    return a.assign(f=a.f / 1e3)


def pattern(u, azimuth, tilt):
    """Gain in dB towards the directions ``u`` of a sector antenna as in TR 38.901, 65 degrees wide and 9 high."""
    off = (90 - np.degrees(np.arctan2(u[..., 1], u[..., 0])) - azimuth + 180) % 360 - 180
    up = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1))) + tilt
    return -np.minimum(np.minimum(12 * (off / 65) ** 2, 25.0) + np.minimum(12 * (up / 9) ** 2, 18.0), 25.0)


def trace_site(job):
    """All cells of a site: a table with a row for every measured value."""
    warnings.filterwarnings("ignore")
    name, b = job
    scene, _ = city.city_scene(b.lat.iloc[0], b.lon.iloc[0], HALF, heights=LIBRARY_HEIGHTS)
    ground = scene.floor(0, 0)
    tx = np.array([0.0, 0.0, ground + b.h.iloc[0]])
    while (i := scene.inside(tx[None])[0]) >= 0:                               # inside a building: 2 m above its roof
        tx[2] = scene.buildings[i].top + 2
    at = b.drop_duplicates(AT)[[*AT, "x", "y"]]
    at = at.sample(min(len(at), 600), random_state=0).sort_values(AT).reset_index(drop=True)
    rx, ok, _ = places_on_the_road(scene, at[["x", "y"]].to_numpy())
    at, rx = at[ok].reset_index(drop=True), rx[ok]
    band = np.abs(b.f.to_numpy()[:, None] - BANDS).argmin(1)
    got = {}
    for model, settings in MODELS.items():
        if settings is city.TOWN_TRACER:
            scene.fetch_tree_map()
        rt = RayTracer(scene, **settings)
        for k in range(0, len(rx), 50):
            rt._memo = _Memo()                                                 # the geometry is kept for all bands
            for j in np.unique(band):
                p = rt.trace(tx, rx[k:k + 50], BANDS[j] * 1e6)
                got.setdefault((model, j), []).append((np.where(p.valid, np.nan_to_num(p.path_gain("V")), 0), np.nan_to_num(p.dod), p.los()))
            rt._memo = None
    v = rx - tx
    d3, d2 = np.linalg.norm(v, axis=1), np.hypot(v[:, 0], v[:, 1])
    where, rows = {q: n for n, q in enumerate(zip(at.bx, at.by))}, []
    for (cell, j), c in b.assign(band=band).groupby(["cell", "band"]):
        i = np.array([where.get(q, -1) for q in zip(c.bx, c.by)])
        c, i = c[i >= 0], i[i >= 0]
        if len(i) < 25:
            continue
        power, seen = {}, np.concatenate([q[2] for q in got["ray tracer", j]])[i]
        for model in MODELS:
            m = max(q[0].shape[1] for q in got[model, j])
            g = np.concatenate([np.pad(q[0], [(0, 0), (0, m - q[0].shape[1])]) for q in got[model, j]])[i]
            u = np.concatenate([np.pad(q[1], [(0, 0), (0, m - q[1].shape[1]), (0, 0)]) for q in got[model, j]])[i]
            power[model] = g, u
        fc, straight = c.f.iloc[0] / 1e3, (v / d3[:, None])[i]
        had = power["ray tracer"][0].sum(1) > 0
        if had.sum() < 25:
            continue
        uma = -np.asarray(get_scenario("UMa").pathloss(d2[i], d3[i], tx[2] - ground, 1.5, fc, seen)[0])
        free = -(32.45 + 20 * np.log10(d3[i] * fc))
        level = {m: (lambda az, tilt, g=g, u=u: 10 * np.log10(np.maximum((g * 10 ** (pattern(u, az, tilt) / 10)).sum(1), 1e-30))) for m, (g, u) in power.items()}
        level["TR 38.901 UMa"] = lambda az, tilt: uma + pattern(straight, az, tilt)
        level["free space"] = lambda az, tilt: free + pattern(straight, az, tilt)
        r = {"site": name, "cell": cell, "f": fc, "in_view": seen, "had": had}
        for m, of in level.items():
            tries = [of(c.azimuth.iloc[0] + turn, tilt) - c.level.to_numpy() for turn in TURNS for tilt in TILTS]
            tries = [e - np.median(e[had]) for e in tries]
            r[m] = min(tries, key=lambda e: np.mean(e[had] ** 2))
        rows.append(pd.DataFrame(r))
    print(name, len(rx), "places", len(rows), "cells", flush=True)
    return pd.concat(rows) if rows else None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("file"), a.add_argument("--json"), a.add_argument("--workers", type=int, default=3)
    a.add_argument("--sites", type=int, help="only this many sites, drawn at random")
    a = a.parse_args()
    t = measured(a.file)
    jobs = [(k, v) for k, v in t[t.azimuth.notna()].groupby("site") if len(v) >= 30]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))[:a.sites]]
    with multiprocessing.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        e = pd.concat([r for r in pool.imap_unordered(trace_site, jobs, chunksize=1) if r is not None])
    names = [*MODELS, "TR 38.901 UMa", "free space"]
    e, none = e[e.had], int((~e.had).sum())

    def errors(q):
        return {"n": len(q)} | {m: {"mean_db": round(float(q[m].mean()), 1), "rms_db": round(float(np.sqrt((q[m] ** 2).mean())), 1)} for m in names}
    out = {"measurements": "The Vienna 4G/5G Drive-Test Dataset, https://doi.org/10.5281/zenodo.18322065 (CC BY 4.0)",
           "fitted for each cell and model": "level, direction (within 40 degrees) and tilt (0 to 12 degrees)",
           "sites": int(e.site.nunique()), "cells": int(e.cell.nunique()), "values_left_out_because_the_ray_tracer_had_no_path": none,
           "errors": {"all": errors(e), "in view": errors(e[e.in_view]), "blocked": errors(e[~e.in_view])}}
    out["errors"] |= {f"{f:.1f} GHz": errors(q) for f, q in e.groupby(e.f.round(1))}
    of_site = e.groupby("site")[names].agg(lambda q: float(np.sqrt((q ** 2).mean())))
    old, new = list(MODELS)
    out["share_of_sites_where_the_additions_help"] = round(float((of_site[new] < of_site[old]).mean()), 2)
    out["share_of_sites_where_they_beat_UMa"] = round(float((of_site[new] < of_site["TR 38.901 UMa"]).mean()), 2)
    s, n = (e[names] ** 2).groupby(e.site).sum(), e.groupby("site").size().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
    rms = np.sqrt(s.to_numpy()[pick].sum(1) / n[pick].sum(1)[:, None])
    out["gain_in_rms_db_95_percent_interval_over_sites"] = {f"over {m}": np.percentile(rms[:, names.index(m)] - rms[:, 1], [2.5, 97.5]).round(1).tolist() for m in names if m != new}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
