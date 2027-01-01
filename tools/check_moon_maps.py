"""How right is the loss of a radio link with the public height maps of the Moon? Writes docs/moon-maps.json.

    python tools/check_moon_maps.py [--only haworth apollo17]   # about 3 minutes on 4 cores

The same comparison as tools/check_mars_maps.py: loss from a mast of 10 m to 1.5 m above the ground for 1,600 squares of 100 m within 2 km, up to 60 dB below
free space, with the finest map of a place as the truth. Those are the 1 m map of Haworth crater, made from the shading in pictures, the 1.5 m map of
the Apollo 17 valley, made from pairs of pictures, and maps of 5 m from tracks of the laser altimeter around ten places between 84 and 87 degrees
south, where missions may land. Between the tracks those are smoother than the ground."""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from check_mars_maps import HALF, loss
from propagon import planets as pp

FILE = Path(__file__).resolve().parents[1] / "docs" / "moon-maps.json"
LASER = "https://astrogeo-ard.s3.us-west-2.amazonaws.com/moon/lro/lola/barker_south_pole_dems/"
# latitude, longitude, map that is the truth, others to compare with it
PLACES = {**{f"haworth {k}": (*at, "haworth-1m", ("moon-south-5m", "moon-118m")) for k, at in {"a": (-86.84, -21.3), "b": (-86.92, -20.0), "c": (-86.75, -22.3)}.items()},
          "apollo17": (20.191, 30.772, "apollo17-1.5m", ("moon-59m", "moon-118m")),
          **{k: (*at, f"{LASER}{k}/{k}.tif", ("moon-118m",)) for k, at in {
              "DM1": (-84.23, 69.5), "DM2": (-83.95, 58.8), "NPB": (-83.9, 89.5), "NPC": (-84.54, 126.9), "NPD": (-84.8, 8.3), "Site06": (-85.43, 37.3),
              "Site20": (-85.43, 31.8), "Site23": (-85.98, 359.7), "Site42": (-85.83, 243.7), "Haworth": (-86.76, 337.3)}.items()}}


def one(name):
    start, (lat, lon, best, others) = time.time(), PLACES[name]
    warnings.simplefilter("ignore", RuntimeWarning)
    q = np.arange(-HALF, HALF + 1, 20.0)
    X, Y = (v.ravel() for v in np.meshgrid(q, q))
    plane, truth, rows = np.c_[X, Y, np.ones(len(X))], None, {}

    def level(z):
        return z - plane @ np.linalg.lstsq(plane, z, rcond=None)[0]
    for source in (best, *others):
        step = max(pp._spacing(source), 5.0)
        ground = pp.fetch_heights("moon", lat, lon, 2 * HALF + 8 * step, spacing=step, source=source)
        z, now = ground.height(X, Y), {fc: loss(ground, fc)[0] for fc in (450e6, 2.4e9)}
        truth = truth or (z, now)
        if source != best:
            rows[source] = dict(height_rms_m=round(float(level(z - truth[0]).std()), 1), **{
                f"{fc / 1e9:g} GHz": dict(rms_db=round(float(np.sqrt(np.mean((db - truth[1][fc]) ** 2))), 1), mean_db=round(float(np.mean(db - truth[1][fc])), 1))
                for fc, db in now.items()})
    return name, dict(lat=lat, lon=lon, truth=best, hills_rms_m=round(float(level(truth[0]).std()), 1), maps=rows, seconds=round(time.time() - start))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="*")
    a = a.parse_args()
    out = json.loads(FILE.read_text())["places"] if a.only and FILE.exists() else {}
    with Pool(4) as pool:
        for name, r in pool.imap_unordered(one, a.only or list(PLACES)):
            out[name] = r
            print(f"{name}: hills {r['hills_rms_m']} m, {r['seconds']} s, " + ", ".join(
                f"{k}: heights {m['height_rms_m']} m, loss {m['0.45 GHz']['rms_db']} and {m['2.4 GHz']['rms_db']} dB" for k, m in r["maps"].items()), flush=True)
    out = {k: out[k] for k in PLACES if k in out}
    middle = {}
    for group, want in {"1 m map of Haworth crater": "haworth-1m", "1.5 m map of the Apollo 17 valley": "apollo17-1.5m", "5 m maps at 84 to 87 degrees south": LASER}.items():
        rows = [r["maps"] for r in out.values() if r["truth"].startswith(want)]
        if rows:
            middle[group] = {k: {f: round(float(np.median([m[k][f]["rms_db"] for m in rows])), 1) for f in ("0.45 GHz", "2.4 GHz")} for k in rows[0]}
    print(json.dumps(middle, indent=1))
    FILE.write_text(json.dumps(dict(about=" ".join(__doc__.split("\n\n")[2].split()), median_rms_db=middle, places=out), indent=1) + "\n")
