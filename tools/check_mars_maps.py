"""Which public height map of Mars gives the right loss of a radio link? Writes docs/mars-maps.json.

    python tools/check_mars_maps.py [--only ares jezero]        # about 9 minutes on 4 cores

At twelve places with a 1 m map (HiRISE) the loss from a mast of 10 m to 1.5 m above the
ground is computed for 1,600 squares of 100 m within 2 km, with the 1 m map read every
5 m as the truth. Then the same with that map read every 20 m, with the mean of eight 20 m
maps (``source="mars-20m"``) and with a single one (CTX), both as they are and after
:func:`propagon.planets.locate_on_map` has put them in the place of the 1 m map, and with
both global maps. Losses are compared up to 60 dB below free space."""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import picture_maps as pm
from propagon import planets as pp

FILE = Path(__file__).resolve().parents[1] / "docs" / "mars-maps.json"
HIRISE, CTX = ("https://astrogeo-ard.s3.us-west-2.amazonaws.com/mars/mro/" + q for q in ("hirise/controlled/dtm/", "ctx/controlled/usgs_v2/"))
# latitude and longitude on the 1 m map, its name, and of the 20 m maps that cover the place the one that fits the laser altimeter best
PLACES = {
    "jezero": (18.4447, 77.4508, "ESP_045994_1985_ESP_046060_1985/DTEEC_045994_1985_046060_1985_U01.tif",
              "K23_062451_1988_XN_18N282W__V19_087428_1988_XN_18N282W"),
    "elysium": (4.502, 135.623, "ESP_037262_1845_ESP_036761_1845/DTEEC_037262_1845_036761_1845_U01.tif",
               "F11_040124_1844_XN_04N224W__F11_040203_1845_XN_04N224W"),
    "utopia": (25.07, 109.93, "ESP_069665_2055_ESP_069731_2055/DTEEC_069665_2055_069731_2055_A01.tif",
              "N21_070377_2051_XN_25N250W__U18_077788_2040_XN_24N250W"),
    "gusev": (-14.57, 175.48, "PSP_001513_1655_PSP_001777_1650/DTEEC_001513_1655_001777_1650_U01.tif",
             "P20_008818_1653_XI_14S184W__J01_045318_1653_XN_14S184W"),
    "meridiani": (-2.02, 354.52, "ESP_021747_1780_ESP_022380_1780/DTEEC_021747_1780_022380_1780_U01.tif",
                 "B11_013954_1780_XN_02S005W__G01_018701_1776_XN_02S005W"),
    "chryse": (22.27, 312.05, "PSP_001521_2025_PSP_001719_2025/DTEEC_001521_2025_001719_2025_U01.tif",
              "U03_072321_2025_XN_22N047W__U04_072387_2025_XN_22N047W"),
    "ares": (19.0746, 326.7433, "PSP_002391_1995_PSP_001890_1995/DTEEC_002391_1995_001890_1995_A01.tif",
            "P02_001890_1993_XI_19N033W__P03_002391_1993_XI_19N033W"),
    "phoenix": (68.22, 234.25, "PSP_008591_2485_PSP_008644_2485/DTEPC_008591_2485_008644_2485_U01.tif",
               None),
    "melas": (-11.133, 284.904, "PSP_007522_1685_ESP_025666_1685/DTEEC_007522_1685_025666_1685_A01.tif",
             "D15_033169_1693_XI_10S075W__K02_054043_1686_XN_11S075W"),
    "olympus": (17.28, 226.675, "PSP_005533_1975_PSP_005388_1975/DTEEC_005533_1975_005388_1975_A01.tif",
               "K08_056498_1984_XN_18N133W__K10_057197_1995_XN_19N133W"),
    "oxia": (18.199, 335.476, "PSP_009880_1985_PSP_009735_1985/DTEEC_009880_1985_009735_1985_L01.tif",
            "K23_062402_1983_XN_18N024W__N20_070171_1984_XN_18N024W"),
    "mawrth": (24.039, 341.171, "PSP_006676_2045_PSP_007612_2045/DTEEC_006676_2045_007612_2045_U01.tif",
              "B17_016262_2036_XN_23N018W__G21_026534_2043_XN_24N019W"),
}
HALF, CELL, MAST, PHONE, MOST = 2000.0, 100.0, 10.0, 1.5, 60.0


def loss(ground, fc):
    """Loss below free space in dB, and which squares see the mast."""
    g = np.arange(-HALF + CELL / 2, HALF, CELL)
    scene = pg.Scene()
    ground.add_to(scene, mesh=False)
    m = pg.RayTracer(scene, terrain_waves=dict(average=CELL)).coverage((0, 0, float(ground.height(0, 0)) + MAST), g, g, PHONE, fc)
    free = -20 * np.log10(4 * np.pi * np.hypot(np.hypot(*np.meshgrid(g, g)), MAST) * fc / 299792458.0)
    return np.minimum(free - np.where(np.isfinite(m["gain_db"]), m["gain_db"], -999.0), MOST), m["los"]


def one(name):
    start, (lat, lon, hirise, ctx) = time.time(), PLACES[name]
    warnings.simplefilter("ignore", RuntimeWarning)                              # maps with false hills are named here on purpose
    hirise, ctx = HIRISE + hirise, ctx and CTX + ctx + "/" + ctx + "-DEM-geoid-adj.tif"
    there = ctx and pp.locate_on_map("mars", lat, lon, ctx, reference=hirise, reach=2000.0)
    # the 1 m map of Ares Vallis is off itself; the global maps are read where the hills of the picture maps say
    world = (lat, lon) if name != "ares" else tuple(pp.locate_on_map("mars", lat, lon, "mars-200m", reference=hirise)[:2])
    maps = {"1 m map, every 5 m": (hirise, 5.0, lat, lon), "1 m map, every 20 m": (hirise, 20.0, lat, lon)}
    if ctx:
        mean = pm.average_maps("mars", *world, 2 * HALF + 1000)
        moved = pp.locate_on_map("mars", lat, lon, mean, reference=hirise, reach=2000.0)
        maps.update({"mean of 20 m maps, put in its place": (mean, 20.0, *moved[:2]), "mean of 20 m maps, as it is": (mean, 20.0, *world),
                     "20 m map, put in its place": (ctx, 20.0, *there[:2]), "20 m map, as it is": (ctx, 20.0, lat, lon)})
    maps.update({"global 200 m map": ("mars-200m", 200.0, *world), "global 463 m map": ("mars-463m", 463.0, *world)})
    grounds = {k: pp.fetch_heights("mars", la, lo, 2 * HALF + 8 * step, spacing=step, source=source) for k, (source, step, la, lo) in maps.items()}
    q = np.arange(-HALF, HALF + 1, 20.0)
    X, Y = (v.ravel() for v in np.meshgrid(q, q))
    plane, truth, rows = np.c_[X, Y, np.ones(len(X))], None, {}
    for k, ground in grounds.items():
        z, now = ground.height(X, Y), {fc: loss(ground, fc) for fc in (450e6, 2.4e9)}
        truth = truth or (z, now)
        d = z - truth[0]
        d = d - plane @ np.linalg.lstsq(plane, d, rcond=None)[0]
        rows[k] = dict(height_rms_m=round(float(d.std()), 1), in_view=round(float(now[2.4e9][1].mean()), 2))
        for fc, (db, _) in now.items():
            e = db - truth[1][fc][0]
            rows[k][f"{fc / 1e9:g} GHz"] = dict(rms_db=round(float(np.sqrt(np.mean(e ** 2))), 1), mean_db=round(float(e.mean()), 1))
    z = truth[0] - plane @ np.linalg.lstsq(plane, truth[0], rcond=None)[0]
    lies, mean_lies = (q and dict(east_m=round(q.east), north_m=round(q.north), match=round(q.match, 2), other=round(q.other, 2)) for q in (there, ctx and moved))
    mean = ctx and dict(maps=[m.name for m in mean.maps], noise_m=round(mean.noise, 2), lies=mean_lies)
    return name, dict(lat=lat, lon=lon, hirise=hirise, ctx=ctx, hills_rms_m=round(float(z.std()), 1), ctx_lies=lies, mean=mean,
                      left_out=bool(pp._wrong("mars-200m", *world)), maps=rows, seconds=round(time.time() - start))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="*")
    a = a.parse_args()
    out = json.loads(FILE.read_text())["places"] if a.only and FILE.exists() else {}
    with Pool(4) as pool:
        for name, r in pool.imap_unordered(one, a.only or list(PLACES)):
            out[name] = r
            print(f"{name}: hills {r['hills_rms_m']} m, 20 m map {r['ctx_lies']}, 200 m map left out {r['left_out']}, {r['seconds']} s")
            for k, m in r["maps"].items():
                print(f"   {k:36s} heights {m['height_rms_m']:6.1f} m | 450 MHz {m['0.45 GHz']['rms_db']:5.1f} dB | 2.4 GHz {m['2.4 GHz']['rms_db']:5.1f} dB", flush=True)
    out = {k: out[k] for k in PLACES if k in out}
    for r in out.values():                                                       # what the functions of planets.py choose by themselves
        r["maps"]["global map, chosen by itself"] = r["maps"]["global 463 m map" if r["left_out"] else "global 200 m map"]
    both = [r["maps"] for r in out.values() if r["ctx"]]                         # places where all maps exist
    middle = {k: {f: round(float(np.median([m[k][f]["rms_db"] for m in both])), 1) for f in ("0.45 GHz", "2.4 GHz")} for k in both[0]}
    print(json.dumps(middle, indent=1))
    FILE.write_text(json.dumps(dict(about=" ".join(__doc__.split("\n\n")[2].replace(":func:", "").split()), median_rms_db=middle, places=out), indent=1) + "\n")
