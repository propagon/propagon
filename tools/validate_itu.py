#!/usr/bin/env python3
"""Check propagon.itu against the validation files of ITU-R Study Group 3.

The files are downloaded from itu.int and are not redistributed with Propagon.

    python tools/validate_itu.py [--dir CACHE]
"""
import argparse
import csv
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon.itu.p528 import p528  # noqa: E402
from propagon.itu.path_profile import PathProfile  # noqa: E402
from propagon.itu.terrestrial import field_strength_dbuvm, p452, p1812  # noqa: E402

BASE = "https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/"
FILES = {
    "p1812": BASE + "Software%20Products/P_1812_8.zip",
    "p452": BASE + "Validation%20Example/Validation%20examples%20for%20Recommendation%20ITU-R%20P.452-18"
                   "%20-%20Ver%2018.0.zip",
    "p528": "https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.528-5-202109-I%21%21ZIP-E.zip",
}


def archive(name, cache):
    path = Path(cache) / f"{name}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FILES[name], timeout=120) as r:
            path.write_bytes(r.read())
    return zipfile.ZipFile(path)


def rows(z, name):
    return list(csv.reader(io.StringIO(z.read(name).decode("latin-1"))))


def centre_latitude(lon1, lat1, lon2, lat2, d_km):
    """Latitude [deg] of the point ``d_km / 2`` from the transmitter towards the
    receiver (some files give coordinates that do not match the path length)."""
    a, b, dl = np.radians([lat1, lat2, lon2 - lon1])
    bearing = np.arctan2(np.sin(dl) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(dl))
    c = d_km / 2 / 6371.0
    return float(np.degrees(np.arcsin(np.sin(a) * np.cos(c) + np.cos(a) * np.sin(c) * np.cos(bearing))))


def summary(name, diffs):
    a = np.abs(diffs)
    out = dict(cases=len(a), median_db=float(np.median(a)), p95_db=float(np.percentile(a, 95)), max_db=float(a.max()))
    print(f"{name}: {out['cases']} cases, |difference| median {out['median_db']:.2g} dB, "
          f"95 % {out['p95_db']:.2g} dB, largest {out['max_db']:.2g} dB")
    return out


def check_p1812(cache, verbose):
    z = archive("p1812", cache)
    zone = {"1": 2, "3": 1, "4": 0}
    profiles, diffs = {}, []
    for name in sorted(n for n in z.namelist() if "validation_results/" in n and n[-6] == "_"):
        stem = Path(name).stem.rsplit("_", 1)[0]
        if stem not in profiles:
            r = rows(z, f"validation_profiles/{stem}.csv")
            i = next(k for k, v in enumerate(r) if v and v[0].startswith("Number of Points"))
            pts = r[i + 1:i + 1 + int(float(r[i][1]))]
            col = np.array([[float(v[0]), float(v[1]), float(v[3] or 0)] for v in pts])
            profiles[stem] = PathProfile(col[:, 0], col[:, 1], col[:, 2], [zone[v[4].strip()] for v in pts])
        v = {}
        for row in rows(z, name):
            if len(row) > 3 and row[3]:
                v.setdefault(row[0].strip(), row[3])
        g = lambda k: float(v[k])  # noqa: E731
        res = p1812(profiles[stem], g("f (GHz)") * 1e9, g("htg (m)"), g("hrg (m)"), g("p (%)"), g("pL (%)"),
                    "H" if g("pol") == 1 else "V", g("DN"), g("N0"), centre_latitude(g("lam_t (deg)"), g("phi_t (deg)"), g("lam_r (deg)"), g("phi_r (deg)"),
                                    profiles[stem].length),
                    sigma_loc=g("sigmaL (dB)"), coast=(g("dct (km)"), g("dcr (km)")))
        diffs.append(res.loss - g("Lb (dB)"))
        e = field_strength_dbuvm(res.loss, g("f (GHz)") * 1e9)
        assert abs(e - g("Ep (dBuV/m)")) < 0.01 + abs(diffs[-1])
        if verbose:
            print(f"  {name:70s} {diffs[-1]:+.5f}")
    return summary("P.1812-8", diffs)


def check_p452(cache, verbose):
    z = archive("p452", cache)
    zone = {"A1": 1, "A2": 0, "B": 2}
    profiles, diffs = {}, []
    for name in sorted(n for n in z.namelist() if "/results/" in n and n.endswith(".csv")):
        r = rows(z, name)
        head = [h.strip() for h in r[0]]
        worst = []
        for row in r[1:]:
            if len(row) < 40:
                continue
            v = dict(zip(head, row))
            # one result file names another profile than the one it was computed for
            pf = Path(name).name.replace("test_result", "test_profile")
            if pf not in profiles:
                pts = [q for q in rows(z, name.split("/results/")[0] + "/profiles/" + pf)[1:] if len(q) >= 5]
                profiles[pf] = PathProfile([float(q[0]) for q in pts], [float(q[1]) for q in pts],
                                           [float(q[2]) for q in pts], [zone[q[3].strip()] for q in pts])
            g = lambda k: float(v[k])  # noqa: E731
            res = p452(profiles[pf], g("f (GHz)") * 1e9, g("htg (m)"), g("hrg (m)"), g("p (%)"),
                       "H" if g("pol (1-h/2-v)") == 1 else "V", g("Gt (dBi)"), g("Gr (dBi)"), g("DN"), g("N0"),
                       centre_latitude(g("phit_e (deg)"), g("phit_n (deg)"), g("phir_e (deg)"), g("phir_n (deg)"),
                                       profiles[pf].length), g("press (hPa)"), g("temp (deg C)") + 273.15,
                       coast=(g("dct (km)"), g("dcr (km)")))
            worst.append(res.loss - g("Lb"))
        diffs += worst
        if verbose:
            print(f"  {Path(name).name:60s} {len(worst):4d}  {np.max(np.abs(worst)):.5f}")
    return summary("P.452-18", diffs)


def check_p528(cache, verbose):
    """Every 37th kilometre of the 50 tables (values printed with 0.1 dB)."""
    z = archive("p528", cache)
    diffs, near = [], []
    for name in sorted(n for n in z.namelist() if n.endswith("_P528.csv")):
        m = re.search(r"([\d,]+) MHz - Lb\(([\d.]+)\)", name)
        f, t = float(m[1].replace(",", "")) * 1e6, float(m[2]) * 100
        r = rows(z, name)
        sel = r[4 + 10:4 + 1001:37]
        d = [float(v[0]) for v in sel]
        worst = 0.0
        for k in range(2, len(r[1])):
            res = p528(d, float(r[2][k]), float(r[1][k]), f, t)
            e = res.loss - np.array([float(v[k]) for v in sel])
            edge = np.abs(np.array(d) / res.horizon_km - 1) < 0.15
            diffs += list(e[~edge])
            near += list(e[edge])
            worst = max(worst, np.abs(e).max())
        if verbose:
            print(f"  {Path(name).name:50s} {worst:.2f}")
    out = summary("P.528-5 (more than 15 % away from the radio horizon)", diffs)
    out["near_horizon"] = summary("P.528-5 (within 15 % of the radio horizon)", near)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="itu-validation", help="folder for the downloaded files")
    ap.add_argument("--json", help="write the summary here")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    out = {"P.1812-8": check_p1812(a.dir, a.verbose), "P.452-18": check_p452(a.dir, a.verbose),
           "P.528-5": check_p528(a.dir, a.verbose)}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
