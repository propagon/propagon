"""Extract the measured Dresden and Berlin urban macro parameters for
propagon/data/measured_uma_tables.json.

Source: S. Jaeckel, "Quasi-deterministic channel modeling and experimental validation in
cooperative and massive MIMO deployment topologies", Ph.D. thesis, TU Ilmenau, 2017
(urn:nbn:de:gbv:ilm1-2017000330), Tables 4.2 and 4.3 (PDF pages 104 and 105).

Usage: python tools/extract_measured_uma_tables.py thesis.pdf      (needs pdfplumber)
"""
import json
import re
import sys
from pathlib import Path

import pdfplumber

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "measured_uma_tables.json"
COL = {"Dresden-LOS": 2, "Berlin-LOS": 3, "Dresden-NLOS": 6, "Berlin-NLOS": 7}
LSP = ("DS", "K", "SF", "ASD", "ASA", "ZSD", "ZSA")
GROUP = {"No. Clusters": "n_clusters", "Path Gain": "pg", "SF (dB)": "SF", "Delay Spread": "DS",
         "Delay factor": "r_tau", "K-factor": "K", "ASD": "ASD", "ESD": "ZSD", "ASA": "ASA",
         "ESA": "ZSA", "XPR": "XPR"}
CLUSTER = {"ASD": "c_asd", "ZSD": "c_zsd", "ASA": "c_asa", "ZSA": "c_zsa"}


def num(c):          # numbers carry footnote letters
    return float(re.match(r"-?[\d.]+", c).group())


with pdfplumber.open(sys.argv[1]) as pdf:
    t42 = [r for t in pdf.pages[103].extract_tables() for r in t]
    t43 = [r for t in pdf.pages[104].extract_tables() for r in t]

states = {s: dict(mu={}, sigma={}, corr={}, corr_dist={}) for s in COL}
group = None
for label, kind, *cells in t42:
    group = next((v for k, v in GROUP.items() if label.startswith(k)), group)
    for s, i in COL.items():
        d, v = states[s], num(cells[i])
        if group in ("n_clusters", "r_tau"):
            d[group] = v
        elif group == "pg":                       # gain = -A lg(d / km) - B
            d["pl_" + kind.lower()] = v
        elif label.startswith("per cluster"):
            d[CLUSTER[group]] = v
        elif label.startswith("decorr"):
            d["corr_dist"][group] = v
        elif not label.startswith(("(ns)", "(°)")):   # those rows repeat the linear median
            d["mu" if kind == "µ" else "sigma"][group] = v
# Table 4.3: four rows per parameter (3GPP, [23], Dresden, Berlin); above the diagonal LOS
for city, k in (("Dresden", 2), ("Berlin", 3)):
    m = [[num(c) for c in t43[4 * i + k]] for i in range(7)]
    for i in range(7):
        assert m[i][i] == 1
        for j in range(i + 1, 7):
            states[city + "-LOS"]["corr"][f"{LSP[i]}-{LSP[j]}"] = m[i][j]
            states[city + "-NLOS"]["corr"][f"{LSP[i]}-{LSP[j]}"] = m[j][i]
for s in states.values():
    assert len(s["mu"]) == 7 and len(s["sigma"]) == 8 and len(s["corr_dist"]) == 7
OUT.write_text(json.dumps({"source": "S. Jaeckel, Ph.D. thesis, TU Ilmenau, 2017, Tables 4.2 and 4.3",
                           "states": states}, indent=1) + "\n")
print("wrote", OUT)
