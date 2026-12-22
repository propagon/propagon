"""Extract the mmMAGIC channel model table for propagon/data/mmmagic_tables.json.

Source: H2020-ICT-671650-mmMAGIC deliverable D2.2, "Measurement Results and Final
mmMAGIC Channel Models", 12 May 2017, Table 4.2 (PDF pages 101-102). The report is on
the EU research portal: cordis.europa.eu/project/id/671650/results, deliverable
"Measurement results and final channel models for preferred suitable frequency ranges".

Usage: python tools/extract_mmmagic_tables.py D2.2.pdf      (needs pdfplumber)

A value is a number or [a, b], meaning a log10(1 + fc) + b with fc in GHz.
"""
import json
import re
import sys
from pathlib import Path

import pdfplumber

COLS = ("UMi-LOS", "UMi-NLOS", "Indoor-LOS", "Indoor-NLOS", "O2I")
OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "mmmagic_tables.json"


def clean(c):
    c = (c or "").replace("\n", " ")
    c = re.sub(r"[–−]", "-", c)
    return re.sub(r"[\uf000-\uf0ff]", lambda m: {"\uf06d": "mu", "\uf073": "sigma", "\uf04b": "K",
                                                "\uf07a": "zeta"}.get(m.group(), " "), c).strip()


def value(c):
    if c == "N/A":
        return None
    if "log" not in c:
        return float(c)
    a = float(re.match(r"(-?[\d.]+) log", c).group(1))
    # the subscripts "10" and "c" land inside the cell text; the constant follows its sign
    t = re.sub(r"\(1\+ *(10 )?f\)", " ", c.split("log", 1)[1])
    t = re.sub(r"\b10 c\b|\b10 (?=[-+])|\bc\b", " ", t)
    sign, num = re.fullmatch(r"\s*([-+])\s*([\d.]+)\s*", t).groups()
    return [a, float(sign + num)]


rows, group = [], ""
with pdfplumber.open(sys.argv[1]) as pdf:
    for page in (100, 101):
        for table in pdf.pages[page].extract_tables():
            for r in table:
                r = [clean(x) if x is not None else None for x in r]
                if r[0]:
                    group = r[0]
                rows.append((group, r[1] or "", r[2:]))

states = {c: dict(mu={}, sigma={}, corr={}, corr_dist={}) for c in COLS}
SCALAR = {"Delay scaling": "r_tau", "Number of clusters": "n_clusters", "Number of rays": "n_rays",
          "Cluster DS": "c_ds_ns", "Cluster ASD": "c_asd", "Cluster ASA": "c_asa",
          "Cluster ZSA": "c_zsa", "Per cluster": "zeta"}
for group, key, cells in rows:
    if len(cells) != 5 or cells[0] in ("", None) or cells[0] in ("UMi Outdoor", "LOS"):
        continue
    if group.startswith("Path loss"):
        for c, cell in zip(COLS[:4], cells):
            t = cell.split("with")[-1].split("=", 1)[1]
            t = re.sub(r"[UIMindLOSN'_-]*OS(?= )", "", t)
            m = re.search(r"([\d.]+) log \(d \) 10 3D \+ ([\d.]+) \+ ([\d.]+) log", t)
            states[c]["pl"] = [float(x) for x in m.groups()]       # A lg d + B + C lg fc
        continue
    if group.startswith(("Cluster ZSD", "O2I")):
        continue
    vals = [value(c) for c in cells]
    for c, v in zip(COLS, vals):
        s = states[c]
        scalar = next((n for k, n in SCALAR.items() if group.startswith(k)), None)
        if scalar:
            s[scalar] = v
        elif group.startswith("Cross"):
            s["corr"]["-".join(re.split(r"\s*vs\s*", key))] = v
        elif group.startswith("Correlation distance"):
            s["corr_dist"][key] = v
        else:
            stat, name = key.split()[0], key.split()[-1].replace("lg", "")
            s[stat][name] = v

for c, s in states.items():
    assert len(s["corr"]) == 21 and len(s["corr_dist"]) == 7 and len(s["sigma"]) == 8, c
OUT.write_text(json.dumps({"source": "mmMAGIC D2.2 (12 May 2017), Table 4.2", "states": states},
                          indent=1) + "\n")
print("wrote", OUT)
