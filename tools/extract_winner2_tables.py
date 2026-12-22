"""Extract the WINNER II generic-model tables into propagon/data/winner2_tables.json.

Source: P. Kyosti et al., "WINNER II Channel Models", IST-4-027756 WINNER II,
Deliverable D1.1.2 V1.2, Table 4-5 (parameters for generic models) and Table
4-6 (elevation-related parameters). Public copy (2 MB PDF):
https://cept.org/files/2375/winner2%20-%20final%20report.pdf

Usage: pdftotext -layout winner2.pdf winner2.txt
       python tools/extract_winner2_tables.py winner2.txt
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "winner2_tables.json"
COLS = ["A1-LOS", "A1-NLOS", "I2O", "B1-LOS", "B1-NLOS", "B3-LOS", "B3-NLOS", "C1-LOS", "C1-NLOS",
        "C2-LOS", "C2-NLOS", "D1-LOS", "D1-NLOS", "D2a-LOS"]
LSP = {"Delay spread": "DS", "AoD spread": "ASD", "AoA spread": "ASA", "K-factor": "K", "XPR": "XPR"}
CORR = {"ASD vs DS": "ASD-DS", "ASA vs DS": "ASA-DS", "ASA vs SF": "ASA-SF", "ASD vs SF": "ASD-SF",
        "DS vs SF": "DS-SF", "ASD vs ASA": "ASD-ASA", "ASD vs Κ": "ASD-K", "ASA vs Κ": "ASA-K",
        "DS vs Κ": "DS-K", "SF vs Κ": "SF-K"}
SINGLE = {"Delay scaling parameter": "r_tau", "Number of clusters": "n_clusters",
          "Number of rays per cluster": "n_rays", "Cluster ASD": "c_asd", "Cluster ASA": "c_asa",
          "Per cluster shadowing std": "zeta"}


def values(text, n):
    """The last ``n`` table cells of a row (numbers, N/A or ``a/b`` pairs)."""
    text = re.sub(r"[∆∇#+]", " ", text)
    tok = re.findall(r"-?\d+(?:\.\d+)?/-?\d+(?:\.\d+)?|-?\d+(?:\.\d+)?|N/A", text)
    assert len(tok) >= n, (text, tok)
    out = []
    for t in tok[-n:]:
        if t == "N/A":
            out.append(None)
        elif "/" in t:
            out.append([float(x) for x in t.split("/")])
        else:
            out.append(float(t))
    return out


def main(src):
    lines = Path(src).read_text().splitlines()
    i0 = next(i for i, l in enumerate(lines) if "Table 4-5 Table of parameters" in l)
    i1 = next(i for i, l in enumerate(lines) if "Table 4-6 Table of elevation" in l)
    t5, t6 = lines[i0 + 1:i1], lines[i1:i1 + 40]
    tab = {c: {"mu": {}, "sigma": {}, "corr": {}, "corr_dist": {}} for c in COLS}

    def put(vals, *path):
        for c, v in zip(COLS, vals):
            d = tab[c]
            for p in path[:-1]:
                d = d[p]
            d[path[-1]] = v

    # mu / sigma rows: the parameter name stands on the lines around each pair
    pairs = []
    for i, l in enumerate(t5):
        m = re.match(r"^(.*?)\s+(µ|σ)\s+(\S.*)$", l)
        if m:
            pairs.append((m.group(2), m.group(3), l))
    order = ["DS", "DS", "ASD", "ASD", "ASA", "ASA", "SF", "K", "K", "XPR", "XPR"]
    assert [p[0] for p in pairs] == list("µσµσµσσµσµσ"), [p[0] for p in pairs]
    for name, (sym, text, _) in zip(order, pairs):
        if name == "DS":        # the I2O cells (value/value) are printed on other lines
            v = values(text, 13)
            v.insert(2, [-7.39, -6.62] if sym == "µ" else [0.36, 0.32])
        else:
            v = values(text, 14)
        put(v, "mu" if sym == "µ" else "sigma", name)
    body = "\n".join(t5)
    for frag in ("-7.39/", "-6.62", "0.36/", "0.32"):
        assert frag in body, frag       # the DS pairs above, checked against the text
    for l in t5:
        for k, name in CORR.items():
            m = re.search(re.escape(k) + r"\s+(\S.*)$", l)
            if m:
                put(values(m.group(1), 14), "corr", name)
        for k, name in SINGLE.items():
            if l.strip().startswith(k):
                blank = name == "r_tau"      # no value for B1 NLOS (uniform delays)
                v = values(l.split(k, 1)[1], 13 if blank else 14)
                if blank:
                    v.insert(4, None)
                put(v, name)
        m = re.match(r"^\s*(?:Correlation|distance \[m\])?\s*(DS|ASD|ASA|SF|Κ)\s+(-?\d.*)$", l)
        if m:
            put(values(m.group(2), 14), "corr_dist", "K" if m.group(1) == "Κ" else m.group(1))
    # Table 4-6, columns A1 LOS, A1 NLOS, A2/B4/C4
    el = []
    for l in t6:
        m = re.search(r"\s(µ|σ)\s+(-?\d.*)$", l)
        if m:
            el.append((m.group(1), values(m.group(2), 3)))
        m = re.search(r"(ES[AD] vs (?:DS|SF|ESA))\s+(\S.*)$", l)
        if m:
            for c, v in zip(COLS, values(m.group(2), 3)):
                k = m.group(1).replace(" vs ", "-").replace("ESD", "ZSD").replace("ESA", "ZSA")
                tab[c]["corr"][k] = v
        m = re.match(r"\s*Cluster (ESD|ESA)\s+(\d.*)$", l)
        if m:
            for c, v in zip(COLS, values(m.group(2), 3)):
                tab[c]["c_z" + m.group(1)[1:].lower()] = v
    assert [e[0] for e in el] == list("µσµσ"), el
    for name, (mu, sg) in (("ZSD", (el[0], el[1])), ("ZSA", (el[2], el[3]))):
        for c, a, b in zip(COLS, mu[1], sg[1]):
            tab[c]["mu"][name], tab[c]["sigma"][name] = a, b
    for c, d in tab.items():
        assert len(d["corr"]) >= 10 and len(d["corr_dist"]) == 5 and "zeta" in d, (c, d)
    out = {"source": "WINNER II D1.1.2 V1.2 (2008), Tables 4-5 and 4-6",
           "notes": "Column I2O (A2/B4/C4): ASD, ZSD belong to the indoor terminal and ASA, ZSA to "
                    "the outdoor one; pairs are [A2 or B4, C4] for DS and [A2, B4/C4] for the "
                    "correlation distances. B1-NLOS delays are uniform up to 800 ns.",
           "states": tab}
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
