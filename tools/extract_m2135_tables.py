"""Extract the IMT-Advanced channel-model tables into propagon/data/m2135_tables.json.

Source: Report ITU-R M.2135-1 (12/2009), Annex 1, Table A1-7 (channel model
parameters) and Table A1-4 (scaling constant C).
https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-M.2135-1-2009-PDF-E.pdf

Usage: pdftotext -layout R-REP-M.2135-1-2009-PDF-E.pdf m2135.txt
       python tools/extract_m2135_tables.py m2135.txt
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "m2135_tables.json"
COLS = ["InH-LOS", "InH-NLOS", "UMi-LOS", "UMi-NLOS", "UMi-O2I", "SMa-LOS", "SMa-NLOS",
        "UMa-LOS", "UMa-NLOS", "RMa-LOS", "RMa-NLOS"]
N = len(COLS)


def values(text):
    text = text.replace("–", "-").replace("−", "-")
    tok = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])|N/A", text)
    return [None if t == "N/A" else float(t) for t in tok]


def main(src):
    lines = Path(src).read_text().splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.strip() == "TABLE A1-7")
    i1 = next(i for i, l in enumerate(lines) if "1.3.2.2" in l and i > i0)
    # full numeric rows of the table in the order they are printed
    rows = []
    for l in lines[i0:i1]:
        v = values(re.sub(r"log10\(\w+\)", " ", l))
        if len(v) >= N:
            rows.append((l, v[-N:]))
    order = [("mu", "DS"), ("sigma", "DS"), ("mu", "ASD"), ("sigma", "ASD"), ("mu", "ASA"),
             ("sigma", "ASA"), ("sigma", "SF"), ("mu", "K"), ("sigma", "K"),
             ("corr", "ASD-DS"), ("corr", "ASA-DS"), ("corr", "ASA-SF"), ("corr", "ASD-SF"),
             ("corr", "DS-SF"), ("corr", "ASD-ASA"), ("corr", "ASD-K"), ("corr", "ASA-K"),
             ("corr", "DS-K"), ("corr", "SF-K"), ("r_tau",), ("xpr",), ("n_clusters",), ("n_rays",),
             ("c_asd",), ("c_asa",), ("zeta",), ("corr_dist", "DS"), ("corr_dist", "ASD"),
             ("corr_dist", "ASA"), ("corr_dist", "SF"), ("corr_dist", "K")]
    label = {("mu", "DS"): "DS", ("corr", "ASD-DS"): "ASD vs DS", ("corr", "SF-K"): "SF vs K",
             ("r_tau",): "scaling parameter", ("xpr",): "XPR", ("n_clusters",): "Number of clusters",
             ("c_asa",): "Cluster ASA", ("zeta",): "shadowing"}
    assert len(rows) == len(order), (len(rows), len(order), [r[0] for r in rows])
    tab = {c: {"mu": {}, "sigma": {}, "corr": {}, "corr_dist": {}} for c in COLS}
    for path, (text, vals) in zip(order, rows):
        assert label.get(path, "") in text, (path, text)
        for c, v in zip(COLS, vals):
            if len(path) == 1:
                tab[c][path[0]] = v
            else:
                tab[c][path[0]][path[1]] = v
    # Table A1-4: C for the wrapped-Gaussian azimuths and for InH (Laplacian)
    i4 = next(i for i, l in enumerate(lines) if l.strip() == "TABLE A1-4")
    n = values(next(l for l in lines[i4:] if l.strip().startswith("No.")))
    c = values(next(l for l in lines[i4:] if re.match(r"\s*C\s+0\.779", l)))
    assert len(n) == len(c) == 13, (n, c)
    inh = {15: 1.434, 19: 1.501}
    c_g, c_l = {}, {}
    for k, v in zip(n, c):
        (c_l if inh.get(int(k)) == v else c_g)[int(k)] = v
    assert len(c_l) == 2
    OUT.write_text(json.dumps({
        "source": "Report ITU-R M.2135-1 (12/2009), Annex 1, Tables A1-7 and A1-4",
        "c_phi": c_g, "c_phi_inh": c_l, "states": tab}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
