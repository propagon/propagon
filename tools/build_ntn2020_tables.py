"""Build the satellite parameter tables propagon/data/scenarios/Jaeckel2020_NTN_*.json.

Source: S. Jaeckel, L. Raschkowski, L. Thiele, "A 5G-NR Satellite Extension for
the QuaDRiGa Channel Model", arXiv:2010.01002, Tables III (large-scale
parameters) and IV (inter-parameter correlations).

Usage: pdftotext -layout 2010.01002.pdf ntn.txt
       python tools/build_ntn2020_tables.py ntn.txt
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "scenarios"
ENVS = ["DenseUrban", "Urban", "Suburban", "Rural"]
NUM = r"N/A|-?\d+(?:\.\d+)?"
# Table III rows in printed order -> parameter key
ROWS = [
    ("No. clusters", "NumClusters"), ("PL ", "PL_B"), ("PL dist", "PL_A"), ("PL freq", "PL_C"),
    ("PL elevation", "PL_D"), ("Shadow Fading", "SF_sigma"), ("SF freq", "SF_delta"),
    ("SF elev", "SF_beta"), ("SF decorr", "SF_lambda"),
    ("KF ", "KF_mu"), ("KF freq", "KF_gamma"), ("KF elevation", "KF_alpha"), ("KF STD ", "KF_sigma"),
    ("KF STD freq", "KF_delta"), ("KF STD elev", "KF_beta"), ("KF decorr", "KF_lambda"),
    ("DS ", "DS_mu"), ("DS freq", "DS_gamma"), ("DS elevation", "DS_alpha"), ("DS STD", "DS_sigma"),
    ("Delay Factor", "r_DS"), ("Clst. DS ", "PerClusterDS"), ("Clst. DS freq", "PerClusterDS_gamma"),
    ("DS decorr", "DS_lambda"),
    ("ASA ", "AS_A_mu"), ("ASA freq", "AS_A_gamma"), ("ASA elevation", "AS_A_alpha"),
    ("ASA STD", "AS_A_sigma"), ("Cluster ASA", "PerClusterAS_A"), ("ASA decorr", "AS_A_lambda"),
    ("ESA ", "ES_A_mu"), ("ESA freq", "ES_A_gamma"), ("ESA elevation", "ES_A_alpha"),
    ("ESA STD", "ES_A_sigma"), ("Cluster ESA", "PerClusterES_A"), ("ESA decorr", "ES_A_lambda"),
    ("ASD ", "AS_D_mu"), ("ASD dist", "AS_D_epsilon"), ("ASD freq", "AS_D_gamma"),
    ("ASD elevation", "AS_D_alpha"), ("ASD STD", "AS_D_sigma"), ("ASD decorr", "AS_D_lambda"),
    ("ESD ", "ES_D_mu"), ("ESD dist", "ES_D_epsilon"), ("ESD freq", "ES_D_gamma"),
    ("ESD elevation", "ES_D_alpha"), ("ESD STD", "ES_D_sigma"), ("ESD decorr", "ES_D_lambda"),
    ("XPR ", "XPR_mu"), ("XPR elevation", "XPR_alpha"), ("XPR STD ", "XPR_sigma"),
    ("XPR STD el", "XPR_beta"), ("XPR decorr", "XPR_lambda"),
]
ORDER = ["ds", "kf", "sf", "asD", "asA", "esD", "esA"]


def num(s):
    return None if s == "N/A" else float(s)


def main(src):
    lines = [l.replace("−", "-").replace("–", "-") for l in Path(src).read_text().splitlines()]
    i0 = next(i for i, l in enumerate(lines) if l.strip().startswith("No. clusters"))
    tab = {(e, s): {} for e in ENVS for s in ("LOS", "NLOS")}
    it = iter(lines[i0:])
    for label, key in ROWS:
        for l in it:
            if l.strip().startswith(label.strip()) and len(re.findall(NUM, l)) >= 12:
                break
        else:
            raise AssertionError(label)
        vals = [num(v) for v in re.findall(r"(?<![\w.])(?:" + NUM + r")(?![\w.])", l)][-12:]
        for k, (col, v) in enumerate(zip(tab, vals)):
            tab[col][key] = v
    # Table IV: per LSP row four environments; upper right = LOS, lower left = NLOS
    i1 = next(i for i, l in enumerate(lines) if "NTER -PARAMETER C ORRELATION" in l)
    rows = []
    for l in lines[i1:i1 + 60]:
        m = re.search(r"(?:Dense Urban|Dense Urb\.|Urban|Suburban|Rural)\s+((?:(?:N/A|-?\d(?:\.\d)?)\s*){7})", l[:75] + " ")
        if m:
            rows.append([num(v) for v in re.findall(NUM, m.group(1))])
    assert len(rows) == 28, len(rows)
    for i in range(7):
        for e, env in enumerate(ENVS):
            r = rows[4 * i + e]
            assert len(r) == 7 and r[i] == 1, (i, env, r)
            for j in range(7):
                if j == i or r[j] is None:
                    continue
                a, b = sorted((i, j))
                tab[(env, "LOS" if j > i else "NLOS")][f"{ORDER[a]}_{ORDER[b]}"] = r[j]
    for (env, state), t in tab.items():
        t = {k: v for k, v in t.items() if v is not None}
        t.update(ShortName=f"NTN_{env}_{state}", PL_model="satellite", PL_usePLa=1, PerClusterDS_min=0.0,
                 PerClusterAS_D=0.0, PerClusterES_D=0.0, NumSubPaths=20)
        name = f"Jaeckel2020_NTN_{env}_{state}"
        (OUT / f"{name}.json").write_text(json.dumps({
            "name": name, "source": "Jaeckel, Raschkowski, Thiele, arXiv:2010.01002, Tables III and IV",
            "notes": "fitted to simulated Walker constellations at 550, 2000 and 20200 km with the TR "
                     "38.811 NLOS path loss; the paper gives no per-cluster departure spreads "
                     "(set to 0: a satellite sees the whole scattering area in one direction). PL_usePLa adds the gaseous absorption of the slant path "
                     "(TR 38.811 eq. 6.6-8), which the paper leaves out",
            "parameters": t}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
