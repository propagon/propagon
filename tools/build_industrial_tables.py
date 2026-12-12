"""Build the measured industrial-hall parameter tables
(propagon/data/scenarios/Jaeckel2019_Industrial_{LOS,NLOS}.json).

Source: S. Jaeckel, N. Turay, L. Raschkowski, L. Thiele, R. Vuohtoniemi,
M. Sonkki, V. Hovinen, F. Burkhardt, P. Karunakaran, T. Heyn, "Industrial
indoor measurements from 2-6 GHz for the 3GPP-NR and QuaDRiGa channel
model", IEEE VTC2019-Fall, arXiv:1906.12145. The "Combined" columns of
Table II (large-scale parameters) and Table III (inter-parameter
correlations, upper right = LOS, lower left = NLOS) are used.

The paper gives no cluster-level parameters; those (number of clusters,
cluster angle spreads, cluster DS, per-cluster shadowing) are taken from
TR 38.901 InF (Table 7.5-6 part 3) via propagon.scenarios.InF. The LOS
probability of the bundled family is the TR 38.901 InF-SL law (the paper
gives none). The paper's path loss uses the 2-D distance; Propagon's
``logdist`` model uses the 3-D distance (equal for TX and RX at the same
height, as in the measurement).

Usage: pdftotext -layout 1906.12145.pdf ind.txt
       python tools/build_industrial_tables.py ind.txt
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon.scenarios import InF

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "scenarios"
NUM = r"[−-]?\d+(?:\.\d+)?|N/A"

# Table II row label -> parameter key
ROWS = [
    ("PL dist. dep.", "PL_A"), ("PL freq. dep.", "PL_C"), ("PL ", "PL_B"),
    ("Shadow Fading", "SF_sigma"), ("SF decorr. dist.", "SF_lambda"), ("SF freq. dep.", "SF_delta"),
    ("DS STD freq. dep.", "DS_delta"), ("DS STD", "DS_sigma"), ("DS decorr. dist.", "DS_lambda"),
    ("DS freq. dep.", "DS_gamma"), ("DS height dep.", "DS_zeta"), ("DS ", "DS_mu"),
    ("Delay Factor", "r_DS"),
    ("KF STD freq. dep.", "KF_delta"), ("KF STD", "KF_sigma"), ("KF decorr. dist.", "KF_lambda"),
    ("KF freq. dep.", "KF_gamma"), ("KF height dep.", "KF_zeta"), ("KF ", "KF_mu"),
    ("ASA STD freq. dep.", "AS_A_delta"), ("ASA STD", "AS_A_sigma"),
    ("ASA decorr. dist.", "AS_A_lambda"), ("ASA freq. dep.", "AS_A_gamma"), ("ASA ", "AS_A_mu"),
    ("ASD STD", "AS_D_sigma"), ("ASD decorr. dist.", "AS_D_lambda"),
    ("ASD height dep.", "AS_D_zeta"), ("ASD ", "AS_D_mu"),
    ("ESA STD freq. dep.", "ES_A_delta"), ("ESA STD dist. dep.", "ES_A_kappa"),
    ("ESA STD", "ES_A_sigma"), ("ESA decorr. dist.", "ES_A_lambda"),
    ("ESA freq. dep.", "ES_A_gamma"), ("ESA dist. dep.", "ES_A_epsilon"), ("ESA ", "ES_A_mu"),
    ("ESD STD freq. dep.", "ES_D_delta"), ("ESD STD dist. dep.", "ES_D_kappa"),
    ("ESD STD", "ES_D_sigma"), ("ESD decorr. dist.", "ES_D_lambda"),
    ("ESD freq. dep.", "ES_D_gamma"), ("ESD dist. dep.", "ES_D_epsilon"),
    ("ESD height dep.", "ES_D_zeta"), ("ESD ", "ES_D_mu"),
    ("XPR STD", "XPR_sigma"), ("XPR decorr. dist.", "XPR_lambda"), ("XPR height dep.", "XPR_zeta"),
    ("XPR ", "XPR_mu"),
]
ORDER = ["ds", "kf", "sf", "asD", "asA", "esD", "esA", "xpr"]


def num(s):
    return None if s == "N/A" else float(s.replace("−", "-"))


def main(src):
    lines = Path(src).read_text().splitlines()
    i0 = next(i for i, l in enumerate(lines)
              if l.replace(" ", "").startswith("INDUSTRIALLARGE-SCALE"))
    los, nlos = {}, {}
    for line in lines[i0:i0 + 80]:
        left = line.strip()      # Table II spans the full page width
        for label, key in ROWS:
            if left.startswith(label):
                vals = re.findall(NUM, left[len(label):])
                vals = [v for v in vals if v]
                if len(vals) >= 10:
                    vals = vals[-10:]
                    los.setdefault(key, num(vals[6]))
                    nlos.setdefault(key, num(vals[7]))
                break
    missing = {k for _, k in ROWS} - set(los)
    assert not missing, missing
    # Table III, "Combined" rows
    comb = [l for l in lines if re.match(r"^\s*(?:[A-Z]\s+)?Combined\s", l)]
    rows = []
    for l in comb[:8]:
        tok = re.findall(NUM, l.split("Combined", 1)[1][:60])
        rows.append([num(t) for t in tok[:8]])
    assert len(rows) == 8 and all(len(r) == 8 for r in rows), rows
    for i in range(8):
        for j in range(i + 1, 8):
            los[f"{ORDER[i]}_{ORDER[j]}"] = rows[i][j]     # upper right: LOS
            nlos[f"{ORDER[i]}_{ORDER[j]}"] = rows[j][i]    # lower left: NLOS
    for state, tab in (("LOS", los), ("NLOS", nlos)):
        p = InF("SL").params(state, 3.5, 20.0, 1.5, 2.0)
        tab.update(ShortName=f"Industrial_{state}", PL_model="logdist", fc_min_lsp=None,
                   NumClusters=p.n_clusters, NumSubPaths=20,
                   PerClusterDS=p.c_ds * 1e9, PerClusterAS_D=p.c_asd, PerClusterAS_A=p.c_asa,
                   PerClusterES_A=p.c_zsa, LNS_ksi=p.zeta)
        tab = {k: v for k, v in tab.items() if v is not None}
        out = {"name": f"Jaeckel2019_Industrial_{state}",
               "source": "Jaeckel et al., IEEE VTC2019-Fall, arXiv:1906.12145, Tables II and III "
                         "(Combined); cluster parameters from 3GPP TR 38.901 InF",
               "notes": "measured at 2.37 and 5.4 GHz in factory halls, TX 2-8 m, RX 2 m; "
                        "valid 2-6 GHz; the NLOS K-factor row (a LOS-like first path) is kept "
                        "for reference but Propagon's NLOS links have no K-factor",
               "parameters": tab}
        (OUT / f"Jaeckel2019_Industrial_{state}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
