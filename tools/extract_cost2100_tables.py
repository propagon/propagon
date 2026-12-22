"""Extract published COST 2100 parameter sets.

    curl -o a.pdf https://arxiv.org/pdf/1905.04931
    curl -o b.pdf https://cordis.europa.eu/docs/projects/cnect/6/619086/080/deliverables/001-D12Ares20152866415.pdf
    pdftotext -layout a.pdf; pdftotext -layout b.pdf
    python tools/extract_cost2100_tables.py a.txt b.txt propagon/data/cost2100_tables.json

Table II of Flordelis et al. (arXiv:1905.04931) has a rooftop array outdoors without
line of sight and an indoor compact array with it, both at 2.6 GHz; Table 7.1 of
MAMMOET deliverable D1.2 has an outdoor compact array with and without line of sight."""
import json
import re
import sys

# printed order: key and the unit line that carries the two values
ROWS_A = ["L_BS", "mu_BS", "sigma_BS", "mu_RMPC", "sigma_RMPC", "N_C", "R_C", "T_C", "N_MPC", "k_tau", "tau_B",
          "sigma_S", "m_tau", "S_tau", "m_psiBS", "S_psiBS", "m_thetaBS", "S_thetaBS", "m_psiMS", "S_psiMS",
          "m_thetaMS", "S_thetaMS", "rho_S_tau", "rho_S_psiBS", "rho_S_thetaBS", "rho_tau_psiBS", "rho_tau_thetaBS",
          "rho_psiBS_thetaBS", "R_L", "T_L", "mu_K", "sigma_K", "mu_XPR", "sigma_XPR"]
ROWS_B = ROWS_A[5:28] + ROWS_A[28:] + ["sigma_g"]
# footnote marks that pdftotext glues to the numbers of the indoor column of table II
FOOTNOTES_A = {"N_MPC": "2", "R_L": "3", "T_L": "3", "mu_XPR": "4", "sigma_XPR": "4"}
TOKEN = r"(-?\d+(?:\.\d+)?|-)"


def rows(text, start, stop, keys):
    body = text[text.index(start):]
    body = body[:body.index(stop)]
    out = []
    for line in body.splitlines():
        m = re.search(rf"\s{TOKEN}\s+{TOKEN}\s*$", line)
        if m:
            out.append(list(m.groups()))
        elif "×(LBS" in line:                           # 2.9 x (L_BS + L)
            out.append(re.search(rf"{TOKEN}×.*\s{TOKEN}\s*$", line).groups())
    if len(out) != len(keys):
        raise ValueError(f"{len(out)} rows, expected {len(keys)}: {out}")
    return dict(zip(keys, out))


def value(s):
    return None if s == "-" else float(s)


def main(a, b, dst):
    ta = rows(open(a, encoding="utf-8").read(), "PARAMETRIZATION OF THE COST 2100", "Reused from [1]", ROWS_A)
    tb = rows(open(b, encoding="utf-8").read(), "Table 7.1: Parameters of the outdoor", "Parameter values adopted from the 300", ROWS_B)
    for k, mark in FOOTNOTES_A.items():
        o, i = ta[k]
        if not i.endswith(mark):
            raise ValueError(f"no footnote {mark} at {k}: {i}")
        ta[k] = (o, i[:-1])
    src_a, src_b = "arXiv:1905.04931 Table II", "MAMMOET D1.2 Table 7.1"
    sets = {
        "outdoor-large-array-nlos": dict(source=src_a, **{k: value(v[0]) for k, v in ta.items()}),
        "indoor-los": dict(source=src_a, **{k: value(v[1]) for k, v in ta.items()}),
        "outdoor-los": dict(source=src_b, **{k: value(v[0]) for k, v in tb.items()}),
        "outdoor-nlos": dict(source=src_b, **{k: value(v[1]) for k, v in tb.items()}),
    }
    big = sets["outdoor-large-array-nlos"]              # clusters per metre of (L_BS + L)
    big["birth_rate"], big["N_C"] = big["N_C"], None
    json.dump(sets, open(dst, "w"), indent=1)
    print(len(sets), "sets written")


if __name__ == "__main__":
    main(*sys.argv[1:4])
