"""Extract the NTN channel-model tables from the official TR 38.811 Word file.

Writes propagon/data/tr38811_tables.json, the data behind propagon.ntn:

* Table 6.6.1-1 LOS probability
* Tables 6.6.2-1..3 shadow fading and clutter loss
* Table 6.6.3-1 building entry loss coefficients (ITU-R P.2109)
* Table 6.6.6.2.1-1 tropospheric scintillation (99 %, 20 GHz)
* Tables 6.7.2-1aa/1ab angular scaling factors
* Tables 6.7.2-1a..8b fast-fading parameters (4 environments x LOS/NLOS x S/Ka)
* Tables 6.9.1-1..4 NTN-CDL and 6.9.2-1..4 NTN-TDL

Every number comes from the spec's table cells; nothing is typed by hand.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.811/38811-f40.zip
Usage: python tools/extract_38811_tables.py 38811-f40.docx propagon/data/tr38811_tables.json
"""
import json
import re
import sys

import docx

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
ELEV = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def text(el):
    return "".join(t.text for t in el.iter() if t.tag in (W + "t", M + "t") and t.text)


def cell(tc):
    return " / ".join(p for p in (text(p) for p in tc.iter(W + "p")) if p.strip())


def table_after(body, caption):
    for i, el in enumerate(body):
        if el.tag == W + "p" and text(el).strip().startswith(caption):
            for nxt in body[i + 1:]:
                if nxt.tag == W + "tbl":
                    return [[cell(tc) for tc in tr.findall(W + "tc")] for tr in nxt.iter(W + "tr")]
    raise KeyError(caption)


def num(s):
    s = s.strip().replace("−", "-").replace("%", "").replace("dB", "").strip()
    if s in ("N/A", "", "-"):
        return None
    return float(s)


def los_probability(body):
    rows = table_after(body, "Table 6.6.1-1")
    out = {"dense_urban": [], "urban": [], "suburban_rural": []}
    for r in rows[1:]:
        out["dense_urban"].append(num(r[1]) / 100)
        out["urban"].append(num(r[2]) / 100)
        out["suburban_rural"].append(num(r[3]) / 100)
    return out


def sf_cl(body, caption):
    rows = [r for r in table_after(body, caption) if r[0].endswith("°")]
    vals = [[num(c) for c in r[1:]] for r in rows]
    col = lambda j: [v[j] for v in vals]  # noqa: E731
    return {"S": {"sigma_sf_los": col(0), "sigma_sf_nlos": col(1), "cl_nlos": col(2)},
            "Ka": {"sigma_sf_los": col(3), "sigma_sf_nlos": col(4), "cl_nlos": col(5)}}


LSP_ROWS = {"Delay spread": "DS", "AOD spread": "ASD", "AOA spread": "ASA",
            "ZOA spread": "ZSA", "ZOD spread": "ZSD", "K-factor": "K", "XPR": "XPR"}
SINGLE = {"Delay scaling parameter": "r_tau", "Number of clusters": "N",
          "Number of rays": "M", "Cluster DS": "c_DS", "Cluster ASD": "c_ASD",
          "Cluster ASA": "c_ASA", "Cluster ZSA": "c_ZSA", "Per cluster shadowing": "zeta"}
CORR_DIST = ["DS", "ASD", "ASA", "SF", "K", "ZSA", "ZSD"]


def fast_fading(body, caption):
    rows = table_after(body, caption)
    out = {}
    current = None
    n_corr_dist = 0
    for r in rows[2:]:
        label = r[0]
        vals = r[-9:]
        if len(r) < 10:
            continue
        lsp = next((k for p, k in LSP_ROWS.items() if label.startswith(p)), None)
        single = next((k for p, k in SINGLE.items() if label.startswith(p)), None)
        if lsp:
            current = lsp
            out[f"mu_{lsp}"] = [num(v) for v in vals]
        elif single:
            current = None
            out[single] = [num(v) for v in vals]
        elif label.startswith("Cross-Correlations") or (label == "" and " vs " in r[1]):
            current = None
            a, b = (s.strip() for s in r[1].split(" vs "))
            b = b or "K"  # the K symbol is an embedded object in the Word file
            out[f"corr_{a}_{b}"] = [num(v) for v in vals]
        elif label.startswith("Correlation distance") or (label == "" and n_corr_dist):
            key = CORR_DIST[n_corr_dist]
            assert r[1].strip() in (key, ""), (caption, r[1], key)
            out[f"cd_{key}"] = [num(v) for v in vals]
            n_corr_dist += 1
            if n_corr_dist == len(CORR_DIST):
                n_corr_dist = 0
        elif label == "" and current:
            out[f"sigma_{current}"] = [num(v) for v in vals]
            current = None
    return out


ENVS = [("dense_urban", "Dense Urban"), ("urban", "Urban"), ("suburban", "Suburban"),
        ("rural", "Rural")]


def all_fast_fading(body):
    out = {}
    for i, (key, _) in enumerate(ENVS):
        for j, state in enumerate(("LOS", "NLOS")):
            num_ = 2 * i + j + 1
            for band, suffix in (("S", "a"), ("Ka", "b")):
                out.setdefault(key, {}).setdefault(state, {})[band] = fast_fading(
                    body, f"Table 6.7.2-{num_}{suffix}:")
    return out


def scaling(body, caption):
    rows = table_after(body, caption)
    return {int(n): float(v) for n, v in zip(rows[0][1:], rows[1][1:])}


def cdl(body, caption):
    rows = table_after(body, caption)
    head = rows[0]
    clusters = []
    i = 1
    while not rows[i][0].startswith("Per-Cluster"):
        r = rows[i]
        has_pas = "Cluster PAS" in head
        off = 2 if has_pas else 1
        clusters.append(dict(
            cluster=int(r[0]) if r[0] else clusters[-1]["cluster"],
            pas=(r[1] if has_pas else "Laplacian"),
            delay=num(r[off]), power_db=num(r[off + 1]), aod=num(r[off + 2]),
            aoa=num(r[off + 3]), zod=num(r[off + 4]), zoa=num(r[off + 5])))
        i += 1
    vals = [num(v) for v in rows[i + 2][1:]]
    return dict(clusters=clusters, c_asd=vals[0], c_asa=vals[1], c_zsd=vals[2],
                c_zsa=vals[3], xpr_db=vals[4])


def tdl(body, caption):
    rows = table_after(body, caption)
    taps = []
    k1 = None
    for r in rows[1:]:
        if len(r) == 1 or r[0].startswith("NOTE"):
            m = re.search(r"K1 = ([\d.]+) dB", r[0])
            k1 = float(m.group(1)) if m else None
            continue
        taps.append(dict(tap=int(r[0]) if r[0] else taps[-1]["tap"], delay=num(r[1]),
                         power_db=num(r[2]), fading=r[3]))
    return dict(taps=taps, k1_db=k1)


def main(src, dst):
    body = list(docx.Document(src).element.body)
    bel = table_after(body, "Table 6.6.3-1")
    tropo = table_after(body, "Table 6.6.6.2.1-1")
    data = dict(
        source="3GPP TR 38.811 V15.4.0 (2020-09), 38811-f40.docx",
        elevations_deg=ELEV,
        los_probability=los_probability(body),
        sf_cl=dict(dense_urban=sf_cl(body, "Table 6.6.2-1"), urban=sf_cl(body, "Table 6.6.2-2"),
                   suburban_rural=sf_cl(body, "Table 6.6.2-3")),
        bel={r[0].lower().replace("-", "_"): dict(zip("rstuvwxyz", (num(v) for v in r[1:])))
             for r in bel[2:]},
        tropospheric_scintillation_db=[num(r[1]) for r in tropo[1:]],
        c_phi=scaling(body, "Table 6.7.2-1aa"),
        c_theta=scaling(body, "Table 6.7.2-1ab"),
        fast_fading=all_fast_fading(body),
        cdl={k: cdl(body, f"Table 6.9.1-{i}") for i, k in enumerate("ABCD", start=1)},
        tdl={k: tdl(body, f"Table 6.9.2-{i}.") for i, k in enumerate("ABCD", start=1)},
    )
    with open(dst, "w") as fh:
        json.dump(data, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
