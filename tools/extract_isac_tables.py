"""Build propagon/data/tr38901_isac_tables.json from TR 38.901 V19.5.0 (38901-j50.docx).

Extracts the ISAC tables of Clause 7.9 and the absolute-delay table of
Clause 7.6.9:

* Tables 7.9.2.1-1 .. 7.9.2.1-7 (RCS of sensing targets, models 1 and 2)
* Table 7.9.2.2-1 (target XPR)
* Tables 7.9.4.2-1 and 7.9.4.2-2 Part-1 (monostatic background reference points)
* Table 7.6.9-1 (absolute time of arrival)

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/38901-j50.zip

Usage: python -I tools/extract_isac_tables.py 38901-j50.docx out.json
"""
import json
import re
import sys

import docx

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def text(el):
    """Visible text of a paragraph/cell including Office-Math runs."""
    return "".join(x.text or "" for x in el.iter() if x.tag in (W + "t", M + "t"))


def tables_by_caption(doc):
    out, prev = {}, None
    for el in doc.element.body.iterchildren():
        if el.tag == W + "p":
            t = text(el).strip()
            if t:
                prev = t
        elif el.tag == W + "tbl" and prev and prev.startswith("Table "):
            key = prev.split(":")[0].replace("Table ", "").strip()
            rows = []
            for tr in el.iter(W + "tr"):
                rows.append([text(tc).strip() for tc in tr.iter(W + "tc")])
            out.setdefault(key, rows)
    return out


def num(s):
    s = s.replace("−", "-").strip()
    return float(s)


def rng(s):
    a, b = re.findall(r"-?\d+(?:\.\d+)?", s)[:2]
    return [float(a), float(b), s.strip()[-1] == "]"]


def rcs_table(rows):
    """Rows: header, header, then one row per scattering-point parameter set."""
    sets, sigma_m, sigma_s = [], None, None
    for r in rows[2:]:
        if len(r) < 9:
            continue
        name = r[0]
        f = r[1:9]
        sets.append(dict(
            name=name,
            phi_center=None if f[0] == "-" else num(f[0]),
            phi_3db=None if f[1] == "-" else num(f[1]),
            theta_center=num(f[2]), theta_3db=num(f[3]),
            g_max=num(f[4]), sigma_max=num(f[5]),
            theta_range=rng(f[6]), phi_range=rng(f[7])))
        if len(r) >= 11 and r[9] and sigma_m is None:
            sigma_m, sigma_s = num(r[9]), num(r[10])
    return dict(sets=sets, sigma_m_dbsm=sigma_m, sigma_s_db=sigma_s)


def background(rows):
    """Columns: name, sub-parameter, then one column per scenario group."""
    hdr = rows[0][2:] if rows[0][0] == "Sensing scenarios" else rows[0][1:]
    hdr = [h for h in rows[0] if h and h != "Sensing scenarios"]
    keys = []
    for h in hdr:
        h = h.replace("\n", " ")
        if h.startswith("UMi"):
            keys.append("UMi")
        elif h.startswith("UMa"):
            keys.append("UMa")
        elif h.startswith("RMa"):
            keys.append("RMa")
        elif "office" in h.lower():
            keys.append("InH")
        elif "factory" in h.lower():
            keys.append("InF")
    out = {k: {} for k in keys}
    for r in rows[1:]:
        vals = r[-len(keys):]
        p = r[-len(keys) - 1]
        p = {"αd": "alpha_d", "βd": "beta_d", "cd": "c_d",
             "αh": "alpha_h", "βh": "beta_h", "ch": "c_h"}.get(p.replace(" ", ""), None)
        if p is None:
            continue
        for k, v in zip(keys, vals):
            out[k][p] = num(v)
    return out


def main(src, dst):
    doc = docx.Document(src)
    tabs = tables_by_caption(doc)
    res = {"_source": "3GPP TR 38.901 V19.5.0 (38901-j50), Clauses 7.6.9 and 7.9"}

    rows = tabs["7.9.2.1-1"]
    res["rcs_model1"] = {}
    for r in rows[1:]:
        key = {"UAV with small size": "uav-small", "Human with RCS model 1": "human"}[r[0]]
        res["rcs_model1"][key] = dict(sigma_m_dbsm=num(r[1]), sigma_s_db=num(r[2]))

    k12 = {"7.9.2.1-2": "uav-large", "7.9.2.1-3": "human-2", "7.9.2.1-4": "vehicle",
           "7.9.2.1-5": "vehicle-5", "7.9.2.1-6": "agv", "7.9.2.1-7": "agv-5"}
    res["rcs_model2"] = {v: rcs_table(tabs[k]) for k, v in k12.items()}

    res["xpr"] = {r[0].strip().lower(): dict(mu=num(r[1]), sigma=num(r[2]))
                  for r in tabs["7.9.2.2-1"][1:]}
    res["background_trp_mono"] = background(tabs["7.9.4.2-1"])
    res["background_ut_mono"] = background(tabs["7.9.4.2-2 Part-1"])

    rows = tabs["7.6.9-1"]
    names = rows[0][1:]
    mu = rows[1][-len(names):]
    sig = rows[2][-len(names):]
    cd = rows[3][-len(names):]
    res["absolute_delay"] = {}
    for n, a, b, c in zip(names, mu, sig, cd):
        for part in n.split(","):
            res["absolute_delay"][part.strip()] = dict(mu_lg=num(a), sigma_lg=num(b), corr_dist=num(c))
    with open(dst, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
