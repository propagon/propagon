"""Extract TR 38.901 Table 7.6.3.1-2 (correlation distances for spatial consistency)
and Table 7.6.9-1 (absolute time of arrival) from the 3GPP Word file.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/38901-j50.zip
Usage:  python tools/extract_38901_sc_tables.py 38901-j50.docx propagon/data/tr38901_sc.json
"""
import json
import sys

import docx

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def text(el):
    return "".join(e.text or "" for e in el.iter() if e.tag in (W + "t", M + "t")).strip()


def table_after(doc, caption):
    body = list(doc.element.body)
    for i, el in enumerate(body):
        if el.tag == W + "p" and text(el).replace("‑", "-").startswith(caption):
            for el2 in body[i + 1:]:
                if el2.tag == W + "tbl":
                    return [[text(tc) for tc in tr.iter(W + "tc")] for tr in el2.iter(W + "tr")]
    raise KeyError(caption)


def num(s):
    return float(s.replace("−", "-"))


def main(src, dst):
    doc = docx.Document(src)
    t = table_after(doc, "Table 7.6.3.1-2")
    scen = [s for s in t[0][1:] if s]                     # RMa UMi UMa SMa Indoor InF
    states = t[1][1:]
    vals = [num(v) for v in t[2][1:]]
    ssf, k = {}, 0
    for s in scen:
        if s in ("Indoor", "InF"):
            ssf[s] = {"LOS": vals[k], "NLOS": vals[k]}
            k += 1
        else:
            ssf[s] = dict(zip(("LOS", "NLOS", "O2I"), vals[k:k + 3]))
            k += 3
    assert k == len(vals), (k, vals, states)
    a = table_after(doc, "Table 7.6.9-1")
    names = a[0][1:]
    mu = [num(v) for v in a[1][2:]]
    sd = [num(v) for v in a[2][-len(names):]]
    lam = [num(v) for v in a[3][-len(names):]]
    atoa = {}
    for n, m, s, l in zip(names, mu, sd, lam):
        for part in n.replace(" ", "").split(","):
            atoa[part] = {"mu_lg": m, "sigma_lg": s, "corr_dist": l}
    out = {"source": "3GPP TR 38.901 V19.5.0 (38901-j50), Tables 7.6.3.1-2 and 7.6.9-1",
           "ssf_corr_dist": ssf, "atoa": atoa}
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
