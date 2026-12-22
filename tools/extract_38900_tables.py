"""Extract the indoor-office tables of TR 38.900 V14 into propagon/data/tr38900_inh.json.

The original 38.901 calibration campaign (R1-165974/R1-165975, RAN1#85, May 2016) was run
with the parameters that TR 38.900 V14.0.0 then published. Its indoor-office column differs from
every version of TR 38.901, so the reference curves can only be met with these values.

Sources:

* https://www.3gpp.org/ftp/Specs/archive/38_series/38.900/38900-e00.zip, converted to .docx
  (``soffice --headless --convert-to docx 38900-e00.doc``): Table 7.5-6 Part-2 and Table 7.5-10;
* https://www.etsi.org/deliver/etsi_tr/138900_138999/138900/14.02.00_60/tr_138900v140200p.pdf,
  converted with ``pdftotext -layout``: the two rows of Table 7.5-6 whose cells are equation
  images in the Word file (cluster ASA and cluster ZSA).

Every value is stored as ``[a, b]`` for ``a * log10(1 + fc) + b`` (fc in GHz).

Usage: python tools/extract_38900_tables.py 38900-e00.docx tr_138900v140200p.txt out.json
"""
import json
import re
import sys
from pathlib import Path

import docx

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
NUM = r"[-+]?\d+(?:\.\d+)?"
STATES = ("LOS", "NLOS")


def text(el):
    return "".join(t.text for t in el.iter() if t.tag in (W + "t", M + "t") and t.text)


def table(doc, caption):
    body = list(doc.element.body)
    for i, el in enumerate(body):
        if el.tag == W + "p" and text(el).strip().startswith(caption):
            tbl = next(n for n in body[i + 1:] if n.tag == W + "tbl")
            return [[text(c).strip() for c in r.findall(W + "tc")] for r in tbl.iter(W + "tr")]
    raise KeyError(caption)


def value(cell):
    """``"-0.19 log10(1+fc)+1.86"`` -> ``[-0.19, 1.86]``; ``"0.84"`` -> ``[0.0, 0.84]``."""
    s = cell.replace("\u2013", "-").replace("\u2212", "-").replace(" ", "").replace("*", "")
    if s in ("N/A", ""):
        return None
    m = re.fullmatch(rf"({NUM})log10\(1\+fc\)({NUM})?", s)
    if m:
        return [float(m[1]), float(m[2] or 0)]
    return [0.0, float(re.fullmatch(NUM, s)[0])]


def main(word, pdf_text, dst):
    doc = docx.Document(word)
    rows = table(doc, "Table 7.5-6 Part-2")
    zsd = table(doc, "Table 7.5-10")
    out = {s: dict(mu={}, sigma={}, corr={}, corr_dist={}) for s in STATES}

    def put(group, key, row):
        for s, c in zip(STATES, row[-2:]):
            out[s][group][key] = value(c)

    for k, (label, name) in enumerate((("Delay spread", "DS"), ("AoD spread", "ASD"),
                                       ("AoA spread", "ASA"), ("ZoA spread", "ZSA"),
                                       ("K-factor", "K"))):
        i = next(j for j, r in enumerate(rows) if r[0].startswith(label))
        put("mu", name, rows[i])
        put("sigma", name, rows[i + 1])
    i = next(j for j, r in enumerate(zsd) if r[0].startswith("ZoD spread"))
    put("mu", "ZSD", zsd[i])
    put("sigma", "ZSD", zsd[i + 1])

    # correlations: "X vs Y"; the K-factor symbol is an image, so its rows end with "vs"
    first = next(j for j, r in enumerate(rows) if r[0].startswith("Cross-Correlations"))
    last = next(j for j, r in enumerate(rows) if r[0].startswith("Delay distribution"))
    for r in rows[first:last]:
        a, b = (x.strip() or "K" for x in re.fullmatch(r"(\w+)\s+vs\s*(\w*)", r[1]).groups())
        put("corr", f"{a}/{b}", r)
    d = next(j for j, r in enumerate(rows) if r[0].startswith("Correlation distance"))
    for r in rows[d:d + 7]:
        put("corr_dist", r[1] or "K", r)
    for label, key in (("Delay scaling", "r_tau"), ("Number of clusters", "n_clusters"),
                       ("Number of rays", "n_rays"), ("Cluster ASD", "c_asd"),
                       ("Per cluster shadowing", "zeta"), ("XPR", "xpr_mu")):
        i = next(j for j, r in enumerate(rows) if r[0].startswith(label))
        row = rows[i] if len(rows[i]) > 2 else rows[i] * 2          # merged cell
        for s, c in zip(STATES, row[-2:]):
            out[s][key] = value(c)
        if key == "xpr_mu":
            for s, c in zip(STATES, rows[i + 1][-2:]):
                out[s]["xpr_sigma"] = value(c)
    lines = Path(pdf_text).read_text(encoding="utf-8", errors="replace").splitlines()
    for label, key in (("Cluster ASA", "c_asa"), ("Cluster ZSA", "c_zsa")):
        cell = [ln for ln in lines if ln.strip().startswith(label) and "log" in ln]
        assert len(cell) == 1, label
        s = cell[0].replace("\u2212", "-").replace(" ", "")
        vals = re.findall(rf"({NUM})log10\(1\+fc\)({NUM})", s[s.index("deg]"):].replace("deg]", ""))
        # the four RMa columns (single digits) run into the first number: keep the signed part
        vals = [(a[a.rindex("-"):], b) for a, b in vals]
        for st, (a, b) in zip(STATES, vals):
            out[st][key] = [float(a), float(b)]
    out["_source"] = "3GPP TR 38.900 V14.0.0 Tables 7.5-6 Part-2 and 7.5-10, Indoor-Office"
    Path(dst).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
