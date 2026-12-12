"""Extract Table 3 (material properties) of Recommendation ITU-R P.2040-4 (09/2025).

Source: https://www.itu.int/rec/R-REC-P.2040-4-202509-I/en (MSW-E.docx).
Usage: python -I tools/extract_p2040_materials.py R-REC-P.2040-4-202509-I!!MSW-E.docx out.json

Reads the two parts of Table 3 cell by cell from the document XML (merged
cells are taken once, superscripts kept) and writes one record per row:
material class, a, b, c, d (eps_r' = a f^b, sigma = c f^d, f in GHz) and the
frequency range in GHz.
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn


def cell_text(tc):
    out = []
    for p in tc.iter(qn("w:p")):
        s = ""
        for r in p.iter(qn("w:r")):
            va = r.find(qn("w:rPr") + "/" + qn("w:vertAlign"))
            t = "".join(x.text or "" for x in r.iter(qn("w:t")))
            if va is not None and va.get(qn("w:val")) == "superscript" and t:
                t = "^" + t
            s += t
        out.append(s)
    return " ".join(out).strip()


def number(s):
    s = s.replace("−", "-").replace(" ", "")
    m = re.fullmatch(r"([0-9.]+)×10\^?(-?)\^?([0-9]+)", s)
    if m:
        return float(m.group(1)) * 10 ** (int(m.group(3)) * (-1 if m.group(2) else 1))
    m = re.fullmatch(r"10\^([0-9]+)", s)
    if m:
        return 10.0 ** int(m.group(1))
    return float(s)


def frange(s):
    s = s.replace("only", "").replace("≤", "<=").replace(" ", "")
    m = re.fullmatch(r"([0-9.]+)-([0-9.]+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.fullmatch(r"([0-9.]+)<=f<([0-9.]+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    raise ValueError(s)


def main(src, dst):
    d = docx.Document(src)
    rows = []
    for t in d.tables:
        trs = t._tbl.findall(qn("w:tr"))
        head = [cell_text(tc) for tc in trs[0].findall(qn("w:tc"))]
        if not head or head[0] != "Material class" or "Frequency range (GHz)" not in head[-1]:
            continue
        for tr in trs[1:]:
            c = [cell_text(tc) for tc in tr.findall(qn("w:tc"))]
            if len(c) != 6 or not c[0] or c[1] == "a":
                continue
            lo, hi = frange(c[5])
            rows.append(dict(name=c[0], a=number(c[1]), b=number(c[2]), c=number(c[3]), d=number(c[4]),
                             f_range_ghz=[lo, hi]))
    doc = dict(source="Recommendation ITU-R P.2040-4 (09/2025), Table 3", rows=rows)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print(len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
