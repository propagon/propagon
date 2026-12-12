"""Extract LSP tables from the official TR 38.901 Word file into JSON test data.

The output (tests/data/tr38901_v19_lsp_tables.json) holds the cell text of
Table 7.5-6 Part-1 (UMi-Street Canyon, UMa) and Part-4 (SMa) exactly as
written in the spec, so tests/test_spec_tables.py can check the implemented
values against the spec independently of the hand-written code.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/38901-j50.zip
Usage: python tools/extract_38901_tables.py 38901-j50.docx out.json
"""
import json
import sys

import docx

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def text(el):
    return "".join(t.text for t in el.iter() if t.tag in (W + "t", M + "t") and t.text)


def cell(tc):
    return " / ".join(p for p in (text(p) for p in tc.iter(W + "p")) if p.strip())


def tables_after(doc, caption_prefix):
    body = list(doc.element.body)
    for i, el in enumerate(body):
        if el.tag == W + "p" and text(el).strip().startswith(caption_prefix):
            for nxt in body[i + 1:]:
                if nxt.tag == W + "tbl":
                    return [[cell(tc) for tc in tr.findall(W + "tc")] for tr in nxt.iter(W + "tr")]
    raise KeyError(caption_prefix)


ROWS = {  # (row label prefix, mu/sigma) -> key
    "Delay spread": "DS", "AOD spread": "ASD", "AOA spread": "ASA", "ZOA spread": "ZSA",
}


def parse(rows, columns):
    out = {c: {} for c in columns}
    current = None
    for r in rows:
        label = r[0]
        for prefix, key in ROWS.items():
            if label.startswith(prefix):
                current, kind = key, "mu"
                break
        else:
            if current and label == "" and len(r) == len(columns) + 2:
                kind = "sigma"
            else:
                current = None
        if current and len(r) == len(columns) + 2:
            for c, v in zip(columns, r[2:]):
                out[c][f"{kind}_{current}"] = v
        if label.startswith("Delay scaling parameter"):
            for c, v in zip(columns, r[1:]):
                out[c]["r_tau"] = v
        if label.startswith("Number of clusters"):
            for c, v in zip(columns, r[1:]):
                out[c]["N"] = v
        for name, key in (("Cluster ASD", "c_asd"), ("Cluster ASA", "c_asa"),
                          ("Cluster ZSA", "c_zsa"), ("Per cluster shadowing", "zeta")):
            if label.startswith(name):
                for c, v in zip(columns, r[1:]):
                    out[c][key] = v
    return out


def main(src, dst):
    doc = docx.Document(src)
    p1 = tables_after(doc, "Table 7.5-6 Part-1")
    p4 = tables_after(doc, "Table 7.5-6 Part-4")
    data = {"_source": "3GPP TR 38.901 V19.5.0 (2025-09), Table 7.5-6 Part-1 and Part-4"}
    data.update(parse(p1, ["UMi/LOS", "UMi/NLOS", "UMi/O2I", "UMa/LOS", "UMa/NLOS", "UMa/O2I"]))
    data.update(parse(p4, ["SMa/LOS", "SMa/NLOS", "SMa/O2I"]))
    json.dump(data, open(dst, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
