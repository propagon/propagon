"""Extract the NR transmission bandwidth configurations (N_RB) from TS 38.104.

Source: 3GPP TS 38.104 V20.1.0 (38104-k10.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.104/38104-k10.zip),
Tables 5.3.2-1 (FR1), 5.3.2-2 (FR2-1) and 5.3.2-3 (FR2-2).

    python tools/extract_38104_nrb.py 38104-k10.docx propagon/link/data/nr_bandwidths.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn


def cell_text(tc):
    return "".join(t.text or "" for t in tc.iter(qn("w:t"))).strip()


def main(src, dst):
    d = docx.Document(src)
    body = list(d.element.body.iterchildren())
    out = {"source": "3GPP TS 38.104 V20.1.0 Tables 5.3.2-1, 5.3.2-2, 5.3.2-3", "tables": {}}
    names = {"5.3.2-1": "FR1", "5.3.2-2": "FR2-1", "5.3.2-3": "FR2-2"}
    caption = None
    for el in body:
        if el.tag == qn("w:p"):
            t = "".join(x.text or "" for x in el.iter(qn("w:t")))
            m = re.match(r"\s*Table (5\.3\.2-[123]):", t)
            caption = m.group(1) if m else (caption if not t.strip() else None)
        elif el.tag == qn("w:tbl") and caption:
            rows = [[cell_text(tc) for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))]
            bws = [float(re.sub(r"[^0-9.]", "", c)) for c in rows[0][1:]]
            tab = {}
            for r in rows[2:]:
                if not r[0].strip().isdigit():
                    continue
                tab[r[0]] = {f"{bw:g}": int(v) for bw, v in zip(bws, r[1:]) if v.strip().isdigit()}
            out["tables"][names[caption]] = tab
            caption = None
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["tables"], indent=None)[:600])


if __name__ == "__main__":
    main(*sys.argv[1:3])
