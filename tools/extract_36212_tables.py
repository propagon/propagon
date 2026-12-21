"""Extract the LTE channel-coding tables of 3GPP TS 36.212 into propagon/link/data/ts36212_coding.json.

Source: 3GPP TS 36.212 V19.3.0 (36212-j30.docx from
https://www.3gpp.org/ftp/Specs/archive/36_series/36.212/36212-j30.zip):

* Table 5.1.3-3    turbo code internal interleaver parameters (K_i, f1, f2), i = 1..188
* Table 5.1.4-1    inter-column permutation pattern of the turbo sub-block interleaver
* Table 5.1.4-2    inter-column permutation pattern of the convolutional sub-block interleaver

    python tools/extract_36212_tables.py 36212-j30.docx propagon/link/data/ts36212_coding.json
"""
import json
import re
import sys

import docx


def _perm(table):
    txt = table.rows[1].cells[1].text
    p = [int(v) for v in re.findall(r"\d+", txt)]
    assert sorted(p) == list(range(32)), p
    return p


def main(src, dst):
    doc = docx.Document(src)
    qpp, turbo_perm, conv_perm = None, None, None
    for t in doc.tables:
        head = [c.text.strip() for c in t.rows[0].cells]
        if head[:2] == ["i", "K"] and len(t.rows) > 40:
            rows = []
            for r in t.rows[1:]:
                c = [x.text.strip() for x in r.cells]
                for j in range(0, len(c) - 3, 4):
                    if c[j]:
                        rows.append(tuple(int(c[j + q]) for q in range(4)))
            rows.sort()
            assert [r[0] for r in rows] == list(range(1, 189))
            qpp = [list(r[1:]) for r in rows]
        elif head and head[0].startswith("Number of columns"):
            if turbo_perm is None:
                turbo_perm = _perm(t)
            elif conv_perm is None:
                conv_perm = _perm(t)
    out = {
        "source": "3GPP TS 36.212 V19.3.0",
        "turbo_interleaver": {"columns": ["K", "f1", "f2"], "rows": qpp},
        "turbo_subblock_permutation": turbo_perm,
        "conv_subblock_permutation": conv_perm,
    }
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(qpp)} turbo interleaver rows -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
