"""Extract the channel-coding tables of 3GPP TS 38.212 into propagon/link/data/ts38212_coding.json.

Source: 3GPP TS 38.212 V19.4.0 (38212-j40.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.212/38212-j40.zip):

* Table 5.3.1.1-1  polar interleaving pattern Pi_IL^max(m), K_IL^max = 164
* Table 5.3.1.2-1  polar sequence Q_0^(Nmax-1) and its reliability W, N_max = 1024
* Table 5.3.2-1    sets of LDPC lifting sizes Z
* Table 5.3.2-2    LDPC base graph 1 (row, column, V_ij for set index 0..7)
* Table 5.3.2-3    LDPC base graph 2
* Table 5.3.3.3-1  basis sequences M_i,n of the (32, O) Reed-Muller code
* Table 5.4.1.1-1  polar sub-block interleaver pattern P(i)
* Table 5.4.2.1-1  n_PRB,LBRM for limited-buffer rate matching

    python tools/extract_38212_tables.py 38212-j40.docx propagon/link/data/ts38212_coding.json
"""
import itertools
import json
import re
import sys

import docx
from docx.oxml.ns import qn

MATH_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"


def _txt(el):
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), MATH_T)).strip()


def tables(path):
    d = docx.Document(path)
    out, last = {}, None
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            m = re.match(r"Table (5\.[0-9.]+-\d+)", _txt(el))
            if m:
                last = m.group(1)
        elif el.tag == qn("w:tbl") and last:
            out.setdefault(last, [[_txt(tc) for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))])
            last = None
    return out


def pairs(rows, width):
    """Tables printed as side-by-side (index, value) pairs."""
    got = {}
    for r in rows:
        for k in range(0, len(r) - 1, 2):
            if r[k].strip().isdigit() and r[k + 1].strip().isdigit():
                got[int(r[k])] = int(r[k + 1])
    assert sorted(got) == list(range(width)), (len(got), width)
    return [got[i] for i in range(width)]


def base_graph(rows):
    edges = []
    for half in (0, 10):
        row = None
        for r in rows:
            cells = r[half:half + 10]
            if len(cells) < 10 or not cells[1].strip().isdigit():
                continue
            if cells[0].strip().isdigit():
                row = int(cells[0])
            edges.append([row, int(cells[1]), [int(v) for v in cells[2:10]]])
    edges.sort(key=lambda e: (e[0], e[1]))
    return edges


def lbrm(rows):
    """Table 5.4.2.1-1 as [[lo, hi, n_PRB,LBRM], ...] (hi = None for 'Larger than')."""
    out = []
    for r in rows[1:]:
        label, val = r[0].strip(), int(r[1])
        if label.startswith("Less than"):
            out.append([0, int(re.findall(r"\d+", label)[0]) - 1, val])
        elif label.startswith("Larger than"):
            out.append([int(re.findall(r"\d+", label)[0]) + 1, None, val])
        else:
            lo, hi = (int(v) for v in re.findall(r"\d+", label))
            out.append([lo, hi, val])
    for a, b in itertools.pairwise(out):
        assert a[1] + 1 == b[0], (a, b)
    return out


def main(src, dst):
    t = tables(src)
    lifting = {}
    for r in t["5.3.2-1"][1:]:
        lifting[int(r[0])] = [int(v) for v in re.findall(r"\d+", r[1])]
    bg1, bg2 = base_graph(t["5.3.2-2"]), base_graph(t["5.3.2-3"])
    rm = [[int(v) for v in r[1:12]] for r in t["5.3.3.3-1"][1:]]
    out = {
        "source": "3GPP TS 38.212 V19.4.0 Tables 5.3.1.1-1, 5.3.1.2-1, 5.3.2-1, 5.3.2-2, 5.3.2-3, 5.3.3.3-1, 5.4.1.1-1, 5.4.2.1-1",
        "polar_interleaver": pairs(t["5.3.1.1-1"], 164),
        "polar_sequence": pairs(t["5.3.1.2-1"], 1024),
        "lifting_sets": [lifting[i] for i in range(8)],
        "bg1": bg1,
        "bg2": bg2,
        "rm_basis": rm,
        "subblock_interleaver": pairs(t["5.4.1.1-1"], 32),
        "lbrm_prb": lbrm(t["5.4.2.1-1"]),
    }
    print("BG1 edges", len(bg1), "rows", max(e[0] for e in bg1) + 1, "cols", max(e[1] for e in bg1) + 1)
    print("BG2 edges", len(bg2), "rows", max(e[0] for e in bg2) + 1, "cols", max(e[1] for e in bg2) + 1)
    print("RM basis", len(rm), "x", len(rm[0]))
    print("LBRM", out["lbrm_prb"])
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
