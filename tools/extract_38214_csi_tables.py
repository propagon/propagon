"""Extract the CSI codebook tables of 3GPP TS 38.214 into propagon/link/data/ts38214_csi.json.

Source: 3GPP TS 38.214 V19.5.0 (38214-j50.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/38214-j50.zip):

* Table 5.2.1.4-2    configurable subband sizes (PRBs) per bandwidth-part size
* Table 5.2.2.2.1-2  supported (N1, N2) and (O1, O2) per number of CSI-RS ports
* Table 5.2.2.2.3-4  K^(2), coefficients with full-resolution subband amplitude and phase (Type II)
* Table 5.2.2.2.5-1  paramCombination-r16: L, p_v (v = 1, 2 and v = 3, 4) and beta (enhanced Type II)
* Table 5.2.2.2.5-2  k^(1) -> p^(1), reference amplitude (enhanced Type II), evaluated from the equations
* Table 5.2.2.2.5-3  k^(2) -> p^(2), differential amplitude (enhanced Type II), evaluated from the equations
* Tables 5.2.2.2.3-1 and 5.2.2.2.5-4, the combinatorial coefficients C(x, y), are only checked
  against the binomial coefficients (they are not stored).

The Type I codebook tables (5.2.2.2.1-1, -3 to -12) and the Type II amplitude tables
(5.2.2.2.3-2, -3) are equation pictures (WMF) in the docx; propagon/link/precoding.py writes them
out with the clause references, read from the rendered pictures.

    python tools/extract_38214_csi_tables.py 38214-j50.docx propagon/link/data/ts38214_csi.json
"""
import json
import math
import re
import sys
from fractions import Fraction

import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
MATH_T = M + "t"
WANT = ("5.2.1.4-2", "5.2.2.2.1-2", "5.2.2.2.3-1", "5.2.2.2.3-4", "5.2.2.2.5-1", "5.2.2.2.5-2",
        "5.2.2.2.5-3", "5.2.2.2.5-4")


def _txt(el):
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), MATH_T)).strip()


def _leaf_rows(tbl):
    """Rows of a table, skipping rows that only hold a nested table (5.2.2.2.5-2 nests four)."""
    out = []
    for tr in tbl.iter(qn("w:tr")):
        if tr.find(".//" + qn("w:tbl")) is not None:
            continue
        out.append(tr.findall(qn("w:tc")))
    return out


def tables(path):
    d = docx.Document(path)
    out, last = {}, None
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            m = re.match(r"Table (5\.2\.[0-9.]+-\d+)", _txt(el))
            if m:
                last = m.group(1)
        elif el.tag == qn("w:tbl") and last:
            if last in WANT and last not in out:
                out[last] = _leaf_rows(el)
            last = None
    missing = [t for t in WANT if t not in out]
    assert not missing, missing
    return out


# --- a small evaluator for the OMML numbers of Tables 5.2.2.2.5-2 / -3 -------------------------
def _num_text(s):
    s = s.strip()
    return float(Fraction(s)) if s else 1.0


def omml_value(el) -> float:
    """Value of an OMML expression made of numbers, fractions, radicals, powers and brackets."""
    tag = el.tag
    if tag == M + "r":
        return _num_text("".join(t.text or "" for t in el.iter(MATH_T)))
    if tag == M + "f":
        return omml_value(el.find(M + "num")) / omml_value(el.find(M + "den"))
    if tag == M + "rad":
        deg = el.find(M + "deg")
        n = 2.0 if deg is None or len(deg) == 0 else omml_value(deg)
        return omml_value(el.find(M + "e")) ** (1 / n)
    if tag == M + "sSup":
        return omml_value(el.find(M + "e")) ** omml_value(el.find(M + "sup"))
    val = 1.0          # oMath, e, num, den, d (brackets), deg, sup: product of the parts
    for c in el:
        if c.tag in (M + "r", M + "f", M + "rad", M + "sSup", M + "d", M + "e"):
            val *= omml_value(c)
    return val


def _cell_value(tc):
    m = tc.find(".//" + M + "oMath")
    if m is not None:
        return omml_value(m)
    t = _txt(tc)
    return None if t.lower() == "reserved" else float(Fraction(t))


def amplitude_table(rows, n, label):
    got = {}
    for r in rows:
        if len(r) == 2 and _txt(r[0]).isdigit():
            got[int(_txt(r[0]))] = _cell_value(r[1])
    assert sorted(got) == list(range(n)), (label, sorted(got))
    return [got[k] for k in range(n)]


# --- the tables ------------------------------------------------------------------------------
def _pair(s):
    m = re.fullmatch(r"\((\d+),(\d+)\)", s.replace(" ", ""))
    assert m, s
    return [int(m.group(1)), int(m.group(2))]


def panel_table(rows):
    out, ports = [], None
    for r in rows:
        c = [_txt(x) for x in r]
        if len(c) != 3 or not c[1].startswith("("):
            continue
        if c[0]:
            ports = int(c[0])
        out.append([ports, _pair(c[1]), _pair(c[2])])
    for p, (n1, n2), _ in out:
        assert p == 2 * n1 * n2, (p, n1, n2)
    assert sorted({r[0] for r in out}) == [4, 8, 12, 16, 24, 32], out
    return out


def _frac(s):
    s = s.replace("¼", "1/4").replace("½", "1/2").replace("¾", "3/4").strip()
    return None if s in ("-", "–") else str(Fraction(s))


def param_table(rows):
    out = []
    for r in rows:
        c = [_txt(x) for x in r]
        if len(c) == 5 and c[0].isdigit():
            out.append([int(c[0]), int(c[1]), _frac(c[2]), _frac(c[3]), _frac(c[4])])
    assert [r[0] for r in out] == list(range(1, 9)), out
    return out


def k2_table(rows):
    out = {}
    for r in rows:
        c = [_txt(x) for x in r]
        if len(c) == 2 and c[0].isdigit() and c[1].isdigit():
            out[c[0]] = int(c[1])
    assert sorted(out) == ["2", "3", "4"], out
    return out


def subband_table(rows):
    out = []
    for r in rows:
        c = [_txt(x) for x in r]
        m = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", c[0])
        if m:
            out.append([int(m.group(1)), int(m.group(2)), [int(x) for x in re.findall(r"\d+", c[1])]])
    assert len(out) == 3, out
    return out


def check_combinatorial(rows, label):
    head = [_txt(x) for x in rows[0]]
    ys = [int(y) for y in head[1:]]
    n = 0
    for r in rows[1:]:
        c = [_txt(x) for x in r]
        if not c[0].isdigit():
            continue
        x = int(c[0])
        for y, v in zip(ys, c[1:]):
            assert int(v) == (math.comb(x, y) if x >= y else 0), (label, x, y, v)
            n += 1
    return n


def main(src, dst):
    t = tables(src)
    p1 = amplitude_table(t["5.2.2.2.5-2"], 16, "5.2.2.2.5-2")
    p2 = amplitude_table(t["5.2.2.2.5-3"], 8, "5.2.2.2.5-3")
    assert p1[0] is None and all(abs(p1[k] - 2 ** (-(15 - k) / 4)) < 1e-12 for k in range(1, 16)), p1
    assert all(abs(p2[k] - 2 ** (-(7 - k) / 2)) < 1e-12 for k in range(8)), p2
    n_c = check_combinatorial(t["5.2.2.2.3-1"], "5.2.2.2.3-1") + check_combinatorial(t["5.2.2.2.5-4"], "5.2.2.2.5-4")
    out = {
        "source": "3GPP TS 38.214 V19.5.0 (38214-j50)",
        "subband_size": subband_table(t["5.2.1.4-2"]),
        "panel": panel_table(t["5.2.2.2.1-2"]),
        "type2_k2": k2_table(t["5.2.2.2.3-4"]),
        "etype2_param": param_table(t["5.2.2.2.5-1"]),
        "etype2_p1": p1,
        "etype2_p2": p2,
    }
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {dst}: {len(out['panel'])} panel rows, {len(out['etype2_param'])} paramCombinations, "
          f"{n_c} combinatorial coefficients checked")


if __name__ == "__main__":
    main(*sys.argv[1:3])
