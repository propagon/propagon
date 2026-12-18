"""Extract the MCS and TBS tables of 3GPP TS 38.214 into propagon/link/data/ts38214_mcs.json.

Source: 3GPP TS 38.214 V19.5.0 (38214-j50.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/38214-j50.zip):

* Table 5.1.3.1-1  MCS index table 1 for PDSCH (64QAM)
* Table 5.1.3.1-2  MCS index table 2 for PDSCH (256QAM)
* Table 5.1.3.1-3  MCS index table 3 for PDSCH (64QAM, low spectral efficiency)
* Table 5.1.3.1-4  MCS index table 4 for PDSCH (1024QAM)
* Table 5.1.3.2-1  TBS for N_info <= 3824
* Table 6.1.4.1-1  MCS index table for PUSCH with transform precoding and 64QAM
* Table 6.1.4.1-2  MCS index table 2 for PUSCH with transform precoding and 64QAM

Rows are [I_MCS, Q_m, R x 1024, spectral efficiency]; reserved rows have R = null.  In the two
PUSCH tables Q_m = "q" marks the rows whose modulation order is q (1 with tp-pi2BPSK, else 2)
and whose rate is written "x/q" in the specification: there R x 1024 is stored as "x/q".

    python tools/extract_38214_tables.py 38214-j50.docx propagon/link/data/ts38214_mcs.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

MATH_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"
WANT = ("5.1.3.1-1", "5.1.3.1-2", "5.1.3.1-3", "5.1.3.1-4", "5.1.3.2-1", "6.1.4.1-1", "6.1.4.1-2")


def _txt(el):
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), MATH_T)).strip()


def tables(path):
    d = docx.Document(path)
    out, last = {}, None
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            m = re.match(r"Table ([56]\.[0-9.]+-\d+)", _txt(el))
            if m:
                last = m.group(1)
        elif el.tag == qn("w:tbl") and last:
            out.setdefault(last, [[_txt(tc) for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))])
            last = None
    return out


def _num(s):
    s = s.strip()
    return float(s) if "." in s else int(s)


def mcs_table(rows):
    out = []
    for r in rows[1:]:
        i, q, rate, se = ([c.strip() for c in r] + [""])[:4]
        qm = "q" if q == "q" else int(q)
        if rate == "reserved":
            out.append([int(i), qm, None, None])
        elif "/" in rate:
            out.append([int(i), qm, rate.replace(" ", ""), float(se)])
        else:
            out.append([int(i), qm, _num(rate), float(se)])
    assert [row[0] for row in out] == list(range(32)), [row[0] for row in out]
    return out


def tbs_table(rows):
    got = {}
    for r in rows[1:]:
        for k in range(0, len(r) - 1, 2):
            if r[k].strip().isdigit() and r[k + 1].strip().isdigit():
                got[int(r[k])] = int(r[k + 1])
    assert sorted(got) == list(range(1, 94)), sorted(got)
    vals = [got[i] for i in range(1, 94)]
    assert vals == sorted(vals) and vals[0] == 24 and vals[-1] == 3824
    return vals


def main(src, dst):
    t = tables(src)
    missing = [k for k in WANT if k not in t]
    assert not missing, missing
    out = {
        "source": "3GPP TS 38.214 V19.5.0 Tables " + ", ".join(WANT),
        "pdsch": {str(k): mcs_table(t[f"5.1.3.1-{k}"]) for k in (1, 2, 3, 4)},
        "pusch_tp": {str(k): mcs_table(t[f"6.1.4.1-{k}"]) for k in (1, 2)},
        "tbs": tbs_table(t["5.1.3.2-1"]),
    }
    for k, rows in {**out["pdsch"], **{"tp" + k: v for k, v in out["pusch_tp"].items()}}.items():
        print(k, sum(r[2] is not None for r in rows), "rows, max R", max(r[2] for r in rows if isinstance(r[2], (int, float))))
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
