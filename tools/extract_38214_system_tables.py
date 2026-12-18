"""Extract the NR link-adaptation tables from the official TS 38.214 Word file.

Writes propagon/data/nr_38214_tables.json, the data behind
propagon.system.abstraction (MCS, transport block size, RBG size, CQI):

* Tables 5.1.3.1-1, 5.1.3.1-2, 5.1.3.1-3  MCS index tables 1, 2, 3 for PDSCH
* Table 5.1.3.2-1                          TBS for N_info <= 3824
* Table 5.1.2.2.1-1                        nominal RBG size P
* Tables 5.2.2.1-2, 5.2.2.1-3, 5.2.2.1-4   4-bit CQI tables 1, 2, 3

Every number comes from the spec's table cells; nothing is typed by hand.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/38214-j50.zip
Usage: python tools/extract_38214_system_tables.py 38214-j50.docx propagon/data/nr_38214_tables.json
"""
import json
import sys

import docx
from docx.table import Table

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def text(el):
    return "".join(t.text for t in el.iter() if t.tag in (W + "t", M + "t") and t.text).strip()


def tables_after_captions(doc, captions):
    """The first table after each caption paragraph (exact caption prefix)."""
    out, last = {}, None
    for el in doc.element.body.iterchildren():
        if el.tag == W + "p":
            t = text(el)
            if t:
                last = t
        elif el.tag == W + "tbl" and last:
            for c in captions:
                if last.startswith(c + ":") and c not in out:
                    out[c] = [[cell.text.strip() for cell in row.cells] for row in Table(el, doc).rows]
    missing = set(captions) - set(out)
    if missing:
        raise SystemExit(f"tables not found: {sorted(missing)}")
    return out


def mcs_table(rows):
    """[[I_MCS, Q_m, R x 1024, SE], ...] for the non-reserved rows; reserved rows keep Q_m."""
    body, reserved = [], []
    for r in rows[1:]:
        i, qm, rate, se = r[0], r[1], r[2], r[3]
        if rate.lower().startswith("reserved"):
            reserved.append([int(i), int(qm)])
        else:
            body.append([int(i), int(qm), float(rate), float(se)])
    return dict(columns=["I_MCS", "Q_m", "R_x1024", "spectral_efficiency"], rows=body, reserved=reserved)


def cqi_table(rows):
    order = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8, "1024QAM": 10}
    body = []
    for r in rows[1:]:
        if r[1].lower().startswith("out of range"):
            body.append([int(r[0]), 0, 0.0, 0.0])
        else:
            body.append([int(r[0]), order[r[1].replace(" ", "")], float(r[2]), float(r[3])])
    return dict(columns=["CQI", "Q_m", "R_x1024", "efficiency"], rows=body)


def main(src, dst):
    doc = docx.Document(src)
    caps = ["Table 5.1.3.1-1", "Table 5.1.3.1-2", "Table 5.1.3.1-3", "Table 5.1.3.2-1",
            "Table 5.1.2.2.1-1", "Table 5.2.2.1-2", "Table 5.2.2.1-3", "Table 5.2.2.1-4"]
    t = tables_after_captions(doc, caps)
    tbs = {}
    for r in t["Table 5.1.3.2-1"][1:]:
        for k in range(0, len(r), 2):
            if r[k]:
                tbs[int(r[k])] = int(r[k + 1])
    tbs = [tbs[i] for i in sorted(tbs)]
    rbg = []
    head = t["Table 5.1.2.2.1-1"][0]
    for r in t["Table 5.1.2.2.1-1"][1:]:
        lo, hi = [int(x) for x in r[0].replace("–", "-").replace(" ", "").split("-")]
        rbg.append([lo, hi] + [int(x) for x in r[1:]])
    out = dict(
        source="3GPP TS 38.214 V19.5.0 (38214-j50), tables extracted by tools/extract_38214_system_tables.py",
        mcs={"1": mcs_table(t["Table 5.1.3.1-1"]), "2": mcs_table(t["Table 5.1.3.1-2"]),
             "3": mcs_table(t["Table 5.1.3.1-3"])},
        tbs_table=tbs,
        rbg_size=dict(columns=["bwp_min", "bwp_max"] + [h.strip() for h in head[1:]], rows=rbg),
        cqi={"1": cqi_table(t["Table 5.2.2.1-2"]), "2": cqi_table(t["Table 5.2.2.1-3"]),
             "3": cqi_table(t["Table 5.2.2.1-4"])},
    )
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {dst}: MCS tables {[len(v['rows']) for v in out['mcs'].values()]}, "
          f"{len(tbs)} TBS values, {len(rbg)} RBG rows, CQI tables {[len(v['rows']) for v in out['cqi'].values()]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
