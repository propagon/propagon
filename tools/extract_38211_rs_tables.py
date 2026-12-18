"""Extract the reference-signal tables of 3GPP TS 38.211 (and the DM-RS / PT-RS power tables of
TS 38.214) into propagon/link/data/ts38211_rs.json.

Sources: 3GPP TS 38.211 V19.5.0 (38211-j50.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.211/38211-j50.zip) and TS 38.214 V19.5.0
(38214-j50.docx from https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/38214-j50.zip):

* 38.211 Tables 5.2.2.2-1 to 5.2.2.2-4    phases of the low-PAPR base sequences of length 6 to 24
* 38.211 Tables 7.4.1.1.2-1 and -2        PDSCH DM-RS parameters, configuration types 1 and 2
* 38.211 Tables 7.4.1.1.2-3 and -4        PDSCH DM-RS positions, single and double symbol
* 38.211 Table 7.4.1.1.2-5                PDSCH DM-RS time index l' and antenna ports
* 38.211 Tables 6.4.1.1.3-1 to -6         the same for PUSCH, plus positions with frequency hopping
* 38.211 Table 7.4.1.2.2-1                PT-RS resource-element offset k_ref^RE
* 38.211 Tables 7.4.1.5.3-1 to -6         CSI-RS locations, CDM sequences, port aggregation
* 38.211 Tables 6.4.1.4.2-1, 6.4.1.4.3-1  SRS cyclic shifts and bandwidth configuration
* 38.214 Tables 4.1-1, 6.2.2-1            PDSCH / PUSCH EPRE to DM-RS EPRE
* 38.214 Tables 4.1-2, 4.1-2A             PT-RS EPRE to PDSCH EPRE

Some table cells hold an equation picture instead of text.  Each picture used in a data cell
was rendered (LibreOffice, WMF to PNG) and read; ``PICTURES`` maps it to its text.  The tool stops
on any other picture in a data cell, so another version of the specification cannot be read
with a wrong map.

    python tools/extract_38211_rs_tables.py 38211-j50.docx 38214-j50.docx propagon/link/data/ts38211_rs.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

MATH_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"

# Pictures in data cells of 38211-j50.docx, read from their renderings.
PICTURES = {
    "image375.wmf": "l0", "image380.wmf": "l0", "image518.wmf": "l0", "image519.wmf": "l0,4",
    "image547.wmf": "+1+1", "image548.wmf": "+1-1", "image549.wmf": "+1+1+1+1",
    "image550.wmf": "+1-1+1-1", "image551.wmf": "+1+1-1-1", "image552.wmf": "+1-1-1+1",
}


def _cell(tc, rels):
    out = []
    for x in tc.iter():
        if x.tag in (qn("w:t"), MATH_T):
            out.append(x.text or "")
        for k, v in x.attrib.items():
            if k.endswith(("}id", "}embed")) and v in rels and "media" in rels[v].target_ref:
                out.append("{" + rels[v].target_ref.split("/")[-1] + "}")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def tables(path):
    """All captioned tables of a docx: caption number -> rows of cell strings (pictures as {name})."""
    d = docx.Document(path)
    rels = d.part.rels
    out, last = {}, None
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = "".join(x.text or "" for x in el.iter() if x.tag in (qn("w:t"), MATH_T)).strip()
            m = re.match(r"Table (\d[\d.]*-\d+A?):", t)
            if m:
                last = m.group(1)
        elif el.tag == qn("w:tbl") and last:
            out.setdefault(last, [[_cell(tc, rels) for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))])
            last = None
    return out


def text(cell):
    """A data cell with its pictures replaced by their text; unknown pictures stop the tool."""
    def sub(m):
        if m.group(1) not in PICTURES:
            raise SystemExit(f"unknown picture {m.group(1)} in a data cell: render and read it first")
        return PICTURES[m.group(1)]
    return re.sub(r"\{(image\d+\.\w+)\}", sub, cell).strip()


def signs(s):
    """'+1-j-1+j' -> ['1', '-j', '-1', 'j']; '1' -> ['1']."""
    s = text(s).replace(" ", "")
    toks = re.findall(r"[+-]?(?:1|j)", s)
    if "".join(toks) != s or not toks:
        raise ValueError(f"cannot read the sequence {s!r}")
    return [t.lstrip("+") for t in toks]


def low_papr(rows, m):
    out = []
    for r in rows[1:]:
        u, *phi = [c.strip() for c in r]
        assert int(u) == len(out) and len(phi) == m, (u, len(phi))
        out.append([int(x) for x in phi])
    assert len(out) == 30
    return out


def dmrs_params(rows, ports):
    out = []
    for r in rows[1:]:
        p, lam, delta, wf, wt = [c.strip() for c in r]
        w_f, w_t = signs(wf), signs(wt)
        assert len(w_f) == 4 and len(w_t) == 2
        out.append([int(p), int(lam), int(delta), w_f, w_t])
    assert [r[0] for r in out] == list(ports), [r[0] for r in out]
    return out


def symbols(cell):
    """'l0, 4, 7' -> ['l0', 4, 7]; '-' or '' -> None (not supported)."""
    s = text(cell)
    if s in ("", "-"):
        return None
    out = []
    for t in s.replace(" ", "").split(","):
        if re.fullmatch(r"l[01]", t):
            out.append(t)
        elif t.isdigit():
            out.append(int(t))
        else:
            raise ValueError(f"cannot read the DM-RS position {s!r}")
    return out


def positions(rows):
    """{'A': {ld: [pos0, pos1, ...]}, 'B': {...}} from a DM-RS position table."""
    head = next(i for i, r in enumerate(rows) if r and r[-1].strip().startswith("pos") and r[1].strip() == "pos0")
    cols = [c.strip() for c in rows[head][1:]]
    n = cols.index("pos0", 1)
    assert cols[:n] == cols[n:] == [f"pos{i}" for i in range(n)], cols
    out = {"A": {}, "B": {}}
    for r in rows[head + 1:]:
        ld = r[0].strip()
        assert re.fullmatch(r"<4|\d+", ld), ld
        vals = [symbols(c) for c in r[1:]]
        assert len(vals) == 2 * n, (ld, vals)
        out["A"][ld], out["B"][ld] = vals[:n], vals[n:]
    return out


def ranges(s):
    out = []
    for part in s.split(","):
        a, _, b = part.replace("–", "-").partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def dmrs_ports(rows):
    """Table 7.4.1.1.2-5 / 6.4.1.1.3-5: {'basic'|'enhanced': {'single'|'double': {...}}}."""
    out, mux = {}, None
    for r in rows[2:]:
        m, dur, lp, t1, t2 = [c.strip() for c in r]
        mux = (m or mux).lower()
        length = "single" if dur.startswith("single") else "double"
        out.setdefault(mux, {})[length] = {"l_prime": [int(x) for x in lp.split(",")], "type1": ranges(t1),
                                           "type2": ranges(t2)}
    assert sorted(out) == ["basic", "enhanced"]
    return out


def hop_positions(rows):
    """Table 6.4.1.1.3-6: {'A2'|'A3'|'B': {ld: [[pos0 hop 1, hop 2], [pos1 hop 1, hop 2]]}}."""
    head = next(i for i, r in enumerate(rows) if r and r[1].strip() == "1sthop")
    out = {"A2": {}, "A3": {}, "B": {}}
    for r in rows[head + 1:]:
        lds = r[0].strip()
        lds = [1, 2, 3] if lds == "≤3" else [int(x) for x in lds.split(",")]
        vals = [symbols(c) for c in r[1:]]
        assert len(vals) == 12
        for k, key in enumerate(("A2", "A3", "B")):
            v = vals[4 * k:4 * k + 4]
            for ld in lds:
                out[key][str(ld)] = [[v[0], v[1]], [v[2], v[3]]]
    return out


def ptrs_offsets(rows):
    head = next(i for i, r in enumerate(rows) if r and r[1].strip() == "offset00")
    assert [c.strip() for c in rows[head][1:]] == ["offset00", "offset01", "offset10", "offset11"] * 2
    out = {"type1": {}, "type2": {}}
    for r in rows[head + 1:]:
        p, *v = [c.strip() for c in r]
        v = [None if x == "-" else int(x) for x in v]
        for k, key in enumerate(("type1", "type2")):
            if any(x is not None for x in v[4 * k:4 * k + 4]):
                out[key][p] = v[4 * k:4 * k + 4]
    return out


def csi_rs_rows(rows):
    out = []
    for r in rows[1:]:
        row, ports, dens, cdm, kl, groups, kp, lp = [c.strip() for c in r]
        locs = [[int(a), int(b or 0), int(c), int(d or 0)] for a, b, c, d in
                re.findall(r"k(\d)(?:\+(\d+))?\s*,\s*l(\d)(?:\+(\d+))?", kl)]
        groups = [int(x) for x in groups.split(",")]
        kp = [int(x) for x in kp.split(",")]
        lp = [int(x) for x in lp.split(",")]
        size = len(kp) * len(lp)
        assert len(locs) == len(groups), (row, locs, groups)
        assert sorted(set(groups)) == list(range(int(ports) // size)), (row, groups)
        out.append({"row": int(row), "ports": int(ports), "density": [float(x) for x in dens.split(",")],
                    "cdm": cdm, "locations": locs, "cdm_group": groups, "k_prime": kp, "l_prime": lp})
    assert [r["row"] for r in out] == list(range(1, 19))
    return out


def csi_rs_cdm(rows):
    out = {"w_f": [], "w_t": []}
    for i, r in enumerate(rows[1:]):
        idx, wf, wt = [c.strip() for c in r]
        assert int(idx) == i
        out["w_f"].append([int(x) for x in signs(wf)])
        out["w_t"].append([int(x) for x in signs(wt)])
    return out


def epre(rows):
    out = {}
    for r in rows[1:]:
        n, t1, t2 = [c.strip() for c in r]
        out[n] = [None if x == "-" else float(x.replace("dB", "")) for x in (t1, t2)]
    assert sorted(out) == ["1", "2", "3"]
    return out


def ptrs_epre(rows):
    out = {}
    for r in rows[2:]:
        k, *v = [c.strip() for c in r]
        if v != ["reserved"]:
            out[k] = [float(x) for x in v]
    return out


def main(p211, p214, dest):
    t = tables(p211)
    u = tables(p214)
    data = {
        "source": "3GPP TS 38.211 V19.5.0 (38211-j50) and TS 38.214 V19.5.0 (38214-j50); "
                  "extracted by tools/extract_38211_rs_tables.py",
        "low_papr_phi": {str(m): low_papr(t[f"5.2.2.2-{i}"], m) for i, m in enumerate((6, 12, 18, 24), 1)},
        "pdsch_dmrs": {"type1": dmrs_params(t["7.4.1.1.2-1"], range(1000, 1016)),
                       "type2": dmrs_params(t["7.4.1.1.2-2"], range(1000, 1024)),
                       "positions": {"single": positions(t["7.4.1.1.2-3"]), "double": positions(t["7.4.1.1.2-4"])},
                       "ports": dmrs_ports(t["7.4.1.1.2-5"])},
        "pusch_dmrs": {"type1": dmrs_params(t["6.4.1.1.3-1"], range(16)),
                       "type2": dmrs_params(t["6.4.1.1.3-2"], range(24)),
                       "positions": {"single": positions(t["6.4.1.1.3-3"]), "double": positions(t["6.4.1.1.3-4"]),
                                     "hopping": hop_positions(t["6.4.1.1.3-6"])},
                       "ports": dmrs_ports(t["6.4.1.1.3-5"])},
        "ptrs_k_ref_re": ptrs_offsets(t["7.4.1.2.2-1"]),
        "csi_rs": {"rows": csi_rs_rows(t["7.4.1.5.3-1"]),
                   "cdm": {name: csi_rs_cdm(t[f"7.4.1.5.3-{i}"]) for i, name in
                           enumerate(("noCDM", "fd-CDM2", "cdm4-FD2-TD2", "cdm8-FD2-TD4"), 2)},
                   "aggregation": [[int(c) for c in r] for r in t["7.4.1.5.3-6"][1:]]},
        "srs": {"n_cs_max": {r[0].strip(): int(r[1]) for r in t["6.4.1.4.2-1"][1:]},
                "bandwidth": [[int(c) for c in r] for r in t["6.4.1.4.3-1"][2:]]},
        "epre_db": {"pdsch_dmrs": epre(u["4.1-1"]), "pusch_dmrs": epre(u["6.2.2-1"]),
                    "ptrs": ptrs_epre(u["4.1-2"]), "ptrs_enhanced": ptrs_epre(u["4.1-2A"])},
    }
    bw = data["srs"]["bandwidth"]
    assert [r[0] for r in bw] == list(range(64)) and all(len(r) == 9 for r in bw)
    for name, w in data["csi_rs"]["cdm"].items():
        assert len(w["w_f"]) == len(w["w_t"]) == {"noCDM": 1, "fd-CDM2": 2, "cdm4-FD2-TD2": 4, "cdm8-FD2-TD4": 8}[name]
    with open(dest, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", dest)


if __name__ == "__main__":
    main(*sys.argv[1:4])
