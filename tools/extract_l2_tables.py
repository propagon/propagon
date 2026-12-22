"""Build propagon/stack/data/l2_tables.json from the 3GPP layer 2 documents.

Sources (all from https://www.3gpp.org/ftp/Specs/archive/):

* TS 38.321 V19.5.0 (38321-j50.docx): buffer size levels, Tables 6.1.3.1-1,
  6.1.3.1-2 and 6.1.3.1-3; LCID values, Tables 6.2.1-1 and 6.2.1-2;
* TS 23.501 V19.9.0 (23501-j90.docx): Table 5.7.4-1, 5QI to QoS mapping;
* TS 38.214 V19.5.0 (38214-j50.docx): Tables 5.3-1, 5.3-2, 6.4-1 and 6.4-2,
  processing times N1 and N2 (front-loaded DM-RS);
* TR 37.910 V19.0.0 (37910-j00.docx): user plane latency of NR, Tables
  5.7.1.1.1-2 to -5 (downlink) and 5.7.1.1.2-2 to -5 (grant-free uplink);
* TS 33.401 V19.2.0 (33401-j20.docx): test sets of 128-EEA2 and 128-EIA2,
  Annexes C.1 and C.2 (128-NEA2 and 128-NIA2 of TS 33.501 are the same
  algorithms).

Usage:  python tools/extract_l2_tables.py <folder with the five .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn

OUT = Path(__file__).resolve().parents[1] / "propagon" / "stack" / "data" / "l2_tables.json"


def text(el) -> str:
    """Text of an element: runs, with superscripts written as ^x."""
    out = []
    for r in el.iter(qn("w:r")):
        t = "".join("\t" if x.tag == qn("w:tab") else x.text or "" for x in r.iter(qn("w:t"), qn("w:tab")))
        va = r.find(qn("w:rPr") + "/" + qn("w:vertAlign"))
        if t and va is not None and va.get(qn("w:val")) == "superscript":
            t = "^" + t
        out.append(t)
    return "".join(out).replace("\xa0", " ").strip()


def blocks(path, text=text):
    """(last caption, rows) of every table, and all paragraph texts;
    ``text`` reads one paragraph."""
    tables, paras, cap = {}, [], ""
    for el in docx.Document(str(path)).element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = text(el)
            if t:
                cap = t
                paras.append(t)
        elif el.tag == qn("w:tbl"):
            rows = [["\n".join(text(p) for p in c.iter(qn("w:p"))) for c in r.iter(qn("w:tc"))]
                    for r in el.iter(qn("w:tr"))]
            tables.setdefault(cap, rows)
    return tables, paras


def table(tables, start):
    hit = [k for k in tables if k.startswith(start)]
    if len(hit) != 1:
        raise ValueError(f"{start}: {len(hit)} tables")
    return tables[hit[0]]


def buffer_sizes(rows):
    """Upper edge (bytes) of every level; the open last level is null."""
    v = {}
    for r in rows[1:]:
        for i, s in zip(r[::2], r[1::2]):
            if not i.strip() or s.strip() == "Reserved":
                continue
            nums = [int(x) for x in re.findall(r"\d+", s)]
            v[int(i)] = None if s.strip().startswith(">") and len(nums) == 1 else nums[-1]
    if sorted(v) != list(range(len(v))):
        raise ValueError("buffer size table has holes")
    return [v[i] for i in range(len(v))]


def lcids(rows):
    out = {}
    for r in rows[1:]:
        if re.fullmatch(r"\d+", r[0].strip()):
            out[r[0].strip()] = r[1].strip()
    return out


def service_name(cell):
    """The example services of a 5QI without references and notes, cut at a
    word near 90 characters."""
    t = " ".join(re.sub(r"\((?:see|NOTE)[^)]*\)", "", cell).split())
    t = re.sub(r"(?: ?,)+", ",", re.sub(r" ([.;])", r"\1", t)).strip(" ,;")
    return t if len(t) <= 90 else t[:90].rsplit(" ", 1)[0].rstrip(" ,;-") + " ..."


def five_qi(rows):
    out, kind, prev = {}, None, None
    for r in rows[1:]:
        m = re.match(r"\d+", r[0].strip())
        if not m or r[0].strip().startswith("NOTE"):
            continue
        k = r[1].split("\n")[0].strip()
        if k and not k.startswith("(NOTE"):
            kind = k
        pdb = re.match(r"([\d.]+)\s*ms", r[3].strip())
        per = re.search(r"10\^?[-\u2011\u2013]\^?(\d+)", r[4])
        burst = re.match(r"(\d+)\s*bytes", r[5].strip())
        row = dict(type=kind, priority=int(r[2]), pdb_ms=float(pdb.group(1)) if pdb else prev["pdb_ms"],
                   per=float(f"1e-{per.group(1)}") if per else prev["per"],
                   max_burst_bytes=int(burst.group(1)) if burst else None,
                   service=service_name(r[7]))
        if not pdb:                                                  # cells merged with the row above
            row["service"] = prev["service"]
        out[m.group(0)] = prev = row
    return out


def processing(t214):
    out = {}
    for name, key in (("Table 5.3-1:", "N1_cap1"), ("Table 5.3-2:", "N1_cap2"),
                      ("Table 6.4-1:", "N2_cap1"), ("Table 6.4-2:", "N2_cap2")):
        rows = [r for r in table(t214, name) if re.fullmatch(r"\d", r[0].strip())]
        out[key] = {r[0].strip(): float(re.match(r"[\d.]+", r[1].strip()).group(0)) for r in rows}
    return out


def latency(t910):
    out = []
    for link, base in (("DL", "Table 5.7.1.1.1-"), ("UL", "Table 5.7.1.1.2-")):
        for n, pattern in ((2, "FDD"), (3, "DDDSU"), (4, "DSUUD"), (5, "DUDU")):
            rows = table(t910, f"{base}{n} ")
            cols, cap = [], 1
            for c in rows[2][-(len(rows[3]) - 3):]:
                scs = int(re.match(r"\d+", c.strip()).group(0))
                if cols and scs < cols[-1][1]:
                    cap = 2
                cols.append((cap, scs))
            mapping = length = None
            for r in rows[3:]:
                m = re.search(r"Type ([AB])", r[0])
                mapping = m.group(1) if m else mapping
                m = re.match(r"M=(\d+)", r[1].strip())
                length = int(m.group(1)) if m else length
                p = float(r[2].split("=")[1])
                for (cap, scs), v in zip(cols, r[3:]):
                    v = v.replace(" ", "").replace(",", ".")
                    if v and v != "-":
                        out.append([link, pattern, cap, scs, mapping, length, p, float(v)])
    return out


def vectors(paras):
    """Test sets of Annexes C.1 (ciphering) and C.2 (integrity)."""
    i1 = max(i for i, p in enumerate(paras) if re.match(r"C\.1\s*128-EEA2", p))
    i2 = max(i for i, p in enumerate(paras) if re.match(r"C\.2\s*128-EIA2", p))
    i3 = next(i for i in range(i2 + 1, len(paras)) if re.match(r"C\.3\s", paras[i]))
    names = {"key": "key", "ik": "key", "count": "count", "count-i": "count", "bearer": "bearer",
             "direction": "direction", "length": "length", "plaintext": "plaintext", "message": "plaintext",
             "ciphertext": "result", "mact": "result"}
    out = {}
    for name, a, b in (("eea2", i1, i2), ("eia2", i2, i3)):
        sets, cur, field = [], None, None
        for p in paras[a:b]:
            if "Test Set" in p:
                cur = {}
                sets.append(cur)
                field = None
                continue
            if cur is None:
                continue
            m = re.match(r"([A-Za-z0-9 \-]+?)\s*=\s*(\((hex|bin)\))?\s*(.*)", p)
            if m:
                key = names.get(m.group(1).strip().lower())
                field = key if key and m.group(3) != "bin" and key not in cur else None
                if field:
                    cur[field] = m.group(4)
            elif field and re.fullmatch(r"[0-9a-f ]+", p.strip()):
                cur[field] += " " + p
        for s in sets:
            s["length"] = int(re.match(r"\d+", s["length"]).group(0))
            for k in ("key", "count", "plaintext", "result"):
                s[k] = re.sub(r"\s", "", s[k])
            s["bearer"] = int(s["bearer"], 16)
            s["direction"] = int(s["direction"], 16)
        out[name] = sets
    return out


def main():
    src = Path(sys.argv[1])
    find = lambda k: next(iter(sorted(src.rglob(k + "-*.docx"))))  # noqa: E731
    t321, _ = blocks(find("38321"))
    t501, _ = blocks(find("23501"))
    t214, _ = blocks(find("38214"))
    t910, _ = blocks(find("37910"))
    _, p401 = blocks(find("33401"))
    data = dict(
        sources=dict(bsr="TS 38.321 V19.5.0 Tables 6.1.3.1-1 to -3", lcid="TS 38.321 V19.5.0 Tables 6.2.1-1, 6.2.1-2",
                     five_qi="TS 23.501 V19.9.0 Table 5.7.4-1",
                     processing="TS 38.214 V19.5.0 Tables 5.3-1, 5.3-2, 6.4-1, 6.4-2",
                     latency="TR 37.910 V19.0.0 Tables 5.7.1.1.1-2 to -5 and 5.7.1.1.2-2 to -5",
                     security="TS 33.401 V19.2.0 Annexes C.1 and C.2"),
        bsr5=buffer_sizes(table(t321, "Table 6.1.3.1-1:")), bsr8=buffer_sizes(table(t321, "Table 6.1.3.1-2:")),
        bsr8_refined=buffer_sizes(table(t321, "Table 6.1.3.1-3:")),
        lcid_dl=lcids(table(t321, "Table 6.2.1-1:")), lcid_ul=lcids(table(t321, "Table 6.2.1-2:")),
        five_qi=five_qi(table(t501, "Table 5.7.4-1:")), processing=processing(t214),
        latency_columns=["link", "pattern", "capability", "scs_khz", "mapping", "symbols", "p", "ms"],
        latency=latency(t910), security=vectors(p401))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in data.items()}, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
