"""Extract the beam-management tables of 3GPP TS 38.213, 38.211, 38.133 and 38.104 into
propagon/link/data/beam_management.json.

Sources (Word files from https://www.3gpp.org/ftp/Specs/archive/38_series/):

* TS 38.213 V19.5.0 (38213-j50.docx), Clause 4.1: first symbols of the candidate SS/PBCH
  blocks of a half frame for Cases A to G, with the values of n for each carrier-frequency and
  spectrum condition, and the PSS-to-SSS EPRE ratios the UE may assume.
* TS 38.211 V19.5.0 (38211-j50.docx), Table 7.4.3.1-1: resources of PSS, SSS, PBCH and the
  'set to 0' REs within an SS/PBCH block (the DM-RS rows are equation pictures; propagon/link/
  ssb.py writes them out with the table reference).
* TS 38.133 V20.1.0 (38133-k10_4_s10-s11.docx), Tables 10.1.6.1-1 and 10.1.6.1-2: L1-RSRP and
  differential L1-RSRP report mapping. The tables elide their middle rows with '...'; the rows
  present are parsed and checked against the 1 dB (absolute) and 2 dB (differential) rules.
* TS 38.104 V20.1.0 (38104-k10.docx), Table 5.1-1: the frequency ranges FR1, FR2-1, FR2-2.
* TS 38.212 V19.4.0 (38212-j40.docx), Table 7.1.1-1: the PBCH payload interleaver pattern G(j).
* TS 38.331 V19.4.0 (38331-j40.docx), Clause 6.2.2: the BCCH-BCH-Message and MIB ASN.1, turned
  into the field widths of their unaligned PER encoding (a 2-way CHOICE is 1 bit, a k-value
  ENUMERATED ceil(log2 k) bits, INTEGER (0..n) ceil(log2(n + 1)) bits).

    python tools/extract_beam_tables.py 38213-j50.docx 38211-j50.docx \\
        38133-k10_4_s10-s11.docx 38104-k10.docx 38212-j40.docx 38331-j40.docx \\
        propagon/link/data/beam_management.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

MATH_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"


def _txt(el):
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), MATH_T)).replace("\xa0", " ").strip()


def _clause(path, start, stop):
    """Paragraph texts and tables (lists of rows of cell texts) of a clause, in document order."""
    d = docx.Document(path)
    out, on = [], False
    for el in d.element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = _txt(el)
            sty = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
            head = sty is not None and str(sty.get(qn("w:val"))).lower().startswith("heading")
            if head and t.replace("\t", "").replace(" ", "").startswith(start):
                on = True
            elif head and on and t.replace("\t", "").replace(" ", "").startswith(stop):
                break
            if on and t:
                out.append(t)
        elif el.tag == qn("w:tbl") and on:
            out.append([[_txt(tc) for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))])
    return out


def _ints(s):
    return [int(x) for x in re.findall(r"\d+", s)]


FC = {  # condition phrases of TS 38.213 4.1 -> carrier-frequency interval (GHz, None = open)
    "smaller than or equal to 3 GHz": ("le", 3.0),
    "within FR1 larger than 3 GHz": ("gt", 3.0),
    "smaller than 1.88 GHz": ("lt", 1.88),
    "within FR1 equal to or larger than 1.88 GHz": ("ge", 1.88),
    "within FR2 and FR2-NTN": ("range", "FR2"),
    "within FR2-1 and FR2-NTN": ("range", "FR2-1"),
    "within FR2-2": ("range", "FR2-2"),
}


def ssb_cases(path):
    paras = [p.lstrip("-\t ") for p in _clause(path, "4.1Cellsearch", "4.2") if isinstance(p, str)]
    epre = next(p for p in paras if "ratio of PSS EPRE to SSS EPRE" in p)
    m = re.search(r"ratio of PSS EPRE to SSS EPRE in a SS/PBCH block is either (\d+) dB or (\d+) dB", epre)
    cases, cur, shared, duplex = {}, None, None, None
    for p in paras:
        if p.startswith("From the above cases"):
            break
        mc = re.match(r"Case ([A-G]) [-–] (\d+) kHz SCS: the first symbols of the candidate SS/PBCH blocks have "
                      r"indexes (?:of )?([0-9, ]+)\+(\d+)⋅n\.?(.*)", p)
        if mc:
            cur = mc.group(1)
            cases[cur] = {"scs_khz": int(mc.group(2)), "symbols": _ints(mc.group(3)), "period": int(mc.group(4)),
                          "rules": []}
            shared, duplex = False, None
            rest = mc.group(5)
        elif cur is None:
            continue
        else:
            rest = p
        if "without shared spectrum channel access" in rest and "n=" not in rest:
            shared = False
            continue
        if rest.startswith("For paired spectrum operation"):
            duplex = "paired"
            continue
        if rest.startswith("For unpaired spectrum operation"):
            duplex = "unpaired"
            continue
        if "with shared spectrum channel access" in rest:
            n = _ints(rest.split("n=")[1])
            cases[cur]["rules"].append({"shared": True, "duplex": None, "fc": None, "n": n})
            continue
        for sent in re.findall(r"For carrier frequencies ([^,]+), n=([0-9, ]+)", rest):
            cond = sent[0].strip()
            if cond not in FC:
                raise ValueError(f"unknown condition in Case {cur}: {cond!r}")
            cases[cur]["rules"].append({"shared": bool(shared), "duplex": duplex, "fc": list(FC[cond]),
                                        "n": _ints(sent[1])})
    assert sorted(cases) == list("ABCDEFG"), sorted(cases)
    return cases, [int(m.group(1)), int(m.group(2))]


def _ranges(s):
    """'0, 1, …, 55, 183, 184, …, 239' -> [[0, 55], [183, 239]]."""
    s = s.replace("…", "...")
    out, parts = [], [x.strip() for x in s.split(",") if x.strip()]
    i = 0
    while i < len(parts):
        a = int(parts[i])
        if i + 2 < len(parts) and parts[i + 2] == "..." and i + 3 < len(parts):
            out.append([a, int(parts[i + 3])])
            i += 4
        else:
            out.append([a, a])
            i += 1
    return out


def ssb_resources(path):
    items = _clause(path, "7.4.3.1Time-frequencystructure", "7.4.3.1.1")
    tbl = next(x for x in items if isinstance(x, list) and x[0][0].startswith("Channel or signal"))
    out, name = {}, None
    for row in tbl[1:]:
        name = row[0] or name
        if name.startswith("DM-RS"):
            continue                    # equation pictures: written out in ssb.py
        key = {"PSS": "pss", "SSS": "sss", "Set to 0": "zero", "PBCH": "pbch"}[name]
        for sym in _ints(row[1]):
            out.setdefault(key, []).append({"symbol": sym, "k": _ranges(row[2])})
    return out


def l1_rsrp(path):
    items = _clause(path, "10.1.6RSRPMeasurementReportMapping", "10.1.7")
    tables = [x for x in items if isinstance(x, list) and x[0][0].startswith("Reported value")]
    t1 = next(t for t in tables if any(r[0].startswith("RSRP_") for r in t))
    t2 = next(t for t in tables if any(r[0].startswith("DIFFRSRP_") for r in t))
    rows = {}
    for r in t1[1:]:
        m = re.match(r"RSRP_(\d+)", r[0])
        if not m or "Not valid" in r[2] or "Infinity" in r[2]:
            continue
        nums = [int(x) for x in re.findall(r"-?\d+", r[2])]
        rows[int(m.group(1))] = nums
    codes = sorted(rows)
    lo, hi = codes[0], codes[-1]
    # first row: RSRP < low; middle rows: low + (code - first - 1) <= RSRP < +1; last: RSRP >= high
    low = rows[lo][0]
    for c in codes[1:-1]:
        assert rows[c] == [low + (c - lo - 1), low + (c - lo)], (c, rows[c])
    assert rows[hi] == [low + (hi - lo - 1)]
    diff = []
    for r in t2[1:]:
        m = re.match(r"DIFFRSRP_(\d+)", r[0])
        if m:
            diff.append((int(m.group(1)), [int(x) for x in re.findall(r"-?\d+", r[1])]))
    for c, nums in diff[:-1]:
        assert nums == [-2 * c, -2 * (c + 1)], (c, nums)
    assert diff[-1][1] == [-2 * diff[-1][0]]
    return {"absolute": {"first_code": lo, "last_code": hi, "low_dbm": low, "high_dbm": low + (hi - lo - 1),
                         "step_db": 1, "bits": 7},
            "differential": {"codes": len(diff), "step_db": 2, "bits": 4}}


def frequency_ranges(path):
    d = docx.Document(path)
    body = list(d.element.body.iterchildren())
    for i, el in enumerate(body):
        if el.tag == qn("w:p") and _txt(el).startswith("Table 5.1-1"):
            tbl = next(b for b in body[i + 1:i + 4] if b.tag == qn("w:tbl"))
            out = {}
            for tr in tbl.iter(qn("w:tr")):
                cells = [_txt(tc) for tc in tr.iter(qn("w:tc"))]
                mhz = [int(x) for x in re.findall(r"\d+", cells[-1])] if "MHz" in cells[-1] else None
                if mhz:
                    name = cells[-2] if len(cells) > 2 or cells[0] == "" else cells[0]
                    out[name or cells[-2]] = [mhz[0] / 1e3, mhz[1] / 1e3]
            out["FR2"] = [out["FR2-1"][0], out["FR2-2"][1]]
            return out
    raise ValueError("Table 5.1-1 not found")


def pbch_interleaver(path):
    """Table 7.1.1-1: rows of (j, G(j)) pairs -> G(0), ..., G(31)."""
    items = _clause(path, "7.1.1PBCHpayloadgeneration", "7.1.2")
    tbl = next(x for x in items if isinstance(x, list))
    pairs = {}
    for row in tbl:
        nums = [int(x) for x in row if x.strip().isdigit()]
        if len(nums) != len(row) or len(nums) % 2:
            continue                    # header row of equation pictures
        for j, g in zip(nums[0::2], nums[1::2]):
            pairs[j] = g
    G = [pairs[j] for j in range(len(pairs))]
    assert sorted(G) == list(range(32)), G
    return G


def _per_bits(t, types):
    """Unaligned PER width of an ASN.1 type written on one line (no extension markers)."""
    t = t.strip().rstrip(",")
    m = re.match(r"BIT STRING \(SIZE \((\d+)\)\)", t)
    if m:
        return int(m.group(1))
    m = re.match(r"ENUMERATED \{([^}]*)\}", t)
    if m:
        k = len([x for x in m.group(1).split(",") if x.strip()])
        assert "..." not in m.group(1)
        return (k - 1).bit_length()
    m = re.match(r"INTEGER \((\d+)\.\.(\d+)\)", t)
    if m:
        return (int(m.group(2)) - int(m.group(1))).bit_length()
    return sum(w for _, w in types[t])


def mib_layout(path):
    """Bit fields of the BCCH-BCH-Message: [(name, width), ...] in transmission order."""
    d = docx.Document(path)
    lines = ["".join(t.text or "" for t in p.iter(qn("w:t"))) for p in d.element.body.iter(qn("w:p"))]
    types = {}

    def seq(name):
        i = next(i for i, x in enumerate(lines) if re.match(rf"\s*{re.escape(name)} ::=\s+SEQUENCE \{{", x))
        out = []
        for x in lines[i + 1:]:
            if x.strip().startswith("}"):
                return out
            f, typ = x.split(None, 1)
            assert "..." not in x and "OPTIONAL" not in x, x
            out.append((f, typ.strip().rstrip(",")))
        raise ValueError(name)

    def alias(name):            # 'Name ::= INTEGER (0..15)' on one line
        x = next(x for x in lines if re.match(rf"\s*{re.escape(name)} ::=\s+\S", x))
        return x.split("::=", 1)[1].strip()

    types["PDCCH-ConfigSIB1"] = [(f, _per_bits(alias(t) if t[0].isupper() and " " not in t else t, types))
                                 for f, t in seq("PDCCH-ConfigSIB1")]
    i = next(i for i, x in enumerate(lines) if x.strip().startswith("BCCH-BCH-MessageType ::="))
    alts = []
    for x in lines[i + 1:]:
        if x.strip().startswith("}"):
            break
        alts.append(x.split()[0])
    assert alts[0] == "mib" and len(alts) == 2, alts
    fields = [("message_choice", (len(alts) - 1).bit_length())]
    for f, t in seq("MIB"):
        if t in types:
            fields += [(f"{f}.{g}", w) for g, w in types[t]]
        else:
            fields.append((f, _per_bits(t, types)))
    assert sum(w for _, w in fields) == 24, fields
    return [[f, w] for f, w in fields]


def main(p213, p211, p133, p104, p212, p331, out):
    cases, epre = ssb_cases(p213)
    data = {
        "source": {"ts38213": "3GPP TS 38.213 V19.5.0 Clause 4.1", "ts38211": "3GPP TS 38.211 V19.5.0 Table 7.4.3.1-1",
                   "ts38133": "3GPP TS 38.133 V20.1.0 Tables 10.1.6.1-1, 10.1.6.1-2",
                   "ts38104": "3GPP TS 38.104 V20.1.0 Table 5.1-1",
                   "ts38212": "3GPP TS 38.212 V19.4.0 Table 7.1.1-1",
                   "ts38331": "3GPP TS 38.331 V19.4.0 Clause 6.2.2 (BCCH-BCH-Message, MIB)"},
        "ssb_cases": cases, "pss_sss_epre_db": epre, "ssb_resources": ssb_resources(p211),
        "l1_rsrp": l1_rsrp(p133), "frequency_ranges_ghz": frequency_ranges(p104),
        "pbch_interleaver": pbch_interleaver(p212), "mib_fields": mib_layout(p331)}
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
    for k, c in cases.items():
        print(k, c["scs_khz"], c["symbols"], c["period"], [(r["shared"], r["duplex"], r["fc"], len(r["n"])) for r in c["rules"]])
    print(data["ssb_resources"], data["l1_rsrp"], data["frequency_ranges_ghz"], epre)
    print(data["pbch_interleaver"], data["mib_fields"])


if __name__ == "__main__":
    main(*sys.argv[1:8])
