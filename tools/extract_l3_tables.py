"""Build propagon/stack/data/l3_tables.json: what connection control needs
from the 3GPP documents besides the RRC messages.

Sources (all from https://www.3gpp.org/ftp/Specs/archive/):

* TS 24.007 V19.5.0 (24007-j50.docx) and TS 24.501 V19.9.0 (24501-j90.docx):
  codes of the NAS messages, Tables 11.2.3.1.1A.1, 9.3.1, 9.7.1, 9.11.3.4.1
  and 9.11.3.50.1;
* TS 38.104 V19.6.0 (38104-j60.docx): operating bands, Tables 5.2-1 and
  5.2-2; global frequency raster, Table 5.4.2.1-1; SNR at which a base
  station with two antennas detects 99 % of the preambles, Tables 8.4.2.2-1
  to -3, 11.4.2.2.2-1 and -2;
* TS 38.133 V19.6.0 (38133-j60_1_s0-7.docx and 38133-j60_2_s8-8.docx): the
  longest times for a handover, a re-establishment, and to add or change a
  second base station, Clauses 6.1.1.2.2, 6.2.1.2.1, 8.9.2 and 8.11;
* TS 38.211 V19.6.0 (38211-j60.docx): PRACH formats, Table 6.3.3.1-1; size
  in resource blocks, Table 6.3.3.2-1; random access configurations, Tables
  6.3.3.2-2 to -4;
* TS 38.214 V19.5.0 (38214-j50.docx): default PUSCH allocation A, values j
  and Delta, Tables 6.1.2.1.1-2, -4 and -5;
* TS 38.321 V19.5.0 (38321-j50.docx): backoff, Table 7.2-1; DELTA_PREAMBLE,
  Tables 7.3-1 and 7.3-2; fixed RNTI values, Table 7.1-1;
* TS 38.331 V19.5.0 (38331-j50.docx): RRC processing delays, Table 12.1-1;
  default SRB, MAC and timer values, Clause 9.2;
* TS 33.501 V19.7.0 (33501-j70.docx): key derivation codes, Annexes A.8 to
  A.11;
* TR 37.868 V11.0.0 (37868-b00.docx): random access load study, parameters
  and results for LTE FDD and TDD; with its processing times from TR 36.912
  V19.0.0 (36912-j00.docx), Table B.1.1.1-1, and the LTE subframes from
  TS 36.211 V19.3.0 (36211-j30_s00-s05.docx), Tables 4.2-2, 5.7.1-2, 5.7.1-4;
* TR 37.910 V19.0.0 (37910-j00.docx): control plane latency of NR, Tables
  5.7.2.1-2 to -5;
* TR 38.840 V16.0.0 (38840-g00.docx): UE power model, Tables 18 to 21 and
  Clause 8.1.3, and the calibration results of Clause 8.2.

Usage:  python tools/extract_l3_tables.py <folder with the fifteen .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from extract_l2_tables import blocks, table

OUT = Path(__file__).resolve().parents[1] / "propagon" / "stack" / "data" / "l3_tables.json"
MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"


def text(el) -> str:
    """Text of an element with its formulas."""
    return "".join(x.text or "" for x in el.iter(qn("w:t"), MATH)).replace("\xa0", " ").strip()


def numbers(cell) -> list:
    return [int(x) for x in re.findall(r"\d+", cell)]


def value(cell):
    v = float(re.search(r"-?[\d.]+", cell.replace(",", ".")).group(0))
    return int(v) if v == int(v) else v


def prach(rows):
    """[format, x, [y], [subframes or 60 kHz slots], start symbol, PRACH
    slots, occasions per slot, duration] per configuration index; None where
    the table has a dash."""
    out = []
    for r in rows:
        if not re.fullmatch(r"\d+", r[0].strip()):
            continue
        if int(r[0]) != len(out) or len(r) != 9:
            raise ValueError(f"PRACH configuration {r[0]}")
        slots, per = (numbers(c)[0] if numbers(c) else None for c in r[6:8])
        out.append([r[1].strip(), int(r[2]), numbers(r[3]), numbers(r[4]), int(r[5]), slots, per, int(r[8])])
    return out


def kappa(cell) -> int:
    a = 1
    for x in numbers(cell):
        a *= x
    return a


def delta_preamble(long, short):
    out = {r[0].strip(): [value(r[1]), 0] for r in long[1:]}
    for r in short[1:]:
        v = numbers(r[1])
        out[r[0].strip()] = [v[0], v[1]] if "+" in r[1] else [0, v[0]]
    return out


def srb_defaults(rows):
    """SRB default configuration (Clause 9.2.1); the cells hold one line per
    parameter."""
    out = {}
    for r in rows[2:]:
        names = [n.strip() for n in r[0].split("\n")]
        head = names[0]
        if len(names) == 1:
            vals = [c.strip() for c in r[1:4] if c.strip()]
            out[head.lstrip(">")] = vals if len(vals) > 1 else vals[0] if vals else None
        else:
            vals = [v.strip() for v in r[1].split("\n")]
            vals = vals[len(vals) - len(names) + 1:]
            out[head] = {n.lstrip(">"): v for n, v in zip(names[1:], vals)}
    return {k: v for k, v in out.items() if v}


def in_order(path):
    """(paragraphs since the last table, rows) of every table, with one line
    per paragraph of a cell."""
    paras = []
    for el in docx.Document(str(path)).element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = text(el)
            if t:
                paras.append(t)
        elif el.tag == qn("w:tbl"):
            yield paras, [["\n".join(text(p) for p in c.iter(qn("w:p"))) for c in r.iter(qn("w:tc"))]
                          for r in el.iter(qn("w:tr"))]
            paras = []


def control_latency(path):
    """Rows (pattern, PRACH symbols, capability, SCS, mapping type, symbols
    per message, ms); a preamble of 1 ms is given as 0 symbols."""
    out, pattern = [], None
    names = {"2": "FDD", "3": "DDDSU", "4": "DSUUD", "5": "DUDU", "6": None}
    for paras, rows in in_order(path):
        for p in paras:
            m = re.match(r"Table 5\.7\.2\.(\d)-(\d)", p)
            pattern = (names.get(m.group(2)) if m.group(1) == "1" else None) if m else pattern
        m = re.match(r"\([abc]\) PRACH length ?= ?(\d+) ?(OFDM|ms)", paras[-1]) if paras else None
        if not pattern or not m:
            continue
        length = int(m.group(1)) if m.group(2) == "OFDM" else 0
        cols, cap = [], 1
        for c in rows[1][2:]:
            scs = numbers(c)[0]
            if cols and scs <= cols[-1][1]:
                cap = 2
            cols.append((cap, scs))
        mapping = None
        for r in rows[2:]:
            k = re.search(r"Type ([AB])", r[0])
            mapping = k.group(1) if k else mapping
            k = re.match(r"M ?= ?(\d+)", r[1].strip())
            if k:
                for (cap, scs), v in zip(cols, r[2:]):
                    out.append([pattern, length, cap, scs, mapping, int(k.group(1)), value(v)])
    return out


def rach_study(path, t912, t211):
    """Parameters and results of the two LTE cases of TR 37.868, with the
    duration of every step (ms, TR 36.912) and the subframes of a radio
    frame (TS 36.211)."""
    out, title = {}, None
    for paras, rows in in_order(path):
        for p in paras:
            m = re.match(r"Table (6\.[24])\.\d\.\d.*LTE (FDD|TDD)", p)
            title = m or (None if p.startswith("Table") or re.match(r"6\.\d\.\d", p) else title)
        if not title:
            continue
        d = out.setdefault(title.group(2).lower(), dict(parameters={}, devices=[], results=[]))
        if title.group(1) == "6.2":
            d["parameters"] = {r[0]: value(r[1]) for r in rows[1:]}
            continue
        d["devices"] = [int(x) for x in rows[1][2:]]
        model, kind = None, rows[0][1]
        for r in rows[2:]:
            model = int(r[0]) if r[0] else model
            name = r[1] if kind.startswith("Performance") else f"{kind}: {r[1]}"
            d["results"].append([model, name, [value(x) for x in r[2:]]])
    steps = {r[0].strip(): value(r[2]) for r in table(t912, "Table B.1.1.1-1")[1:] if re.match(r"\d", r[0].strip())
             and re.search(r"\d", r[2])}
    index = str(out["fdd"]["parameters"]["PRACH Configuration Index"])
    for r in table(t211, "Table 5.7.1-2")[1:]:
        if r[0].strip() == index:
            fdd = numbers(r[3])
    config = str(out["tdd"]["parameters"]["Uplink-downlink allocations configuration"])
    frame = next("".join(c.strip() for c in r[2:]) for r in table(t211, "Table 4.2-2")[1:] if r[0].strip() == config)
    cell = next(r for r in table(t211, "Table 5.7.1-4")[2:] if r[0].strip() == index)[1 + int(config)]
    tdd = []
    for _, _, half, k in re.findall(r"\((\d),(\d),(\d),(\d)\)", cell):
        first = frame.index("U", 5 * int(half))
        tdd.append(first + int(k))
    for name, f, prach_sf in (("fdd", "F" * 10, fdd), ("tdd", frame, tdd)):
        out[name].update(steps_ms={k: steps[k] for k in ("2", "3-4", "5", "6", "7", "8")}, frame=f,
                         prach_subframes=prach_sf)
    return out


def clause_9_2(path):
    """Default SRB, MAC cell group and timer values: their tables all have
    the caption "Parameters", so the clause headings tell them apart."""
    out = {}
    for paras, rows in in_order(path):
        m = next((m for p in paras if (m := re.match(r"9\.2\.([123])\s*Default", p))), None)
        if m and m.group(1) == "1":
            out["srb"] = srb_defaults(rows)
        elif m:
            out["mac" if m.group(1) == "2" else "timers"] = {
                r[0].strip().lstrip(">"): r[1].strip() for r in rows[1:] if r[1].strip()}
    return out


def power(tables, paras):
    """Relative power of every state (FR1 and FR2), scaling rules,
    transitions and the calibration table."""
    names = {"deep sleep": "deep", "light sleep": "light", "micro sleep": "micro", "pdcch-only": "pdcch",
             "ssb or csi-rs proc.": "ssb", "pdcch + pdsch": "pdsch", "ul": "ul"}

    def column(caption, *cols):
        rows = [(names.get(r[0].strip().lower()), r) for r in table(tables, caption)]
        return {k: value(r[cols[0]]) if len(cols) == 1 else [value(r[c]) for c in cols] for k, r in rows if k}

    fr1 = column("Table 18", 2)
    fr1["ul_23dbm"] = numbers(table(tables, "Table 18")[-1][2])[2]
    rows = table(tables, "Calibration results")
    calib, case = [], None
    for r in rows[1:]:
        case = r[0].strip() or case
        calib.append([case, r[1].strip(), [value(x) if re.search(r"\d", x) else None for x in r[2:]]])
    rules = {r[0].strip(): r[1] for r in table(tables, "Table 21")}
    both = next(p for p in paras if re.search(r"For .PDCCH-only. and .SSB or CSI-RS processing. concurrent", p))
    scaling = dict(pdsch_only=numbers(rules["PDSCH-only slot"].replace("FR1", "").replace("FR2", "")),
                   short_pucch=float(re.search(r"([\d.]+) x uplink", rules["Short PUCCH"])[1]),
                   one_ssb=float(re.search(r"is ([\d.]+) of", rules["SSB"])[1]),
                   pdcch_and_ssb=float(re.search(r"([\d.]+)x the sum", both)[1]))
    return dict(fr1=fr1, fr2=column("Table 20", 3), scaling=scaling, transition=column("Table 19", 1, 2),
                companies=[re.sub(r"\s*\[.*", "", c) for c in rows[0][2:]], calibration=calib)


def mobility(tables, paras, more):
    """Longest times that TS 38.133 allows a phone (ms). ``handover``: from
    the end of the RRC processing to the preamble in a known target cell, on
    top of one period of the synchronisation signals and one association
    period of the random access channel; ``identify``: time to find a cell
    after a radio link failure, as [ms, periods of the synchronisation
    signals], whichever is longer. ``secondary``: the same as ``handover``
    for the cell of a second base station, to add one below 6 GHz (``add``,
    first value) or above 24 GHz, and to change it within these ranges."""
    def first(pattern, where=paras):
        return int(next(m[1] for m in (re.search(pattern, p) for p in where) if m))

    row = next(r for r in table(tables, "Table 6.2.1.2.1-1") if "≥" in r[0] and r[1].strip() == "FR1")
    return dict(handover=dict(processing=first(r"Tprocessing can be up to (\d+) ms"),
                              margin=first(r"Tmargin can be up to (\d+) ms"),
                              occasion=first(r"TIU can be up to .* association period and (\d+) ms")),
                secondary=dict(add=[first(r"Tprocessing = (\d+) ms when target cell is in FR1", more),
                                    first(r"Tprocessing = (\d+) ms when target cell is in FR2", more)],
                               change=first(r"Tprocessing = (\d+) ms when source and target cells are in the same FR",
                                            more),
                               margin=first(r"Tconfig_PSCell = .* \+ (\d+) ms", more)),
                reestablishment=dict(detection=first(r"^TUE_re-establish_delay=(\d+) ms"),
                                     known=numbers(row[2]), unknown=numbers(row[3])))


def keys(tables, paras):
    fc = {}
    for clause in ("A.8", "A.9", "A.10", "A.11"):
        i = max(k for k, p in enumerate(paras) if re.match(re.escape(clause) + r"[\sA-Z]", p))
        fc[clause] = next(int(m.group(1), 16) for p in paras[i:] if (m := re.search(r"FC = 0x([0-9A-F]+)", p)))
    kinds = {r[0].strip(): int(r[1], 16) for r in table(tables, "Table A.8-1")[1:]}
    return dict(fc=fc, algorithm_type=kinds)


def rrc_delays(rows):
    want = {("RRCSetup", "RRCSetupComplete"): "setup", ("RRCReconfiguration", "RRCReconfigurationComplete"):
            "reconfiguration", ("RRCReestablishment", "RRCReestablishmentComplete"): "reestablishment",
            ("RRCResume", "RRCResumeComplete"): "resume",
            ("SecurityModeCommand", "SecurityModeComplete/SecurityModeFailure"): "security",
            ("UECapabilityEnquiry", "UECapabilityInformation"): "capability"}
    out = {}
    for r in rows:
        k = want.get(tuple(re.sub(r"\s", "", c) for c in r[1:3]))
        if k == "reconfiguration" and r[0].startswith("RRC reconfiguration (LTE/NR SCG"):
            out["secondary"] = numbers(r[3])                          # to add, change or remove a second cell group
        if k and k not in out:                                       # the first row is the plain procedure
            out[k] = numbers(r[3])
    return out


def bands(*tables) -> dict:
    """Band number -> [duplex mode, [uplink MHz], [downlink MHz]]; the FR2
    table has one column for both directions."""
    out = {}
    for rows in tables:
        for r in rows[1:]:
            m = re.fullmatch(r"n(\d+)", r[0].strip())
            mode = next((c.strip() for c in r if c.strip() in ("FDD", "TDD")), None)
            ends = [[value(x) for x in re.findall(r"[\d.]+", c)] for c in r[1:len(r) - 2]]
            if m and mode and all(len(e) == 2 for e in ends):
                out[m[1]] = [mode, ends[0], ends[-1]]
    return out


def preamble_snr(tables) -> dict:
    """Subcarrier spacing (kHz) -> format -> SNR (dB) for 1 % missed
    detection: one transmit and two receive antennas, AWGN."""
    out = {}
    for name in ("8.4.2.2-1", "8.4.2.2-2", "8.4.2.2-3", "11.4.2.2.2-1", "11.4.2.2.2-2"):
        caption = next(c for c in tables if c.startswith(f"Table {name}:"))
        scs = re.search(r"([\d.]+) kHz SCS", caption).group(1)
        rows = tables[caption]
        head = next(r for r in rows if any("Burst format" in c for c in r))
        snr = next(r for r in rows if "2" in r[:2] and "AWGN" in r)
        n = sum("Burst format" in c for c in head)
        out[scs] = {f.replace("Burst format", "").strip(): value(v) for f, v in zip(head[-n:], snr[-n:])}
    return out


def codes(rows, width) -> dict:
    """Name -> value of a table with one column per bit; the first name of a
    value counts, and rows without a complete value are left out."""
    out = {}
    for r in rows:
        c = [x.strip() for x in r]
        if len(c) > width and all(x in ("0", "1") for x in c[:width]) and c[-1]:
            v = int("".join(c[:width]), 2)
            if v not in out.values():
                out[re.sub(r" as specified.*| \(see.*", "", c[-1])] = v
    return out


def n1_additional(rows, paras) -> dict:
    """N1 of a PDSCH with additional DM-RS (UE capability 1): last column of
    Table 5.3-1, whose value at 15 kHz is given in the text."""
    usual = next(m.group(1) for m in (re.search(r"otherwise N1,0\s*=\s*(\d+)", p) for p in paras) if m)
    return {r[0].strip(): int(usual if r[2].strip() == "N1,0" else r[2]) for r in rows if r[0].strip().isdigit()}


def main():
    src = Path(sys.argv[1])
    find = lambda k: next(iter(sorted(src.rglob(k + "*.docx"))))  # noqa: E731
    t007, _ = blocks(find("24007"), text)
    t24, _ = blocks(find("24501"), text)
    t104, _ = blocks(find("38104"), text)
    t133, p133 = blocks(find("38133-j60_1_"), text)
    t211, _ = blocks(find("38211"), text)
    t214, p214 = blocks(find("38214"), text)
    t321, _ = blocks(find("38321"), text)
    t331, _ = blocks(find("38331"), text)
    t501, p501 = blocks(find("33501"), text)
    t840, p840 = blocks(find("38840"), text)
    formats = {r[0].strip(): [int(r[1]), value(r[2]), kappa(re.sub("κ", "", r[3])), kappa(re.sub("κ", "", r[4]))]
               for r in table(t211, "Table 6.3.3.1-1:")[1:]}
    rb = [[int(r[0]), value(r[1]), int(r[2]), int(r[3])] for r in table(t211, "Table 6.3.3.2-1:")[1:]]
    pusch = [[r[1].strip()[-1], (numbers(r[2]) or [0])[0], int(r[3]), int(r[4])]
             for r in table(t214, "Table 6.1.2.1.1-2:")[1:]]
    pairs = lambda rows: {r[0].strip(): int(r[1]) for r in rows[1:]}  # noqa: E731
    data = dict(
        sources=dict(nas="TS 24.007 V19.5.0 Table 11.2.3.1.1A.1; TS 24.501 V19.9.0 Tables 9.3.1, 9.7.1, 9.11.3.4.1 and "
                         "9.11.3.50.1",
                     bands="TS 38.104 V19.6.0 Tables 5.2-1, 5.2-2 and 5.4.2.1-1",
                     preamble_snr_db="TS 38.104 V19.6.0 Tables 8.4.2.2-1 to -3, 11.4.2.2.2-1 and -2",
                     prach="TS 38.211 V19.6.0 Tables 6.3.3.1-1, 6.3.3.2-1 to -4",
                     pusch="TS 38.214 V19.5.0 Tables 6.1.2.1.1-2, -4, -5",
                     n1_additional="TS 38.214 V19.5.0 Table 5.3-1 and Clause 5.3",
                     mobility_ms="TS 38.133 V19.6.0 Clauses 6.1.1.2.2, 6.2.1.2.1, 8.9.2 and 8.11",
                     mac="TS 38.321 V19.5.0 Tables 7.1-1, 7.2-1, 7.3-1, 7.3-2",
                     rrc="TS 38.331 V19.5.0 Table 12.1-1 and Clause 9.2", keys="TS 33.501 V19.7.0 Annexes A.8 to A.11",
                     rach_study="TR 37.868 V11.0.0 Tables 6.2.2.1.1, 6.2.2.1.2, 6.4.1.1.1, 6.4.1.2.1; TR 36.912 "
                                "V19.0.0 Table B.1.1.1-1; TS 36.211 V19.3.0 Tables 4.2-2, 5.7.1-2, 5.7.1-4",
                     control_latency="TR 37.910 V19.0.0 Tables 5.7.2.1-2 to -5",
                     power="TR 38.840 V16.0.0 Tables 18 to 21, Clauses 8.1.3 and 8.2"),
        nas=dict(protocol={k: v for k, v in codes([r for r in table(t007, "Table 11.2.3.1.1A.1:")
                                                                if r[-1] != "reserved"], 8).items()},
                 header=codes(table(t24, "Table 9.3.1:"), 4), message=codes(table(t24, "Table 9.7.1:"), 8),
                 identity=codes(table(t24, "Table 9.11.3.4.1:"), 3),
                 service={k: v for k, v in codes(table(t24, "Table 9.11.3.50.1:"), 4).items() if "unused" not in k}),
        bands=bands(table(t104, "Table 5.2-1:"), table(t104, "Table 5.2-2:")),
        raster_columns=["low_mhz", "high_mhz", "step_khz", "offset_mhz", "offset"],
        raster=[[*(float(x) for x in re.findall(r"[\d.]+", r[0])), *(value(c) for c in r[1:4])]
                for r in table(t104, "Table 5.4.2.1-1:")[1:]],
        prach_columns=["format", "x", "y", "subframes", "start", "slots", "per_slot", "duration"],
        prach=dict(paired=prach(table(t211, "Table 6.3.3.2-2:")), unpaired=prach(table(t211, "Table 6.3.3.2-3:")),
                   fr2=prach(table(t211, "Table 6.3.3.2-4:"))),
        prach_formats=formats, prach_blocks=rb, preamble_snr_db=preamble_snr(t104),
        pusch_default_columns=["mapping", "k2_minus_j", "start", "length"], pusch_default=pusch,
        pusch_j=pairs(table(t214, "Table 6.1.2.1.1-4:")), msg3_delta=pairs(table(t214, "Table 6.1.2.1.1-5:")),
        n1_additional=n1_additional(table(t214, "Table 5.3-1:"), p214),
        rnti={r[1].strip(): int(r[0], 16) for r in table(t321, "Table 7.1-1:")[1:] if re.fullmatch("[0-9A-F]{4}", r[0])
              and r[1].strip() != "N/A"},
        backoff_ms=[int(r[1]) for r in table(t321, "Table 7.2-1:")[1:] if r[1].strip().isdigit()],
        delta_preamble=delta_preamble(table(t321, "Table 7.3-1:"), table(t321, "Table 7.3-2:")),
        rrc_delay_ms=rrc_delays(table(t331, "Table 12.1-1:")), mobility_ms=mobility(
            t133, p133, blocks(find("38133-j60_2_"), text)[1]), keys=keys(t501, p501),
        rach_study=rach_study(find("37868"), blocks(find("36912"), text)[0], blocks(find("36211"), text)[0]),
        control_latency_columns=["pattern", "prach_symbols", "capability", "scs_khz", "mapping", "symbols", "ms"],
        control_latency=control_latency(find("37910")), power=power(t840, p840), defaults=clause_9_2(find("38331")))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in data.items()}, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
