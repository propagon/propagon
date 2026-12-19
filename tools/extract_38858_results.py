"""Build propagon/data/duplex_38858_sbfd.json from the SBFD system-level
results of the companies in TR 38.858 (NR duplex evolution).

Source: 3GPP TR 38.858 V18.2.0 Annex B.2 (SBFD deployment case 1), the
evaluation workbook "SBFD-Case1-v095_Samsung2_MTK2.xlsx" that the annex
attaches. Each results sheet ("Urban Macro (FR1)", "Indoor office (FR1)",
...) has one column per company result: rows 2-4 company, Tdoc and
description; rows 6-37 the assumptions (SBFD alternative in row 13,
traffic assignment row 26, packet sizes row 27, load row 28, ...); rows
38-49 resource utilization and unfinished packets of legacy TDD and SBFD;
rows 50-89 the gains of SBFD over legacy TDD (UPT: positive is better;
latency: negative is better) and rows 90-169 the absolute values. The
JSON keeps the two FR1 sheets that match Propagon's TR 38.858 layouts
(urban macro and indoor office) and, for every result, the Average-UPT
and the packet latency (the recommended and baseline metrics) as mean /
5 % / 50 % / 95 % gain and legacy-TDD value, the Type-2 resource
utilization, the resource ratios and the main assumptions, in compact
rows (see the "layout" entry of the file).

The rows are found by their labels (column E for the assumptions,
column B for the result blocks, whose sub-labels are checked), since the
sheets differ in layout; sheets that do not match are left out. Gains are fractions (0.35 =
+35 %), UPT in Mbit/s, latency in ms, as in the workbook; text entries such
as "43.44%" become 0.4344.

Usage:  python tools/extract_38858_results.py <SBFD-Case1-v095_Samsung2_MTK2.xlsx> [out.json]
"""
from __future__ import annotations

import json
import os
import re
import sys

SHEETS = {"Urban Macro (FR1)": "UMa-FR1", "Indoor office (FR1)": "InH-FR1",
          "Indoor office (FR2-1)": "InH-FR2", "Dense Urban Macro (FR2-1)": "DenseUrban-FR2",
          "Dense Urban Macro layer (FR1)": "DenseUrban-FR1"}
FIRST_COL = 7                     # 0-based column H: first company column
# assumption rows, found by the label in column E (start of the text)
ASSUMPTIONS = {"ue_distribution": "UE distribution", "alpha_si": "gNB self-interference",
               "co_site": "Co-site inter-sector", "bs_ics": "BS ICS", "ue_ics": "UE ICS",
               "bs_nf": "BS noise figure", "slot_config": "SBFD slot configuration",
               "subbands": "SBFD Subband configuration", "guard_symbols": "Guard symbols",
               "bs_power": "BS transmit power for legacy TDD", "sbfd_power": "BS transmit power for SBFD",
               "sbfd_antenna": "BS antenna configuration for SBFD", "traffic_option": "DL/UL traffic assignment",
               "packet_option": "DL/UL FTP packet size", "load_option": "DL/UL traffic load",
               "gnb_gnb_channel": "gNB-gNB", "ue_ue_channel": "UE-UE", "power_control": "Open loop power control",
               "scheme": "Transmission scheme"}
REQUIRED = ("slot_config", "traffic_option", "packet_option", "load_option")
TEXT_FIELDS = ("co_site", "bs_nf", "bs_power", "sbfd_antenna", "gnb_gnb_channel", "ue_ue_channel",
               "power_control", "scheme")
RATIOS = {"tdd_ul": "UL resource ratio per TDD period for legacy TDD",
          "tdd_dl": "DL resource ratio per TDD period for legacy TDD",
          "sbfd_ul": "UL resource ratio per TDD period for SBFD",
          "sbfd_dl": "DL resource ratio per TDD period for SBFD"}
STATS = ("mean", "p5", "p50", "p95")
# result blocks: the label of column B that starts the block, and the rows (offsets) of its items;
# every item is 4 rows (mean, 5 %, 50 %, 95 %)
UPT_ITEMS = {"dl_upt": 0, "ul_upt": 12}                 # Average-UPT (the recommended metric)
LAT_ITEMS = {"dl_latency": 0, "ul_latency": 8}          # packet latency (the baseline metric)
UPT_CHECK, LAT_CHECK = 12, 8                            # offset of the UL item, checked by its label
BLOCKS = [("gain", "UPT gain of SBFD", UPT_ITEMS, ("DL-UPT", "UL-UPT")),
          ("gain", "Latency gain of SBFD", LAT_ITEMS, ("DL-Latency", "UL-Latency")),
          ("tdd", "UPT of legacy TDD", UPT_ITEMS, ("DL-UPT", "UL-UPT")),
          ("sbfd", "UPT of SBFD", UPT_ITEMS, ("DL-UPT", "UL-UPT")),
          ("tdd", "Latency of legacy TDD", LAT_ITEMS, ("DL-Latency", "UL-Latency")),
          ("sbfd", "Latency of SBFD", LAT_ITEMS, ("DL-Latency", "UL-Latency"))]
LOADS = {1: "low", 2: "medium", 3: "high"}


def _text(v):
    return "" if v is None else " ".join(str(v).split())


def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(f"{float(v):.5g}")
    s = str(v).strip().replace(",", "")
    m = re.fullmatch(r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%?)", s)
    if not m:
        return None
    x = float(m.group(1))
    return float(f"{(x / 100 if m.group(2) else x):.5g}")


def _option(v):
    m = re.search(r"option\s*(\d)", _text(v), re.I)
    return int(m.group(1)) if m else None


def _alt(v, desc):
    m = re.search(r"alt\.?\s*(\d)", _text(v), re.I) or re.search(r"alt\.?\s*(\d)", _text(desc), re.I)
    if m:
        return int(m.group(1))
    t = (_text(v) + " " + _text(desc)).upper()
    for pat, a in (("DXXXU", 1), ("XXXXU", 2), ("XXXXX", 4)):
        if pat in t:
            return a
    return None


def _load(v, desc):
    o = _option(v)
    if o in LOADS:
        return LOADS[o]
    t = (_text(v) + " " + _text(desc)).lower()
    for k in ("low", "medium", "high"):
        if k in t:
            return k
    return "medium" if "mid" in t else None


def read_sheet(ws):
    rows = list(ws.iter_rows(min_row=1, max_row=200, values_only=True))

    def cell(r, c):
        row = rows[r - 1] if 0 < r <= len(rows) else ()
        return row[c] if c < len(row) else None

    def find(col, label, start=1):
        for r in range(start, len(rows) + 1):
            t = _text(cell(r, col))
            if t == label or (len(label) > 6 and t.startswith(label)):
                return r
        return None

    a_rows = {}
    for k, lab in ASSUMPTIONS.items():
        r = find(4, lab)
        if r is None and k in REQUIRED:
            raise ValueError(f"{ws.title}: no row {lab!r} in column E")
        if r is not None:
            a_rows[k] = r
    r_rat = {k: find(4, lab) for k, lab in RATIOS.items()}
    r_ru = None
    for r in range(1, len(rows) + 1):
        if _text(cell(r, 2)) == "Legacy TDD" and _text(cell(r, 4)) == "Type-1 RU":
            r_ru = r
            break
    if r_ru is None or _text(cell(r_ru + 6, 2)) != "SBFD":
        raise ValueError(f"{ws.title}: no RU block (Legacy TDD / Type-1 RU ... SBFD)")
    blocks = []
    for blk, lab, items, sub in BLOCKS:
        r0 = find(1, lab)
        if r0 is None:
            raise ValueError(f"{ws.title}: no block {lab!r} in column B")
        ul = UPT_CHECK if items is UPT_ITEMS else LAT_CHECK
        if not (_text(cell(r0, 2)) == sub[0] and _text(cell(r0 + ul, 2)) == sub[1]
                and _text(cell(r0, 4)).startswith("Mean")):
            raise ValueError(f"{ws.title}: block {lab!r} at row {r0} does not have the expected layout")
        blocks.append((blk, r0, items))
    ncol = max(len(r) for r in rows)
    out = []
    for c in range(FIRST_COL, ncol):
        company = _text(cell(2, c))
        if not company:
            continue
        col = dict(company=company, tdoc=_text(cell(3, c))[:40], description=_text(cell(4, c))[:80], column=c + 1)
        a = {k: _text(cell(r, c)) for k, r in a_rows.items()}
        col["alt"] = _alt(a["slot_config"], col["description"])
        col["load"] = _load(a["load_option"], col["description"])
        col["packet"] = _option(a["packet_option"])
        col["traffic"] = _option(a["traffic_option"])
        col["assumptions"] = {k: a[k][:60] for k in TEXT_FIELDS if a.get(k)}
        col["ratios"] = {k: _num(cell(r, c)) for k, r in r_rat.items() if r is not None}
        col["ru"] = {k: dict(type1=_num(cell(r_ru + off, c)), type2=_num(cell(r_ru + off + 1, c)),
                             unfinished=_num(cell(r_ru + off + 2, c)))
                     for k, off in (("tdd_dl", 0), ("tdd_ul", 3), ("sbfd_dl", 6), ("sbfd_ul", 9))}
        for blk in ("gain", "tdd", "sbfd"):
            col[blk] = {}
        for blk, r0, items in blocks:
            for name, off in items.items():
                vals = {s: _num(cell(r0 + off + i, c)) for i, s in enumerate(STATS)}
                if any(v is not None for v in vals.values()):
                    col[blk][name] = vals
        if not any(col[b] for b in ("gain", "tdd", "sbfd")):
            continue
        out.append(col)
    return out


KEEP = ("UMa-FR1", "InH-FR1")      # the FR1 sheets that match Propagon's 38.858 layouts
METRICS = ("dl_upt", "ul_upt", "dl_latency", "ul_latency")
RU_KEYS = ("tdd_dl", "tdd_ul", "sbfd_dl", "sbfd_ul")
RATIO_KEYS = ("tdd_dl", "tdd_ul", "sbfd_dl", "sbfd_ul")


def _sig(v, n=4):
    """Round to n significant digits (None stays None)."""
    if v is None:
        return None
    return float(f"{v:.{n}g}")


def compact(key, sheet):
    """One sheet as compact rows: company and assumption tables, and one list per result."""
    cols = sheet["columns"]
    companies = sorted({c["company"] for c in cols})
    assumptions = []
    rows = []
    for c in cols:
        a = c.get("assumptions") or {}
        a = {k: v[:40] for k, v in sorted(a.items())}
        if a not in assumptions:
            assumptions.append(a)
        row = [companies.index(c["company"]), c["alt"], c["load"], c["packet"], c["traffic"],
               assumptions.index(a),
               [_sig(c["ratios"].get(k)) for k in RATIO_KEYS],
               [_sig((c["ru"].get(k) or {}).get("type2")) for k in RU_KEYS]]
        for blk in ("gain", "tdd"):
            row.append([[_sig((c[blk].get(m) or {}).get(s)) for s in STATS] for m in METRICS])
        rows.append(row)
    return dict(sheet=sheet["sheet"], companies=companies, assumptions=assumptions, results=rows)


def main(src, dst, keep=KEEP):
    import openpyxl
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        if ws.title not in SHEETS or SHEETS[ws.title] not in keep:
            continue
        try:
            cols = read_sheet(ws)
        except ValueError as e:
            print(f"skipped: {e}")
            continue
        key = SHEETS[ws.title]
        sheets[key] = compact(key, dict(sheet=ws.title, columns=cols))
        comps = sorted({c["company"] for c in cols})
        print(f"{ws.title:32s} -> {key:15s} {len(cols):3d} results from {len(comps)} companies")
    doc = {
        "source": ("3GPP TR 38.858 V18.2.0 Annex B.2 (SBFD deployment case 1), workbook "
                   "SBFD-Case1-v095_Samsung2_MTK2.xlsx: every company's system-level results"),
        "units": {"gain": "fraction (SBFD / legacy TDD - 1)", "upt": "Mbit/s", "latency": "ms",
                  "ru": "fraction"},
        "loads": "low: legacy TDD Type-2 RU < 10 %, medium: 20-40 %, high: >= 50 % (TR 38.858 Table A.6-1)",
        "packets": {"1": "4 Kbytes DL / 1 Kbyte UL", "2": "0.5 Mbytes DL / 0.125 Mbytes UL", "3": "1 Kbyte",
                    "4": "0.1 Mbytes", "5": "0.5 Mbytes", "6": "2 Mbytes"},
        "layout": {"result": ["company", "alt", "load", "packet", "traffic", "assumptions", "ratios", "ru_type2",
                              "gain", "tdd"],
                   "ratios": list(RATIO_KEYS), "ru_type2": list(RU_KEYS), "metrics": list(METRICS),
                   "stats": list(STATS),
                   "note": ("gain and tdd are [metric][stat]; the SBFD values are tdd * (1 + gain). "
                            "alt is the comparison alternative of TR 38.858 Table A.7-1 (1 DXXXU vs DDDSU, "
                            "2 XXXXU vs DDDSU, 3 XXXXU vs DDSUU, 4 XXXXX vs DDDSU), None if the "
                            "column does not say")},
        "sheets": sheets,
    }
    with open(dst, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"wrote {dst}: {os.path.getsize(dst) / 1e3:.0f} kB")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "propagon", "data", "duplex_38858_sbfd.json")
    main(sys.argv[1], out)
