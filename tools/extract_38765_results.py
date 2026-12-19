"""Build propagon/data/isac_38765.json from the companies' results of the
3GPP Rel-20 NR ISAC study (UAV detection by gNB monostatic sensing).

Source: R1-2601668 "Evaluation results of NR ISAC" (moderator summary,
workbook "R1-2601668 Evaluation results of NR ISAC_v035_Moderator.xlsx"),
the results that TR 38.765 V20.0.0 Clause 6.3 summarizes. Sheets
"Baseline 1" (52 dBm) and "Baseline 2" (37 dBm): one row per result from
row 4, columns A company, B tdoc, C carrier frequency (GHz), D electrical
tilt, E self-interference X (dB), F CPI (ms), G Tx beams (m x n), H TRP
selection (option 1 single, 2 multiple, 3 all), I/J/K sensing RS mapping in
time / frequency / TDD configuration, L/M sensing resource ratio options
1/2, N method, O clutter mobility, P low-power clusters, Q/R horizontal and
vertical positioning accuracy at 90 % (m), S velocity accuracy at 90 %
(m/s), T missed-detection probability, U/V false-alarm probabilities of
type 1 and 2, W whether all objectives are met, X notes. Sheet "Other
configurations" has the same results after six more assumption columns
(scenario, power, antenna configuration, targets per sector, vertical
distribution), header in row 3, data from row 5.

The entries are as typed by the companies: "4.32%", "1.645m", "- Inf",
probabilities in percent (23.05), velocity accuracy per component ("0.14
for Radial / ... / 1.41 for 3D"). Probabilities and ratios become
fractions (a value above 1 is read as a percentage), lengths metres, the
self-interference X a number or null for -Inf (not modelled), the
velocity the 3D value where given (else the first number) with its kind.
Every row also gets its TR 38.765 case (Tables 6.3-1 and 6.3-2: single or
multiple TRPs, sensing resource ratio option 1 up to 10 % or above, one
wide beam or several beams).

Usage:  python tools/extract_38765_results.py <R1-2601668 ...xlsx> [out.json]
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

BASE_COLS = dict(company=0, tdoc=1, fc=2, tilt=3, x_db=4, cpi_ms=5, beams=6, trp=7, re_time=8, re_freq=9,
                 tdd=10, ratio_1=11, ratio_2=12, method=13, clutter=14, low_power=15, h_acc=16, v_acc=17,
                 vel_acc=18, p_md=19, p_fa1=20, p_fa2=21, all_met=22, notes=23)
OTHER_EXTRA = dict(company=0, tdoc=1, scenario=2, simultaneous=3, fc=4, power=5, antenna=6, n_targets=7,
                   vertical=8)
SHEETS = (("Baseline 1", "baseline 1", 3), ("Baseline 2", "baseline 2", 3), ("Other configurations", "other", 4))


def _text(v):
    return "" if v is None else " ".join(str(v).split())


def _first_number(s):
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s.replace("..", "."))
    return float(m.group(0)) if m else None


def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = _text(v)
    if not s or s in ("-", "N/A", "NA"):
        return None
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+).*", s)
    if m:                                            # "1/7 (...)"
        return int(m.group(1)) / int(m.group(2))
    x = _first_number(s)
    if x is None:
        return None
    return x / 100.0 if "%" in s else x


def _prob(v):
    """Probability or ratio as a fraction (a value above 1 is a percentage)."""
    x = _num(v)
    if x is None:
        return None
    return x / 100.0 if x > 1.0 else x


def _x_db(v):
    s = _text(v).lower().replace(" ", "")
    if s in ("-inf", "inf", "-infinity"):
        return None, True
    x = _num(v)
    return x, x is not None


def _tilt(v):
    s = _text(v).lower()
    if "2" in s or "102" in s:
        return "option2"
    if "1" in s or "no" in s:
        return "option1"
    return None


def _beams(v):
    m = re.match(r"\s*(\d+)\s*[xX*]\s*(\d+)", _text(v))
    return f"{m.group(1)}x{m.group(2)}" if m else None


def _trp(v):
    m = re.search(r"([123])", _text(v))
    return int(m.group(1)) if m else None


def _yes(v):
    s = _text(v).lower()
    return True if s.startswith("y") else (False if s.startswith("n") else None)


def _velocity(v):
    """(value, kind): the 3D value if given, else the first number."""
    s = _text(v)
    if not s:
        return None, None
    parts = re.findall(r"([-+]?\d*\.?\d+)\s*(?:m/s)?\s*(?:for\s+([A-Za-z0-9]+))?", s)
    vals = {(k or "").lower(): float(x) for x, k in parts if x}
    if "3d" in vals:
        return vals["3d"], "3D"
    if not vals:
        return None, None
    k, x = next(iter(vals.items()))
    return x, ("radial" if k.startswith("radial") else (k or None))


def case_of(row):
    """TR 38.765 Table 6.3-1 / 6.3-2 case of a baseline result."""
    if row["sheet"] not in ("baseline 1", "baseline 2"):
        return None
    b = 1 if row["sheet"] == "baseline 1" else 2
    multi = row["trp_selection"] in (2, 3)
    big = row["ratio_1"] is not None and row["ratio_1"] > 0.10
    wide = row["beams"] in (None, "1x1")
    k = (3 if big else (1 if wide else 2)) if multi else (6 if big else (4 if wide else 5))
    return f"{b}-{k}"


def read_rows(ws, sheet, first, cols):
    out = []
    for r, row in enumerate(ws.iter_rows(min_row=first + 1, values_only=True), start=first + 1):
        row = list(row) + [None] * 40
        company = _text(row[cols["company"]])
        if not company or company.lower().startswith("company"):
            continue
        g = lambda k: row[cols[k]]
        x, known = _x_db(g("x_db"))
        vel, kind = _velocity(g("vel_acc"))
        d = dict(sheet=sheet, row=r, company=company, tdoc=_text(g("tdoc")), fc_ghz=_num(g("fc")),
                 tilt=_tilt(g("tilt")), si_x_db=x, si_modelled=bool(known), cpi_ms=_num(g("cpi_ms")),
                 beams=_beams(g("beams")), beams_text=_text(g("beams")), trp_selection=_trp(g("trp")),
                 re_time=_text(g("re_time")), re_freq=_text(g("re_freq")), tdd=_text(g("tdd")),
                 ratio_1=_prob(g("ratio_1")), ratio_2=_prob(g("ratio_2")), method=_text(g("method")),
                 clutter_mobility=_yes(g("clutter")), low_power_clusters=_yes(g("low_power")),
                 h_acc=_num(g("h_acc")), v_acc=_num(g("v_acc")), vel_acc=vel, vel_kind=kind,
                 vel_text=_text(g("vel_acc")), p_md=_prob(g("p_md")), p_fa1=_prob(g("p_fa1")),
                 p_fa2=_prob(g("p_fa2")), all_met=_yes(g("all_met")), notes=_text(g("notes")))
        if "scenario" in cols:
            d.update(scenario=_text(g("scenario")), power_dbm=_num(g("power")), antenna=_text(g("antenna")),
                     n_targets=_text(g("n_targets")), vertical=_text(g("vertical")))
        if all(d[k] is None for k in ("h_acc", "v_acc", "p_md", "p_fa2")):
            continue
        d["case"] = case_of(d)
        out.append({k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in d.items()})
    return out


def main(argv):
    import openpyxl
    if len(argv) < 2:
        print(__doc__)
        return 2
    src = argv[1]
    out = argv[2] if len(argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "propagon", "data",
                                                     "isac_38765.json")
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    rows = []
    for name, key, header in SHEETS:
        ws = wb[name]
        if key == "other":
            cols = dict(OTHER_EXTRA)
            cols.update({k: v + 6 for k, v in BASE_COLS.items() if k not in ("company", "tdoc", "fc")})
        else:
            cols = BASE_COLS
        rows += read_rows(ws, key, header, cols)
    cases = {}
    for r in rows:
        if r["case"]:
            cases.setdefault(r["case"], []).append(r["company"])
    doc = dict(source="R1-2601668 Evaluation results of NR ISAC (moderator summary v035), the results "
                      "summarized in 3GPP TR 38.765 V20.0.0 Clause 6.3 (UAV, gNB monostatic sensing)",
               objectives=dict(p_md=0.05, p_fa1=0.05, p_fa2=0.05, h_acc=10.0, v_acc=10.0, vel_acc=5.0),
               cases={k: dict(n_results=len(v), n_sources=len(set(v))) for k, v in sorted(cases.items())},
               results=rows)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"{len(rows)} results -> {out}")
    for k, v in sorted(cases.items()):
        print(f"  case {k}: {len(v)} results from {len(set(v))} sources")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
