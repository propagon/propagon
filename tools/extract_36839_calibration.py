"""Build propagon/data/mobility_36839.json from 3GPP TR 36.839 and the RAN2
calibration workbooks behind it.

Sources (all public on www.3gpp.org):

* TR 36.839 V11.1.0, "Mobility enhancements in heterogeneous networks"
  (https://www.3gpp.org/ftp/Specs/archive/36_series/36.839/36839-b10.zip,
  a .doc; convert it to .docx with LibreOffice first). Tables 5.2.1.3.1 (RLF
  parameters), 5.2.3.1 (radio configuration), 5.2.4.1 (mobility parameters),
  5.3.2.1 (the five calibration parameter sets) and the company averages of
  Tables 5.5.1.1.1, 5.5.1.2.1, 5.5.1.3.1 (hotspot) and 5.5.2.1.1, 5.5.2.2.1,
  5.5.2.3.1 (large area).
* R2-116122 (RAN2 #76), attachment "Hetnet Mobility Hotspot Calibration
  Results" (.xls; convert to .xlsx): every company's hotspot results, sheets
  "RLFs", "HO Failures" and "Ping-pong rate" (company x state x speed x set).
* R2-121706 (RAN2 #77bis), attachment "LargeArea Calibration Results v2"
  (.xlsx): every company's large-area results, sheets "RLFs",
  "HO Performance" (with each company's modelling notes) and "Short ToS".

A company whose whole block in a hotspot sheet is zero reported no data
there: the workbook's own "Average" rows leave such companies out, and so
does this extractor (the computed HOF and ping-pong means are checked against
those rows). Zero RLF counts are results, so every company's RLF block is
kept; the RLF sheet's AVERAGE formulas reference rows that leave out
different companies per state, so the TR's published RLF averages are kept
as they are and not recomputed.

Usage:
  python tools/extract_36839_calibration.py 36839-b10.docx \\
      R2-116122_attachment.xlsx R2-121706_attachment.xlsx [out.json]
"""
from __future__ import annotations

import json
import re
import sys

import docx
import numpy as np
import openpyxl
from docx.table import Table

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
SPEEDS = [3, 30, 60, 120]
SETS = 5
TYPES = ["macro-pico", "pico-macro", "macro-macro", "pico-pico", "overall"]

#: one spelling per company across the sheets
NAMES = {"nokia/nokia siemens": "Nokia Siemens Networks", "nsn": "Nokia Siemens Networks",
         "renesas": "Renesas", "huawei": "Huawei", "hw": "Huawei",
         "alu": "Alcatel-Lucent", "alcatel-lucent": "Alcatel-Lucent",
         "ericsson": "Ericsson", "ericssion": "Ericsson", "new postcom": "New Postcom",
         "zte": "ZTE", "research in motion": "RIM", "rim": "RIM",
         "qualcomm incorporated": "Qualcomm", "qualcomm": "Qualcomm", "qc": "Qualcomm",
         "mediatek": "MediaTek", "mtk": "MediaTek", "interdigital": "InterDigital",
         "samsung": "Samsung", "samsunng": "Samsung", "intel": "Intel",
         "sumitomo": "Sumitomo", "catt": "CATT", "potevio": "Potevio"}


def company(name) -> str:
    key = str(name).strip().lower()
    if key not in NAMES:
        raise SystemExit(f"unknown company name {name!r}")
    return NAMES[key]


def text(el):
    return "".join(t.text for t in el.iter() if t.tag in (W + "t", M + "t") and t.text).strip()


def tr_tables(path):
    """Every table of the TR that follows a 'Table x.y:' caption, as rows of cell texts."""
    doc = docx.Document(path)
    out, last = {}, None
    for el in doc.element.body.iterchildren():
        if el.tag == W + "p":
            t = text(el)
            if t:
                last = t
        elif el.tag == W + "tbl" and last:
            m = re.match(r"Table ([0-9.]+)[:\s]", last)
            if m and m.group(1) not in out:
                out[m.group(1)] = [[c.text.strip() for c in r.cells] for r in Table(el, doc).rows]
    return out


def num(v) -> float:
    s = str(v).strip().replace("\u2013", "-").replace("\u2212", "-")
    s = re.sub(r"\s*(dB|ms|s)$", "", s)
    return float(s)


# --------------------------------------------------------------------------- #
# TR 36.839 tables
# --------------------------------------------------------------------------- #

def parse_sets(rows):
    """Table 5.3.2.1: TTT, a3-offset, L1-to-L3 period and L3 filter coefficient per set."""
    hdr = rows[0]
    if not hdr[0].startswith("Profile") or hdr[1:6] != [f"Set {k}" for k in range(1, 6)]:
        raise SystemExit(f"Table 5.3.2.1 header changed: {hdr}")
    keys = {"Cell Loading": "load_pct", "TTT": "ttt_ms", "A3 offset": "a3_offset_db",
            "L1 to L3 period": "l1_to_l3_ms", "RSRP L3 Filter K": "filter_k"}
    out = {str(k): {} for k in range(1, 6)}
    for r in rows[1:]:
        for prefix, key in keys.items():
            if r[0].startswith(prefix):
                for k in range(5):
                    v = num(r[k + 1])
                    out[str(k + 1)][key] = int(v) if key in ("ttt_ms", "filter_k", "l1_to_l3_ms", "load_pct") else v
            elif r[0].startswith("UE speed"):
                speeds = sorted(int(s) for s in re.findall(r"\d+", r[1]))
                if speeds != SPEEDS:
                    raise SystemExit(f"Table 5.3.2.1 speeds changed: {r[1]}")
    for k, s in out.items():
        if set(s) != set(keys.values()):
            raise SystemExit(f"Table 5.3.2.1 set {k} incomplete: {s}")
    return out


def parse_rlf_params(rows):
    """Table 5.2.1.3.1: Qout, Qin, T310, N310, N311."""
    d = {r[0].strip(): r[1].strip() for r in rows[1:]}
    out = dict(q_out_db=num(d["Qout"]), q_in_db=num(d["Qin"]), n310=int(num(d["N310"])),
               n311=int(num(d["N311"])))
    m = re.match(r"([\d.]+)\s*s", d["T310"])
    out["t310_s"] = float(m.group(1))
    out["t311"] = d["T311"]
    return out


def parse_hotspot_avg(rows, has_state=True):
    """Tables 5.5.1.1.1 / 5.5.1.2.1 / 5.5.1.3.1: {state: [[set1..5] per speed]}."""
    out = {}
    for r in rows[1:]:
        if has_state:
            state, speed, vals = r[1].strip().lower(), int(r[2]), r[3:8]
        else:
            state, speed, vals = "all", int(r[1]), r[2:7]
        out.setdefault(state, {})[speed] = [num(v) for v in vals]
    return {st: [d[s] for s in SPEEDS] for st, d in out.items()}


def parse_large_rlf(rows):
    """Table 5.5.2.1.1: RLF/UE/s per state for HetNet and macro only."""
    hdr = [h.strip() for h in rows[0]]
    keys = {"State 1": "state1", "State 2_Normal": "state2_normal", "State 2_HOF": "state2_hof",
            "Overall": "overall"}
    out = {}
    for r in rows[1:]:
        tag = "hetnet" if "HetNet" in r[0] else "macro_only"
        out[tag] = {keys[h]: num(v) for h, v in zip(hdr[1:], r[1:]) if h in keys}
    return out


def parse_large_ho(rows):
    """Table 5.5.2.2.1: HOFs/UE/s, HOF rate and successful HOs/UE/s per HO type."""
    out = {"hetnet": {}, "macro_only": {}}
    metric = {"HOFs/UE/s": "hof_per_ue_s", "HO failure rate [%]": "hof_rate_pct",
              "Successful HOs/UE/s": "ho_per_ue_s"}
    for r in rows[2:]:
        state = r[0].strip().lower()
        state = "total" if state in ("total", "overall") else f"state{int(num(state))}"
        key = metric[r[1].strip()]
        vals = [num(v) for v in r[2:8]]
        out["hetnet"].setdefault(key, {})[state] = dict(zip(TYPES, vals[:5]))
        out["macro_only"].setdefault(key, {})[state] = {"macro-macro": vals[5]}
    return out


def parse_large_tos(rows):
    out = {}
    for r in rows[1:]:
        key = "short_tos_rate_pct" if "rate" in r[0] else "short_tos_per_ue_s"
        out[key] = {"hetnet": num(r[1]), "macro_only": num(r[2])}
    return out


# --------------------------------------------------------------------------- #
# Workbooks
# --------------------------------------------------------------------------- #

def _rows(ws):
    return [list(r) for r in ws.iter_rows(values_only=True)]


def hotspot_sheet(ws, with_state=True):
    """Company blocks of a hotspot sheet -> {company: {state: [[5 sets] x 4 speeds]}},
    plus the sheet's average rows."""
    data, avg = {}, {}
    comp = state = None
    target = data
    for r in _rows(ws)[2:]:
        if r[0] is not None:
            name = str(r[0]).strip()
            if name.lower().startswith(("average", "total average")):
                target, comp = avg, "average"
            else:
                target, comp = data, company(name)
        if with_state and r[1] is not None:
            state = str(r[1]).strip().lower()
        if not with_state:
            state = "all"
        sp = r[2] if with_state else r[1]
        vals = r[3:8] if with_state else r[2:7]
        if comp is None or sp is None or not isinstance(sp, (int, float)) or any(v is None for v in vals):
            continue
        blk = target.setdefault(comp, {}).setdefault(state, {})
        blk[int(sp)] = [float(v) for v in vals]
    def tidy(d):
        return {st: [blk[s] for s in SPEEDS] for st, blk in d.items()}
    return {c: tidy(v) for c, v in data.items()}, tidy(avg["average"])


def reported(blocks: dict) -> bool:
    return any(np.any(np.asarray(v) != 0) for v in blocks.values())


def check_mean(name, companies, average, state, tol):
    vals = np.array([c[state] for c in companies.values()])
    mean = vals.mean(axis=0)
    err = np.max(np.abs(mean - np.asarray(average[state])))
    if err > tol:
        raise SystemExit(f"{name} {state}: company mean differs from the sheet average by {err:.3g}")
    return float(err)


def large_area(wb):
    ws = wb["HO Performance"]
    rows = _rows(ws)
    metric = {"HOFs/UE/s": "hof_per_ue_s", "HO failure rate [%]": "hof_rate_pct",
              "Successful HOs/UE/s": "ho_per_ue_s"}
    comps, notes = {}, {}
    comp = state = None
    for r in rows[2:]:
        if r[3] == "Handover performance in HetNets" or (r[0] is not None and str(r[0]).startswith("Averaged")):
            break
        if r[0] is not None:
            comp = company(r[0])
            if r[9]:
                notes[comp] = " ".join(str(r[9]).split())
        if r[1] is not None:
            state = str(r[1]).strip().lower()
            state = "total" if state in ("total", "overall") else f"state{int(state)}"
        if comp is None or r[2] is None or str(r[2]).strip() not in metric:
            continue
        key = metric[str(r[2]).strip()]
        vals = [float(v) for v in r[3:9]]
        c = comps.setdefault(comp, {"hetnet": {}, "macro_only": {}})
        c["hetnet"].setdefault(key, {})[state] = dict(zip(TYPES, vals[:5]))
        c["macro_only"].setdefault(key, {})[state] = {"macro-macro": vals[5]}
    # summary table "Total HOF(%) in HetNets": the companies' total HOF rates
    total_rate, avg_rate = {}, None
    in_tbl = False
    for r in rows:
        if r[3] == "Total HOF(%) in HetNets":
            in_tbl = True
            continue
        if in_tbl:
            if r[2] is None or r[2] == "Company":
                if total_rate:
                    break
                continue
            if str(r[2]).strip().lower() == "averaged":
                avg_rate = [float(v) for v in r[3:9]]
                break
            total_rate[company(r[2])] = [float(v) for v in r[3:9]]
    for c, v in total_rate.items():
        comps[c]["hetnet"].setdefault("hof_rate_pct", {})["total"] = dict(zip(TYPES, v[:5]))
        comps[c]["macro_only"].setdefault("hof_rate_pct", {})["total"] = {"macro-macro": v[5]}
    mean = np.mean([total_rate[c] for c in total_rate], axis=0)
    if np.max(np.abs(mean - avg_rate)) > 1e-3:
        raise SystemExit("large area HOF rate: company mean differs from the sheet average")
    # short time of stay
    tos = {}
    ws = wb["Short ToS"]
    key = None
    for r in _rows(ws):
        if r[0] is None:
            continue
        s = str(r[0]).strip()
        if s.startswith("Short ToS rate"):
            key = "short_tos_rate_pct"
        elif s.startswith("Short ToS/UE/s"):
            key = "short_tos_per_ue_s"
        elif s in ("Company",) or key is None:
            continue
        elif s.lower().startswith("averaged"):
            tos.setdefault("average", {})[key] = {"hetnet": float(r[1]), "macro_only": float(r[2])}
        else:
            tos.setdefault(company(s), {})[key] = {"hetnet": float(r[1]), "macro_only": float(r[2])}
    # radio link failures
    rlf = {}
    ws = wb["RLFs"]
    tag = None
    for r in _rows(ws):
        if r[1] is not None and "HetNet" in str(r[1]):
            tag = "hetnet"
            continue
        if r[1] is not None and "macro" in str(r[1]).lower():
            tag = "macro_only"
            continue
        if r[0] is None or str(r[0]).strip() == "Company" or tag is None:
            continue
        s = str(r[0]).strip()
        vals = dict(zip(["state1", "state2_normal", "state2_hof", "overall"], [float(v) for v in r[1:5]]))
        name = "average" if s.lower().startswith("average") else company(s)
        rlf.setdefault(name, {})[tag] = vals
    for c in comps:
        comps[c]["short_tos"] = {k: v for k, v in tos[c].items()}
        comps[c]["rlf_per_ue_s"] = rlf[c]
    return comps, notes, dict(short_tos=tos["average"], rlf_per_ue_s=rlf["average"], hof_rate_pct=dict(
        hetnet=dict(zip(TYPES, avg_rate[:5])), macro_only={"macro-macro": avg_rate[5]}))


def main(tr_path, hot_path, large_path, out):
    t = tr_tables(tr_path)
    sets = parse_sets(t["5.3.2.1"])
    rlf_par = parse_rlf_params(t["5.2.1.3.1"])
    mob = {r[0].strip(): " ".join(r[1].split()) for r in t["5.2.4.1"][1:]}
    radio = {r[0].strip(): {"macro": " ".join(r[1].split()), "pico": " ".join(r[2].split())}
             for r in t["5.2.3.1"][1:]}
    tr_hot = dict(rlf_per_ue_s=parse_hotspot_avg(t["5.5.1.1.1"]),
                  hof_rate_pct=parse_hotspot_avg(t["5.5.1.2.1"]),
                  pingpong_rate_pct=parse_hotspot_avg(t["5.5.1.3.1"], has_state=False)["all"])
    tr_large = dict(rlf_per_ue_s=parse_large_rlf(t["5.5.2.1.1"]), ho=parse_large_ho(t["5.5.2.2.1"]),
                    **parse_large_tos(t["5.5.2.3.1"]))

    wb = openpyxl.load_workbook(hot_path, data_only=True)
    hot = {}
    checks = {}
    for sheet, key, with_state in (("HO Failures", "hof_rate_pct", True),
                                   ("Ping-pong rate", "pingpong_rate_pct", False),
                                   ("RLFs", "rlf_per_ue_s", True)):
        comps, avg = hotspot_sheet(wb[sheet], with_state)
        if key == "rlf_per_ue_s":
            kept = comps   # zero RLF counts are results (see the workbook comments), not missing data
        else:
            kept = {c: v for c, v in comps.items() if reported(v)}
        # the RLF sheet's AVERAGE formulas point at rows that are not every company's
        # state-1 / state-2 rows (they leave out different companies per state), so only
        # the HOF and ping-pong averages can be checked against the company means
        for st in avg if key != "rlf_per_ue_s" else ():
            checks[f"hotspot {key} {st}"] = check_mean(sheet, kept, avg, st, 1e-3)
        hot[key] = dict(average=avg, companies=kept,
                        no_data=sorted(set(comps) - set(kept)))
    comps, notes, avg = large_area(openpyxl.load_workbook(large_path, data_only=True))
    data = dict(
        source=dict(
            tr="3GPP TR 36.839 V11.1.0 (2012-12), Mobility enhancements in heterogeneous networks",
            tr_url="https://www.3gpp.org/ftp/Specs/archive/36_series/36.839/36839-b10.zip",
            hotspot="R2-116122 (RAN2 #76), Hetnet Mobility Hotspot Calibration Results, attachment",
            hotspot_url="https://www.3gpp.org/ftp/tsg_ran/WG2_RL2/TSGR2_76/Docs/R2-116122.zip",
            large_area="R2-121706 (RAN2 #77bis), Large Area Calibration Results v2, attachment",
            large_area_url="https://www.3gpp.org/ftp/tsg_ran/WG2_RL2/TSGR2_77bis/Docs/R2-121706.zip",
            note="Hotspot companies whose whole block is zero reported no data (no_data); "
                 "the workbook averages leave them out. Large-area averages are means of the "
                 "16 companies' values (HOF rate: mean of the companies' rates)."),
        speeds_kmh=SPEEDS, ho_types=TYPES, sets=sets, rlf=rlf_par,
        mobility_parameters=mob, radio_parameters=radio,
        hotspot=dict(tr_tables=tr_hot, **hot),
        large_area=dict(tr_tables=tr_large, companies=comps, workbook_average=avg, company_notes=notes),
        checks=checks)
    with open(out, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=False)
        fh.write("\n")
    print(f"wrote {out}: sets {list(sets)}, hotspot companies "
          f"{ {k: len(v['companies']) for k, v in hot.items()} }, large-area companies {len(comps)}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:4], sys.argv[4] if len(sys.argv) > 4 else "propagon/data/mobility_36839.json")
