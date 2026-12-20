"""Build propagon/data/nes_38864.json from 3GPP TR 38.864 (study on network
energy savings for NR).

Source: 3GPP TR 38.864 V18.1.0 (2023-03), 38864-i10.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.864/38864-i10.zip.

The JSON holds

* ``power_model``: the BS energy consumption model of clause 5.1, read
  from Tables 5.1-1 (reference configurations, Sets 1-3), 5.1-3 (relative
  power P of the five power states for BS Categories 1 and 2), 5.1-4
  (total transition time T of light and deep sleep) and 5.1-5 (additional
  transition energy E, relative power times ms). Cells that the report
  merges across the three sets (light and deep sleep) are repeated per set.
* ``cases``: one entry per company result that Propagon reproduces, with
  the configuration read from the row (technique, BS category, load
  scenario and resource utilization when the row gives it, the parameter
  of the technique), the ES gain and, where the row gives it, the UPT loss
  (fractions). The rows are chosen here (static techniques in reference
  configuration Set 1 with a stated FR1 baseline; dynamic schemes and
  rows whose baseline includes UE C-DRX are left out); the values are
  parsed from the row text.
* ``tables``: the company results of the clause 6 tables that Propagon
  compares with (every row as the report prints it: company, scheme,
  category, load, gain and the free-text columns), keyed by the table
  number, e.g. ``"6.1.1.2-3"``. The company name of a row is carried down
  from the row above when the report leaves it empty.

Usage:  python tools/extract_38864.py <38864-i10.docx> [out.json]
"""
from __future__ import annotations

import json
import os
import re
import sys

import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
#: clause-6 tables kept (caption number -> short name)
KEEP = {
    "6.1.1.2-2": "skip_common",         # A-1-2: skipping common signals (Samsung: number of SSBs)
    "6.1.1.2-3": "ssb_period",          # A-1-3: SSB / SIB1 periodicity
    "6.1.4.2-1": "dtx_drx",             # A-4: cell / UE DTX-DRX alignment
    "6.3.1.2-1": "spatial",             # C-1: adaptation of spatial elements
    "6.4.1.2-1": "power",               # D-1: transmission power adaptation
}


def text(el) -> str:
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), M + "t"))


def table_rows(tbl) -> list[list[str]]:
    rows = []
    for tr in tbl.iter(qn("w:tr")):
        cells = []
        for tc in tr.iter(qn("w:tc")):
            paras = [text(p).strip() for p in tc.iter(qn("w:p"))]
            cells.append(" / ".join(p for p in paras if p))
        rows.append(cells)
    return rows


def num(s: str) -> float:
    return float(re.sub(r"[^0-9.]", "", s))


def power_model(tables: dict) -> dict:
    ref = tables["5.1-1"]
    head = ref[0][1:]
    sets = {}
    for j, h in enumerate(head):
        k = int(re.search(r"Set (\d)", h).group(1))
        col = {r[0]: r[1 + j] for r in ref[1:] if len(r) > len(head)}
        sets[str(k)] = dict(fr=h.split()[-1], duplex=col["Duplex"], bandwidth_hz=num(col["System BW"]) * 1e6,
                            scs_hz=num(col["SCS"]) * 1e3, n_trp=int(num(col["Number of TRP"])),
                            n_tx_ru=int(num(col["Total number of DL TX RUs"])),
                            dl_power_dbm=num(col["Total DL power level"].replace("*", "")),
                            n_rx_ru=int(num(col["Total number of UL Rx RUs"])))
    # Table 5.1-3: rows "Deep sleep | 1 | 1" (merged over sets) or "Micro sleep | 55 | 50 | 38 | 5.5 | 5 | 3"
    rel = {}
    for r in tables["5.1-3"][2:]:
        name = r[0].strip().lower().replace(" ", "_")
        vals = [num(v) for v in r[1:] if v.strip()]
        if len(vals) == 2:
            vals = [vals[0]] * 3 + [vals[1]] * 3
        rel[name] = {"1": dict(zip("123", vals[:3])), "2": dict(zip("123", vals[3:]))}
    trans_t, trans_e = {}, {}
    for key, out, scale in (("5.1-4", trans_t, None), ("5.1-5", trans_e, None)):
        for r in tables[key][1:]:
            name = r[0].strip().lower().replace(" ", "_")
            vals = []
            for v in r[1:]:
                x = num(v)
                if key == "5.1-4":
                    x = x * (1000.0 if re.search(r"\d\s*s$", v.strip()) and "ms" not in v else 1.0)
                vals.append(x)
            out[name] = {"1": vals[0], "2": vals[1]}
    states = {}
    for cat in ("1", "2"):
        states[cat] = {}
        for s in ("1", "2", "3"):
            states[cat][s] = dict(
                deep_sleep=dict(p=rel["deep_sleep"][cat][s], t_ms=trans_t["deep_sleep"][cat], e=trans_e["deep_sleep"][cat]),
                light_sleep=dict(p=rel["light_sleep"][cat][s], t_ms=trans_t["light_sleep"][cat],
                                 e=trans_e["light_sleep"][cat]),
                micro_sleep=dict(p=rel["micro_sleep"][cat][s], t_ms=0.0, e=0.0),
                active_dl=dict(p=rel["active_dl"][cat][s]),
                active_ul=dict(p=rel["active_ul"][cat][s]))
    return dict(reference=sets, states=states,
                note="relative power P (deep sleep = 1); E in relative power x ms; T total (down + up) in ms; "
                     "TR 38.864 Tables 5.1-1, 5.1-3, 5.1-4, 5.1-5")


def result_rows(rows: list[list[str]]) -> dict:
    head = rows[0]
    out, company = [], ""
    for r in rows[1:]:
        if not any(c.strip() for c in r):
            continue
        r = r + [""] * (len(head) - len(r))
        if r[0].strip():
            company = r[0].strip()
        out.append([company] + [c.strip() for c in r[1:len(head)]])
    return dict(columns=head, rows=out)


def _pct(s: str) -> list[float]:
    return [float(x) / 100 for x in re.findall(r"(-?\d+(?:\.\d+)?)\s*%", s)]


def _load_of(s: str) -> tuple[str, float | None]:
    t = s.lower()
    name = next((k for k in ("zero", "no load", "low", "light", "medium", "high") if k in t), "?")
    name = {"no load": "zero"}.get(name, name)
    m = re.search(r"ru\s*[-=]\s*(\d+(?:\.\d+)?)\s*%", t) or re.search(r"(\d+(?:\.\d+)?)\s*%\s*ru", t)
    return name, (float(m.group(1)) / 100 if m else None)


def _cat(s: str, prev: int) -> int:
    m = re.search(r"(?:cat(?:egory)?\.?\s*)?([12])\b", s.lower())
    return int(m.group(1)) if s.strip() and m else prev


def _upt_loss(s: str) -> float | None:
    """UPT loss (fraction) from the free text of a row: "UPT loss:4.54%",
    "1.5% UPT loss", "UPT:2.03%", "UPTloss:1.6%" or "UPT Baseline: a Mbps ...
    UPT ES: b Mbps" / "Baseline: a Mbps ES: b Mbps"."""
    t = s.replace(",", ".")
    m = re.search(r"baseline:?\s*(\d+(?:\.\d+)?)\s*mbps\s*(?:upt\s*)?es:?\s*(\d+(?:\.\d+)?)\s*mbps", t.lower())
    if m:
        return 1 - float(m.group(2)) / float(m.group(1))
    for pat in (r"upt\s*loss\s*:?\s*(-?\d+(?:\.\d+)?)\s*%", r"(-?\d+(?:\.\d+)?)\s*%\s*(?:average\s*)?upt\s*loss",
                r"upt\s*:\s*(-?\d+(?:\.\d+)?)\s*%"):
        m = re.search(pat, t.lower())
        if m:
            return float(m.group(1)) / 100
    return None


def build_cases(tables: dict) -> list[dict]:
    """The company results Propagon reproduces (see the module docstring)."""
    cases = []

    def add(technique, company, category, load, ru, config, gain, upt=None, table=None, row=None, note=None):
        cases.append(dict(id=f"{technique}-{len(cases)}", technique=technique, company=company.split("[")[0].split(" /")[0].strip(),
                          category=category, load=load, ru=ru, config=config, gain=round(gain, 5),
                          upt_loss=None if upt is None else round(upt, 5), table=table, row=row,
                          **({"note": note} if note else {})))

    # A-1-3 SSB / SIB1 periodicity (Table 6.1.1.2-3): baseline 20 ms
    t = tables["6.1.1.2-3"]["rows"]
    cat = 1
    for i, r in enumerate(t):
        comp, scheme, cs, load, gain = r[0], r[1], r[2], r[3], r[4]
        cat = _cat(cs, cat)
        co = comp.split("[")[0].strip()
        if co == "CATT":
            for per, g in zip((40, 80, 160), _pct(gain)):
                add("ssb_period", co, cat, _load_of(load)[0], None, dict(period_ms=per), g, table="6.1.1.2-3", row=i)
        elif co == "Fujitsu":
            per = int(re.search(r"(\d+)ms", scheme).group(1))
            for ld, g in zip(("zero", "low", "light", "medium"), _pct(gain)):
                add("ssb_period", co, cat, ld, None, dict(period_ms=per, sib1=True), g, table="6.1.1.2-3", row=i)
        elif co == "Ericsson":
            per = int(re.search(r"(\d+)ms", scheme).group(1))
            n_ssb = 1 if i < 38 else 4
            add("ssb_period", co, cat, "zero", None, dict(period_ms=per, n_ssb=n_ssb, sib1=True), _pct(gain)[0],
                table="6.1.1.2-3", row=i, note="baseline 20 ms SSB with 160 ms SIB1")
        elif co.startswith("vivo"):
            add("ssb_period", "vivo", cat, "zero", None, dict(period_ms=160, sib1=True, rach=True), _pct(gain)[0],
                table="6.1.1.2-3", row=i)
        elif co.startswith("Intel"):
            per = 160 if i in (13, 15, 17, 19, 21, 23) else (640 if cat == 1 else 1280)
            add("ssb_period", "Intel", cat, _load_of(load)[0] if load else last_load, None,
                dict(period_ms=per, sib1=True, rach=True), _pct(gain)[0], table="6.1.1.2-3", row=i,
                note="baseline: SSB / PRACH 20 ms, SIB1 40 ms")
        elif co.startswith("NOKIA"):
            per = int(re.search(r"(\d+)ms", scheme).group(1))
            for ld, g in zip(("zero", "low", "light", "medium"), _pct(gain)):
                add("ssb_period", "Nokia", cat, ld, None, dict(period_ms=per, sib1=True, rach=True), g,
                    table="6.1.1.2-3", row=i, note="baseline: SSB / SIB1 / RO monitoring 20 ms, UEs in RRC_IDLE")
        elif co.startswith("Spreadtrum") and i in (9, 10):
            add("ssb_period", "Spreadtrum", cat, "zero", None,
                dict(period_ms=160, sib1=True, deepest="light_sleep" if cat == 1 else "micro_sleep"),
                _pct(gain)[0], table="6.1.1.2-3", row=i,
                note="SSB / SIB1 / paging 160 ms; light sleep at most (Cat 1), micro sleep only (Cat 2); Set 1")
        elif co.startswith("Qualcomm"):
            add("ssb_period", "Qualcomm", 1, "zero", None, dict(period_ms=40), _pct(gain)[0], table="6.1.1.2-3", row=i)
        if load:
            last_load = _load_of(load)[0]
    # A-1-2 number of SSBs (Table 6.1.1.2-2, Samsung, FR1 Set 1 only)
    t = tables["6.1.1.2-2"]["rows"]
    cfg = None
    for i, r in enumerate(t):
        if not r[0].startswith("Samsung"):
            continue
        if r[4]:
            m = re.search(r"Cat (\d).*Set (\d).*?(\d+) SSBs.*periodicity = (\d+)", r[4].replace("/", " "))
            cfg = tuple(int(x) for x in m.groups())
        c, sset, n0, per = cfg
        if sset != 1:
            continue
        ld, ru = _load_of(r[2])
        for n_ssb, g in zip((4, 2, 1), _pct(r[3])):
            add("ssb_number", "Samsung", c, ld, ru, dict(period_ms=per, n_ssb=n_ssb, base_n_ssb=n0), g,
                table="6.1.1.2-2", row=i)
    # C-1 static TxRU reduction (Table 6.3.1.2-1), Set 1, baseline 64 TxRU
    t = tables["6.3.1.2-1"]["rows"]
    keep = {**{i: (32, 16, 8)[(i % 6) // 2] for i in range(0, 12)},
            30: 48, 31: 32, 32: 16, 33: 48, 34: 32, 35: 16, 36: 48, 37: 32,
            88: 32, 89: 32, 90: 32, 91: 32, 92: 16, 94: 32, 95: 16, 97: 32, 98: 16,
            118: 32, 119: 32, 120: 32, 121: 32, 122: 32, 123: 32}
    cat, load = 1, ""
    for i, r in enumerate(t):
        cat = _cat(r[2].split(",")[0], cat)
        if r[3]:
            load = r[3]
        if i not in keep:
            continue
        ld, ru = _load_of(load)
        ue = _upt_loss(r[5])
        note = None
        if r[0].startswith("Qualcomm"):
            ue, note = None, "UPT loss given at the median user only"
        if r[0].startswith("Samsung"):
            ru = _pct(r[5].split("Baseline traffic:")[1])[0] if "Baseline traffic" in r[5] else ru
        add("txru", r[0], cat, ld, ru, dict(txru=keep[i], base_txru=64), _pct(r[4])[0], ue, "6.3.1.2-1", i, note)
    # D-1 static transmit power reduction (Table 6.4.1.2-1), Set 1
    t = tables["6.4.1.2-1"]["rows"]
    offs = {0: -3, 1: -6, 2: -9, 3: -3, 4: -6, 5: -9, 6: -3, 7: -6, 8: -9, 9: -3, 10: -6, 11: -9,
            19: -1.25, 20: -1.25, 21: -1.25, 22: -3, 23: -3, 24: -3, 25: -3, 26: -3, 27: -3, 28: -3,
            46: -6, 47: -12, 48: -18, 49: -6, 50: -12, 51: -18, 52: -6, 53: -12, 54: -18,
            55: -12, 56: -12, 57: -12, 58: -6, 59: -6, 60: -6, 75: -3, 76: -3}
    cat, load = 1, ""
    for i, r in enumerate(t):
        cat = _cat(r[2], cat)
        if r[3]:
            load = r[3]
        if i not in offs:
            continue
        ld, ru = _load_of(load)
        ue = _upt_loss(r[6])
        note = None
        if r[0].startswith("Qualcomm"):
            ue, note = None, "UPT loss given at the median user only"
        if r[0].startswith("ZTE") and i <= 24:
            note = "FTP3 with 20 kbyte packets"
        add("power", r[0], cat, ld, ru, dict(offset_db=offs[i]), _pct(r[4])[0], ue, "6.4.1.2-1", i, note)
    return cases


def main(src: str, dst: str):
    d = docx.Document(src)
    body = d.element.body
    caption, tables = None, {}
    for el in body.iterchildren():
        if el.tag == qn("w:p"):
            m = re.match(r"Table (\d[\d.]*-\d+)", text(el).strip())
            if m:
                caption = m.group(1)
        elif el.tag == qn("w:tbl") and caption:
            tables[caption] = table_rows(el)
            caption = None
    out = dict(source="3GPP TR 38.864 V18.1.0 (2023-03), Study on network energy savings for NR; "
                      "https://www.3gpp.org/ftp/Specs/archive/38_series/38.864/38864-i10.zip",
               power_model=power_model(tables),
               cases=build_cases({k: result_rows(tables[k]) for k in KEEP}),
               tables={k: dict(name=v, **result_rows(tables[k])) for k, v in KEEP.items()})
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"wrote {dst}: {sum(len(t['rows']) for t in out['tables'].values())} result rows")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "propagon", "data", "nes_38864.json"))
