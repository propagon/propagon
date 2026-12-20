"""Build propagon/data/ai_bm_38843.json from the beam-management evaluation
workbooks of 3GPP TR 38.843 (study on AI/ML for the NR air interface).

Source: 3GPP TR 38.843 V19.0.0, 38843-j00.zip from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.843/, which attaches
BM_Evaluations_spreadsheets.zip; this tool reads its
"BM_Table 1. Evaluation results for BMCase-1.xlsx" and
"BM_Table 2. Evaluation results for BMCase-2.xlsx", sheet "Tx beam(Basic)"
(DL Tx beam prediction, one row per company result, columns found by
their header text).

Every kept row has the company and Tdoc, the number of beams in Set A and
Set B, the Set B pattern text, the model type and training size and the
KPIs with the AI value first and the non-AI baseline (option 2) after a
slash, as the workbook prints them: Top-1 (%), Top-1 with 1 dB margin (%),
Top-2/1 (%) when given, the average L1-RSRP difference of the Top-1
predicted beam (dB); BM-Case2 rows also the measurement periodicity, the
number of measurement instances and the prediction time. Percentages that a
row gives as fractions (0.568) are scaled to percent. Rows without a Top-1
value are left out.

Usage:  python tools/extract_38843_bm.py <BM_Evaluations_spreadsheets dir> [out.json]
"""
from __future__ import annotations

import json
import os
import re
import sys

import openpyxl

FILES = {"BM-Case1": "BM_Table 1. Evaluation results for BMCase-1.xlsx",
         "BM-Case2": "BM_Table 2. Evaluation results for BMCase-2.xlsx"}
HEAD = {"company": "Company", "case": "Case", "set_a": "Number of beams in Set A",
        "set_b": "Number and patten type", "ratio": "Set B/Set A", "pattern": "Pattern of Set B",
        "rx": "Rx beam assumption", "model": "AI model type", "train": "Training size",
        "test": "Testing size", "top1": "Top-1(%)", "top1_1db": "Top-1(%) with 1dB margin",
        "topk": "Top-2/1(%)", "diff": "Average L1-RSRP diff", "period": "Periodicity",
        "instances": "Number of time instances", "horizon": "Time instance(s) for prediction"}


def _col(header, key):
    want = HEAD[key].lower()
    for j, h in enumerate(header):
        if h and str(h).strip().lower().startswith(want):
            return j
    for j, h in enumerate(header):
        if h and want in str(h).lower():
            return j
    return None


def _pair(s):
    """(AI, non-AI) numbers of a "x/y" cell (the first number of each side)."""
    if s is None:
        return None, None
    t = re.sub(r"(?i)top[- ]?\d+(?:/\d+)?\s*(?:\(%\))?\s*[:：]?", " ", str(s)).replace("%", " ")
    parts = t.split("/")
    vals = []
    for p in parts[:2]:
        m = re.search(r"-?\d+(?:\.\d+)?", p)
        vals.append(float(m.group(0)) if m else None)
    return (vals + [None])[:2]


def _pct(v):
    return None if v is None else (v * 100 if 0 < v <= 1.0 else v)


def _topk(s, k=2):
    if s is None:
        return None
    m = re.search(rf"top-?{k}/1\s*(?:\(%\))?\s*[:：]?\s*(\d+(?:\.\d+)?)", str(s).lower())
    return float(m.group(1)) if m else None


def _n_set_b(s):
    m = re.search(r"(\d+)", str(s or ""))
    return int(m.group(1)) if m else None


def read(path, case):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["Tx beam(Basic)"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) if h is not None else "" for h in rows[0]]
    cols = {k: _col(header, k) for k in HEAD}
    out, last = [], {}
    for r in rows[1:]:
        cell = {k: (r[j] if j is not None and j < len(r) else None) for k, j in cols.items()}
        # continuation rows leave the configuration empty: carry it down
        for k in ("company", "case", "set_a", "set_b", "ratio", "pattern", "rx", "model", "train", "period",
                  "instances"):
            if cell[k] in (None, ""):
                cell[k] = last.get(k)
        last = dict(cell)
        ai, base = _pair(cell["top1"])
        if ai is None:
            continue
        d_ai, d_base = _pair(cell["diff"])
        m1, _ = _pair(cell["top1_1db"])
        row = dict(company=str(cell["company"]).strip(), case=str(cell["case"] or "").strip()[:120],
                   set_a=int(re.search(r"\d+", str(cell["set_a"])).group(0)) if cell["set_a"] else None,
                   set_b=_n_set_b(cell["set_b"]), pattern=str(cell["pattern"] or "")[:160],
                   rx=str(cell["rx"] or "")[:120], model=str(cell["model"] or "")[:60],
                   train=str(cell["train"] or "")[:40], top1=_pct(ai), top1_nonai=_pct(base),
                   top1_1db=_pct(m1), top2=_pct(_topk(cell["topk"], 2)), rsrp_diff_db=d_ai,
                   rsrp_diff_nonai_db=d_base)
        if case == "BM-Case2":
            row.update(period=str(cell["period"] or "").strip(), instances=str(cell["instances"] or "").strip(),
                       horizon=str(cell["horizon"] or "").strip())
            if "set b = set a" in row["case"].lower().replace("setb", "set b") or str(cell["ratio"]).strip() == "1":
                row["set_b"] = row["set_a"]
        out.append(row)
    return out


def main(src, dst):
    res = dict(source="3GPP TR 38.843 V19.0.0 (38843-j00.zip), BM_Evaluations_spreadsheets.zip: "
                      + "; ".join(f"{v}, sheet Tx beam(Basic)" for v in FILES.values()),
               note="Top-1 / Top-1 with 1 dB margin / Top-2/1 in percent, L1-RSRP difference of the Top-1 "
                    "predicted beam in dB; *_nonai: the non-AI baseline (option 2) of the same row",
               results={case: read(os.path.join(src, f), case) for case, f in FILES.items()})
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"wrote {dst}: " + ", ".join(f"{k} {len(v)} rows" for k, v in res["results"].items()))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "propagon", "data",
                                                                          "ai_bm_38843.json"))
