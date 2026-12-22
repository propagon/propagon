"""Extract the company results for AI/ML CSI compression and CSI prediction from
the TR 38.843 V19.0.0 evaluation workbooks (38843-j00.zip):

    CSI_Evaluations_spreadsheets.zip / CSI_Table 1. CSI compression 1-on-1 joint training.xlsx
    CSI_Evaluations_spreadsheets.zip / CSI_Table 6. CSI prediction without generalization.xlsx

    python tools/extract_38843_csi.py <table1.xlsx> <table6.xlsx> propagon/data/ai_csi_38843.json

Kept per company column: for compression (rank-1 sheets), the SGCS of the Rel-16
eType II benchmark and the SGCS gain of the AI model at payload ranges X (<= 80 bits),
Y (100-140 bits) and Z (>= 230 bits); for prediction, UE speed, observation and
prediction windows, and the SGCS of benchmark 1 (nearest historical CSI) and
benchmark 2 (auto-regression / Wiener filter) and the AI SGCS gain over each, for
the first predicted instance. Cells are free text; the first number is used and
gains given in % are turned into absolute SGCS gains with the benchmark.
"""
import json
import re
import sys

import openpyxl

NUM = re.compile(r"-?\d+(?:\.\d+)?")
LAYER = re.compile(r"(?i)\b(?:layer|rank|l)\s*#?\s*\d\s*[:=]")


def _clean(v):
    return LAYER.sub(" ", str(v)).replace(",", " ")


def first(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = NUM.search(_clean(v))
    return float(m.group()) if m else None


def gain(v, bench):
    """Absolute SGCS gain from a cell like '0.062 (8.8%)', '22.05%/...', '0.13 (18%)'."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        g = float(v)
        return g if abs(g) < 0.5 else None
    s = _clean(v).strip()
    m = NUM.search(s)
    if not m:
        return None
    x = float(m.group())
    after = s[m.end():m.end() + 1]
    if after == "%":
        return None if bench is None else bench * x / 100.0
    return x if abs(x) < 0.5 else None


def rows_by_label(ws):
    rows = list(ws.iter_rows(values_only=True))
    return rows


def compression(path):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out = []
    for ws in wb.worksheets:
        if "rank = 1" not in ws.title.replace("  ", " ").lower() and "rank=1" not in ws.title.lower().replace(" ", ""):
            continue
        rows = rows_by_label(ws)
        lab = [(str(r[0] or "") + " | " + str(r[1] or "")) for r in rows]
        try:
            i_b = next(i for i, s in enumerate(lab) if s.startswith("SGCS of benchmark"))
            i_g = next(i for i, s in enumerate(lab) if s.startswith("Gain for SGCS"))
        except StopIteration:
            continue
        company = None
        for c in range(2, len(rows[0])):
            company = rows[0][c] or company
            name = rows[1][c]
            if name is None:
                continue
            rec = dict(sheet=ws.title, company=str(company).strip(), entry=str(name).strip())
            for k, key in enumerate("XYZ"):
                b = first(rows[i_b + k][c])
                g = gain(rows[i_g + k][c], b)
                if b is not None and 0.3 < b < 1.0:
                    rec["bench_" + key] = round(b, 4)
                    if g is not None:
                        rec["gain_" + key] = round(g, 4)
            if any(k.startswith("bench") for k in rec):
                out.append(rec)
    return out


def prediction(path):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out = []
    for ws in wb.worksheets:
        rows = rows_by_label(ws)
        lab = [(str(r[0] or "") + " | " + str(r[1] or "")) for r in rows]

        def idx(prefix, pos=0):
            hits = [i for i, s in enumerate(lab) if s.startswith(prefix) or (" | " + prefix) in s]
            return hits[pos] if len(hits) > pos else None
        i_sp, i_obs, i_pred = idx("UE speed"), idx("Observation window"), idx("Prediction window")
        i_b1, i_g1 = idx("SGCS of benchmark 1"), idx("Gain% for SGCS over Benchmar")
        i_b2, i_g2 = idx("SGCS of Benchmark 2"), idx("Gain% SGCS over Benchmark 2")
        if i_b1 is None or i_sp is None:
            continue
        company = None
        for c in range(2, len(rows[0])):
            company = rows[0][c] or company
            name = rows[1][c]
            if name is None:
                continue
            rec = dict(sheet=ws.title, company=str(company).strip(), entry=str(name).strip(),
                       speed_kmh=first(rows[i_sp][c]))
            if i_obs is not None:
                rec["observation"] = str(rows[i_obs][c])[:40] if rows[i_obs][c] is not None else None
            if i_pred is not None:
                rec["prediction"] = str(rows[i_pred][c])[:40] if rows[i_pred][c] is not None else None
            for nm, ib, ig in (("1", i_b1, i_g1), ("2", i_b2, i_g2)):
                if ib is None:
                    continue
                b = first(rows[ib][c])
                if b is not None and 0.2 < b <= 1.0:
                    rec["bench" + nm] = round(b, 4)
                    if ig is not None:
                        g = gain(rows[ig][c], b)
                        if g is not None:
                            rec["gain" + nm] = round(g, 4)
            if "bench1" in rec and rec["speed_kmh"]:
                out.append(rec)
    return out


if __name__ == "__main__":
    comp = compression(sys.argv[1])
    pred = prediction(sys.argv[2])
    data = dict(source="3GPP TR 38.843 V19.0.0 (38843-j00.zip), CSI evaluation workbooks Table 1 "
                       "(compression, 1-on-1 joint training, rank-1 sheets) and Table 6 (prediction "
                       "without generalization); first numeric value of each free-text cell",
                compression=comp, prediction=pred)
    json.dump(data, open(sys.argv[3], "w"), indent=0)
    print(len(comp), "compression entries,", len(pred), "prediction entries")
