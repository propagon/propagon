"""Build propagon/data/calibration_imt2020.json from the 3GPP IMT-2020
self-evaluation calibration campaign.

Source: 3GPP RP-180524, "Summary of calibration results for IMT-2020 self
evaluation" (TSG RAN #79, 2018), attachment "Calibration results for IMT-2020
submission": five workbooks (01.IndoorHotspot-eMBB ... 05.UrbanMacro-URLLC,
"CouplingGain_and_DLgeometry"), one sheet per evaluation configuration and
channel model. The company averages are also published as TR 37.910 Annex A
(Figures A.1 to A.5).

Sheet layout (all 25 sheets): row 25 (1-based) names the companies, first
for the coupling gain (columns B..AD, then "Mean"), then for the DL geometry
with white noise (columns AF..BH, then "Mean"); rows 29..129 are the
percentiles 0..100 of each company's CDF.

For every sheet the JSON keeps, per metric and percentile, the company mean,
median, minimum, maximum, standard deviation and count (companies that
reported that percentile), plus the company names. The computed mean is
checked against the sheet's own "Mean" column.

Usage:  python tools/extract_imt2020_calibration.py <dir with the 5 xlsx> [out.json]
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HEADER_ROW = 24          # 0-based index of the "Source" row
FIRST_DATA_ROW = 28      # percentile 0


def _num(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_sheet(ws):
    rows = list(ws.iter_rows(min_row=1, max_row=FIRST_DATA_ROW + 101, values_only=True))
    hdr = rows[HEADER_ROW]
    if hdr is None or str(hdr[0]).strip() != "Source":
        raise ValueError(f"{ws.title}: no 'Source' header in row {HEADER_ROW + 1}")
    means = [c for c, v in enumerate(hdr) if v is not None and str(v).strip() == "Mean"]
    if len(means) != 2:
        raise ValueError(f"{ws.title}: expected two 'Mean' columns, found {means}")
    blocks = {"coupling_gain": range(1, means[0]), "geometry": range(means[0] + 2, means[1])}
    mean_cols = {"coupling_gain": means[0], "geometry": means[1]}
    data = rows[FIRST_DATA_ROW:FIRST_DATA_ROW + 101]
    pct = [_num(r[0]) for r in data]
    if pct != list(range(101)):
        raise ValueError(f"{ws.title}: percentile column is not 0..100")
    out = {}
    for metric, cols in blocks.items():
        names, curves = [], []
        for c in cols:
            name = hdr[c] if c < len(hdr) else None
            v = np.array([_num(r[c]) if c < len(r) else np.nan for r in data])
            if name is None or not str(name).strip():
                if np.isfinite(v).any():
                    raise ValueError(f"{ws.title}: values under an unnamed column {c}")
                continue
            if not np.isfinite(v).any():
                continue
            names.append(str(name).strip())
            curves.append(v)
        X = np.array(curves)                                   # (companies, 101)
        n = np.isfinite(X).sum(0)
        sheet_mean = np.array([_num(r[mean_cols[metric]]) for r in data])
        with np.errstate(all="ignore"):
            mean = np.nanmean(X, 0)
        dev = np.nanmax(np.abs(mean - sheet_mean))
        out[metric] = dict(
            companies=names,
            mean=np.round(mean, 2).tolist(),
            median=np.round(np.nanmedian(X, 0), 2).tolist(),
            min=np.round(np.nanmin(X, 0), 2).tolist(),
            max=np.round(np.nanmax(X, 0), 2).tolist(),
            std=np.round(np.nanstd(X, 0, ddof=1), 2).tolist(),
            n=n.astype(int).tolist(),
            median_spread_db=round(float(np.nanmax(np.abs(X[:, 50] - mean[50]))), 2),
        )
        out[metric]["_check_mean_vs_sheet_db"] = float(dev)
    return out


def main(src: str, dst: str):
    import openpyxl
    files = sorted(glob.glob(os.path.join(src, "*.xlsx")))
    if len(files) != 5:
        raise SystemExit(f"expected the 5 RP-180524 workbooks in {src}, found {len(files)}")
    cases = {}
    for path in files:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for ws in wb.worksheets:
            if ws.title.lower().startswith(("revision", "assumption")):
                continue
            res = read_sheet(ws)
            for metric in res:
                dev = res[metric].pop("_check_mean_vs_sheet_db")
                print(f"{ws.title:28s} {metric:14s} companies={len(res[metric]['companies']):2d} "
                      f"mean-vs-sheet={dev:.2e} dB  median spread={res[metric]['median_spread_db']:.2f} dB")
                if dev > 1e-6:
                    raise SystemExit(f"{ws.title} {metric}: computed mean differs from the sheet by {dev} dB")
            res["workbook"] = os.path.basename(path)
            cases[ws.title] = res
    doc = {
        "source": ("3GPP RP-180524 'Summary of calibration results for IMT-2020 self evaluation' "
                   "(TSG RAN #79), attachment 'Calibration results for IMT-2020 submission'; "
                   "averages also in TR 37.910 Annex A, Figures A.1-A.5"),
        "metrics": {"coupling_gain": "dB, serving TRxP, port 0 RSRP based",
                    "geometry": "dB, DL wideband SINR with white noise"},
        "percentiles": "index i = percentile i, 0..100",
        "statistics": "over the reporting companies: mean, median, min, max, std (ddof=1), n",
        "cases": cases,
    }
    with open(dst, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"wrote {dst}: {len(cases)} sheets, {os.path.getsize(dst) / 1e3:.0f} kB")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "propagon", "data",
                                                             "calibration_imt2020.json")
    main(sys.argv[1], out)
