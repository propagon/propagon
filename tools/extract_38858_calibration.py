"""Build propagon/data/duplex_38858.json from the 3GPP calibration campaign of
the NR duplex evolution study (TR 38.858, SBFD and dynamic TDD).

Source: 3GPP R1-2304212, "Summary on SLS calibration results for NR duplex
evolution" (CMCC, RAN1 #112bis-e, April 2023), attachment
"SBFDCalibration-v043-CEWiT2-Moderator.xlsx". TR 38.858 V18.2.0 Annex C.3
points to it for the calibration results; the assumptions are TR 38.858
Annex C, Table C.2-1.

Sheet layout ("Urban Macro (FR1) - L", "Indoor office (FR1) - L", the FR2-1
sheets and the "L+S" variants): row 31 (1-based) holds three blocks, each
starting with a cell "Source" followed by the company names: the gNB-UE
coupling loss (serving cell), the inter-gNB coupling loss (pairs of gNBs of
different sites) and the inter-UE coupling loss (pairs of UEs within 50 m).
Rows 34..134 are the percentiles 0..100 of each company's CDF; the coupling
loss is reported as negative values (dB), i.e. as a gain.

For every sheet and metric the JSON keeps, per percentile, the company mean,
median, minimum, maximum, standard deviation and count, plus the company
names. Where the sheet has its own "Mean" column the computed mean is
checked against it from the 5th percentile up (below, the sheet's mean
leaves some companies out). A block that repeats another block of the same sheet
value for value (the inter-UE block of "Indoor office (FR1) -L+S" repeats
the gNB-UE block) is left out.

Usage:  python tools/extract_38858_calibration.py <SBFDCalibration-v043-CEWiT2-Moderator.xlsx> [out.json]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HEADER_ROW = 30          # 0-based index of the "Source" row
FIRST_DATA_ROW = 33      # percentile 0
METRICS = ("gnb_ue", "inter_gnb", "inter_ue")
SHEETS = {"Urban Macro (FR1) - L": ("UMa-FR1", "L"),
          "Indoor office (FR1) - L": ("InH-FR1", "L"),
          "Dense Urban Macro (FR2-1) - L": ("DenseUrban-FR2", "L"),
          "Indoor office (FR2-1) - L": ("InH-FR2", "L"),
          "Urban Macro (FR1) - L+S": ("UMa-FR1", "L+S"),
          "Indoor office (FR1) -L+S": ("InH-FR1", "L+S"),
          "Dense Urban Macro (FR2-1) -L+S": ("DenseUrban-FR2", "L+S"),
          "Indoor office (FR2-1) -L+S": ("InH-FR2", "L+S")}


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


def _name(v):
    return "" if v is None else " ".join(str(v).split())


def read_sheet(ws):
    rows = list(ws.iter_rows(min_row=1, max_row=FIRST_DATA_ROW + 101, values_only=True))
    hdr = list(rows[HEADER_ROW])
    data = rows[FIRST_DATA_ROW:FIRST_DATA_ROW + 101]
    pct = [_num(r[0]) for r in data]
    if pct != list(range(101)):
        raise ValueError(f"{ws.title}: percentile column is not 0..100")
    starts = [c for c, v in enumerate(hdr) if _name(v) == "Source"]
    if len(starts) != 3:
        raise ValueError(f"{ws.title}: expected three 'Source' blocks in row {HEADER_ROW + 1}, found {starts}")
    out, raw = {}, {}
    for b, (metric, c0) in enumerate(zip(METRICS, starts)):
        c1 = starts[b + 1] if b + 1 < len(starts) else len(hdr)
        names, curves, mean_col = [], [], None
        c = c0 + 1
        while c < c1 and _name(hdr[c]):          # company columns: contiguous names after "Source"
            v = np.array([_num(r[c]) if c < len(r) else np.nan for r in data])
            if np.isfinite(v).any():
                names.append(_name(hdr[c]))
                curves.append(v)
            c += 1
        for k in range(c, c1):
            if _name(hdr[k]) == "Mean":
                mean_col = k
                break
        if not curves:
            continue
        X = np.array(curves)                                   # (companies, 101)
        for name, v in zip(names, X):
            f = v[np.isfinite(v)]
            if np.any(np.diff(f) < -1e-6):
                raise ValueError(f"{ws.title} {metric} {name}: CDF not monotonic")
        raw[metric] = X
        n = np.isfinite(X).sum(0)
        with np.errstate(all="ignore"):
            mean = np.nanmean(X, 0)
            std = np.nanstd(X, 0, ddof=1) if len(X) > 1 else np.zeros(101)
        dev = None
        if mean_col is not None:
            # the sheet's own mean; at the lowest percentiles (0..4) it does not include every
            # company (up to 7 dB off there), so it is compared from the 5th percentile up
            sm = np.array([_num(r[mean_col]) for r in data])
            if np.isfinite(sm[5:]).all():
                dev = float(np.nanmax(np.abs(mean[5:] - sm[5:])))
        out[metric] = dict(companies=names,
                           mean=np.round(mean, 3).tolist(),
                           median=np.round(np.nanmedian(X, 0), 3).tolist(),
                           min=np.round(np.nanmin(X, 0), 3).tolist(),
                           max=np.round(np.nanmax(X, 0), 3).tolist(),
                           std=np.round(std, 3).tolist(),
                           n=n.astype(int).tolist(),
                           median_spread_db=round(float(np.nanmax(np.abs(X[:, 50] - mean[50]))), 3),
                           _check=dev)
    # a block repeating another block value for value is a copy-paste error in the sheet
    for m in list(out):
        for o in METRICS:
            if o == m or o not in raw or m not in raw or raw[o].shape != raw[m].shape:
                continue
            if np.allclose(np.nan_to_num(raw[o], nan=1e9), np.nan_to_num(raw[m], nan=1e9)) and \
                    METRICS.index(o) < METRICS.index(m):
                out[m] = dict(dropped=f"repeats the {o} block of the sheet")
    return out


def main(src: str, dst: str):
    import openpyxl
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    cases = {}
    for ws in wb.worksheets:
        if ws.title not in SHEETS:
            continue
        case, fading = SHEETS[ws.title]
        res = read_sheet(ws)
        for metric, d in res.items():
            if "dropped" in d:
                print(f"{ws.title:32s} {metric:9s} dropped: {d['dropped']}")
                continue
            dev = d.pop("_check")
            print(f"{ws.title:32s} {metric:9s} companies={len(d['companies']):2d} median={d['mean'][50]:8.2f} "
                  f"spread={d['median_spread_db']:5.2f} dB  mean-vs-sheet="
                  f"{'n/a' if dev is None else f'{dev:.1e}'}")
            if dev is not None and dev > 1e-3:
                raise SystemExit(f"{ws.title} {metric}: computed mean differs from the sheet by {dev} dB")
        cases.setdefault(case, {})[fading] = dict(sheet=ws.title, **res)
    doc = {
        "source": ("3GPP R1-2304212 'Summary on SLS calibration results for NR duplex evolution' (CMCC, "
                   "RAN1 #112bis-e, April 2023), attachment SBFDCalibration-v043-CEWiT2-Moderator.xlsx; "
                   "TR 38.858 V18.2.0 Annex C (assumptions Table C.2-1, results C.3)"),
        "metrics": {"gnb_ue": "coupling gain (dB, the negative of the coupling loss) of every UE to its serving cell",
                    "inter_gnb": "coupling gain (dB) of every pair of gNBs of different sites",
                    "inter_ue": "coupling gain (dB) of every pair of UEs within 50 m (2-D)"},
        "fading": {"L": "large-scale fading only (Formula (A-16), the calibration baseline)",
                   "L+S": "large- and small-scale fading (Formula (A-15))"},
        "percentiles": "index i = percentile i, 0..100",
        "statistics": "over the reporting companies: mean, median, min, max, std (ddof=1), n",
        "cases": cases,
    }
    with open(dst, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"wrote {dst}: {sum(len(v) for v in cases.values())} sheets, {os.path.getsize(dst) / 1e3:.0f} kB")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "propagon", "data", "duplex_38858.json")
    main(sys.argv[1], out)
