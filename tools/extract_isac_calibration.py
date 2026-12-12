"""Build propagon/data/calibration_isac.json from the 3GPP ISAC calibration sheets.

Source: 3GPP TSG RAN WG1 R1-2509126 "Revised ISAC calibration results"
(https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_123/Docs/R1-2509126.zip), the
results referenced by TR 38.901 V19.5.0 Clause 7.9.6.

Every sheet holds one block of CDFs per metric (coupling loss, delay spread,
ASD, ZSD, ASA, ZSA), one column per company. The company columns are combined
per percentile by their median, which is robust to the outliers some sheets
have (their own "Mean" columns are also broken in places), and the 5..95 %
points are stored under ``"<case>/<LS|Full>/<sheet>/<metric>"``.

Usage: python -I tools/extract_isac_calibration.py <unzipped R1-2509126 folder> out.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl

PCT = list(range(5, 100, 5))
METRICS = {"coupling loss": "coupling_loss", "delay spread": "ds", "asd": "asd",
           "zsd": "zsd", "asa": "asa", "zsa": "zsa"}
# case folder -> {kind: file glob}
CASES = {
    "Human-UMa": ("Human Outdoor-UMa", {"LS": "*LargeScale*", "Full": "*ConcatenationOption2*"}),
    "Human-UMi": ("Human Outdoor-UMi", {"LS": "*LargeScale*", "Full": "*ConcatenationOption2*"}),
    "Human-InH": ("Human Indoor-InH", {"LS": "LargeScale*", "Full": "*ConcatenationOption2*"}),
    "Human-InF-SH": ("Human Indoor-InF-SH", {"Full": "*ConcatenationOption2*"}),
    "AGV-InF-SH": ("AGV-InF-SH", {"LS": "*LargeScale*OneScatteringPoint*",
                                  "Full": "*ConcatenationOption2*"}),
}


def read_sheet(ws):
    rows = list(ws.iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if r and r[0] == "Source")
    title_row = next(i for i in range(hdr + 1, hdr + 6) if isinstance(rows[i][0], str))
    titles = {j: str(v).strip().lower() for j, v in enumerate(rows[title_row])
              if isinstance(v, str) and v.strip()}
    starts = sorted(j for j, t in titles.items()
                    if any(t.startswith(k) for k in METRICS))
    out = {}
    width = len(rows[hdr])
    for n, s in enumerate(starts):
        key = next(v for k, v in METRICS.items() if titles[s].startswith(k))
        if key in out:
            continue
        end = starts[n + 1] if n + 1 < len(starts) else width
        cols = [j for j in range(s, end)
                if isinstance(rows[hdr][j], str) and rows[hdr][j].strip()
                and rows[hdr][j].strip() not in ("Mean", "#REF!", "Source")]
        cdf = {}
        for r in rows[title_row + 1:title_row + 102]:
            if not isinstance(r[0], (int, float)):
                continue
            v = [r[j] for j in cols if isinstance(r[j], (int, float)) and np.isfinite(r[j])]
            if v:
                cdf[int(r[0])] = float(np.median(v))
        if all(p in cdf for p in PCT):
            out[key] = [round(cdf[p], 3) for p in PCT]
            out[key + "_n"] = len(cols)
    return out


def main(folder, dst):
    folder = Path(folder)
    ref = {}
    for case, (sub, kinds) in CASES.items():
        for kind, pat in kinds.items():
            f = sorted((folder / sub).glob(pat))[0]
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            for sheet in wb.sheetnames:
                if sheet.startswith("Revision"):
                    continue
                for k, v in read_sheet(wb[sheet]).items():
                    if not k.endswith("_n"):
                        ref[f"{case}/{kind}/{sheet.strip()}/{k}"] = v
    ref["_source"] = ("3GPP R1-2509126 (TR 38.901 V19 Clause 7.9.6 ISAC calibration), "
                      "median over companies, percentiles 5..95")
    Path(dst).write_text(json.dumps(ref, indent=0))
    print(len(ref) - 1, "curves")


if __name__ == "__main__":
    main(*sys.argv[1:3])
