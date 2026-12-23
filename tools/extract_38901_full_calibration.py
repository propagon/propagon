"""Extract the full-calibration curves of the original 38.901 campaign, company by company.

Source: 3GPP R1-165975 "E-mail discussion summary of the full scale calibration" (RAN1#85),
https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165975.zip, spreadsheets
``Phase2Config1Calibration_*.xlsx`` (delay and angle spreads) and
``Phase2Config2Calibration_*.xlsx`` (PRB singular values of the 2 x 2 array).

For every curve the output has the median over the companies and the 10 % and 90 % points over
the companies ("low", "high"), at the 5, 10, ..., 95 % points of the CDF.

Usage: python tools/extract_38901_full_calibration.py <unzipped folder> out.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl

PCT = list(range(5, 100, 5))
TITLES = [("coupling loss", "coupling_loss"), ("wideband sir", "sir"), ("delay spread", "ds"),
          ("asd", "asd"), ("zsd", "zsd"), ("asa", "asa"), ("zsa", "zsa"),
          ("10log10(1st", "sv_max"), ("10log10(2nd", "sv_min"), ("10log10(ratio", "sv_ratio")]


def sheet_curves(ws):
    rows = list(ws.iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if r and r[0] == "Source")
    title = {j: v.strip().lower() for j, v in enumerate(rows[hdr + 3])
             if isinstance(v, str) and v.strip()}
    data = {int(round(r[0])): r for r in rows[hdr + 4:hdr + 105]
            if isinstance(r[0], (int, float)) and 0 <= r[0] <= 100}
    out = {}
    for j, name in enumerate(rows[hdr]):
        if not isinstance(name, str) or name in ("Source", "Mean", "Median", "Average"):
            continue
        t = title[max(k for k in title if k <= j)]
        key = next((k for p, k in TITLES if t.startswith(p)), None)
        v = [data[p][j] if p in data and j < len(data[p]) else None for p in PCT]
        if key and all(isinstance(x, (int, float)) for x in v):
            out.setdefault(key, []).append(v)
    return out


def main(folder, dst):
    ref = {"_source": "3GPP R1-165975 (RAN1#85), TR 38.901 Table 7.8-2 full calibration; median and "
                      "10/90 % points over the companies at the 5..95 % points of each CDF"}
    for cfg in (1, 2):
        path = next(Path(folder).glob(f"Phase2Config{cfg}Calibration_*.xlsx"))
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        for name in wb.sheetnames[1:]:
            scen, f = name.replace("GHz", "").split("-")
            for key, curves in sheet_curves(wb[name]).items():
                c = np.asarray(curves, dtype=float)
                ref[f"config{cfg}/{scen}/{f}/{key}"] = dict(
                    companies=len(c), median=np.median(c, 0).round(3).tolist(),
                    low=np.percentile(c, 10, axis=0).round(3).tolist(),
                    high=np.percentile(c, 90, axis=0).round(3).tolist())
    Path(dst).write_text(json.dumps(ref, separators=(",", ":")) + "\n", encoding="utf-8")
    print(len(ref) - 1, "curves")


if __name__ == "__main__":
    main(*sys.argv[1:3])
