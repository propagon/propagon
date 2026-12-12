"""Build propagon/data/calibration_38901_r19.json from the 3GPP Rel-19 calibration sheets.

Source: 3GPP TSG RAN WG1 R1-2506406 "Calibration Results for 7 - 24 GHz SI"
(https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_122/Docs/R1-2506406.zip),
the results referenced by TR 38.901 V19 Clauses 7.8.1 and 7.8.2.

Each sheet holds one CDF per company and a "Mean" column per metric (the
average over companies). The 5..95 % points of the "Mean" column are stored.

Usage: python tools/extract_r19_calibration.py <unzipped R1-2506406 folder> out.json
"""
import json
import sys
from pathlib import Path

import openpyxl

PCT = list(range(5, 100, 5))
TITLES = {
    "coupling loss": "coupling_loss",
    "geometry sir": "geometry",
    "geometry sinr": "geometry_sinr",
    "wideband sir": "sir",
    "delay spread": "ds",
    "asd": "asd", "zsd": "zsd", "asa": "asa", "zsa": "zsa",
}
LS_SHEETS = {"UMi-6GHz": "UMi/6", "UMa-6GHz": "UMa/6", "UMi-7GHz": "UMi/7",
             "UMa-7GHz": "UMa/7", "SMa-7GHz-1299m": "SMa/7", "SMa-7GHz-1732m": "SMa-1732/7"}
FULL_SHEETS = {"UMi-6GHz-Config1": "UMi/6", "UMa-6GHz-Config1": "UMa/6",
               "UMi-7GHz-Config3B-20MHz": "UMi/7", "UMa-7GHz-Config3B-20MHz": "UMa/7",
               "SMa-7GHz-1299m-Config3B-20MHz": "SMa/7",
               "SMa-7GHz-1732m-Config3B-20MHz": "SMa-1732/7"}


def read_sheet(ws, suffix=""):
    rows = list(ws.iter_rows(values_only=True))
    hdr_row = next(i for i, r in enumerate(rows) if r[0] == "Source")
    title_row = hdr_row + 3
    titles = {j: str(v).lower() for j, v in enumerate(rows[title_row]) if isinstance(v, str) and v.strip()}
    out = {}
    for j, name in enumerate(rows[hdr_row]):
        if name != "Mean":
            continue
        start = max(t for t in titles if t <= j)
        key = next((k for t, k in TITLES.items() if titles[start].startswith(t)), None)
        if key is None:
            continue
        cdf = {}
        for r in rows[title_row + 1:title_row + 102]:
            if isinstance(r[0], (int, float)) and isinstance(r[j], (int, float)):
                cdf[int(r[0])] = float(r[j])
        if all(p in cdf for p in PCT):
            out[key + suffix] = [round(cdf[p], 3) for p in PCT]
    return out


def main(folder, dst):
    folder = Path(folder)
    ref = {}
    ls = openpyxl.load_workbook(next(folder.glob("Calibration_LS_*.xlsx")), data_only=True)
    for sheet, case in LS_SHEETS.items():
        for k, v in read_sheet(ls[sheet]).items():
            ref[f"{case}/{k}"] = v
    full = openpyxl.load_workbook(next(folder.glob("Calibration_Full_*.xlsx")), data_only=True)
    for sheet, case in FULL_SHEETS.items():
        for k, v in read_sheet(full[sheet]).items():
            ref[f"{case}/{k}" + ("_full" if k in ("coupling_loss", "geometry") else "")] = v
    ref["_source"] = ("3GPP R1-2506406 (TR 38.901 V19 calibration, 7-24 GHz SI), "
                      "average over companies, percentiles 5..95")
    Path(dst).write_text(json.dumps(ref, indent=0))
    print(len(ref) - 1, "curves")


if __name__ == "__main__":
    main(*sys.argv[1:3])
