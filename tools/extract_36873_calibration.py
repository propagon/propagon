"""Extract the TR 36.873 phase-1 and phase-2 calibration reference curves.

Sources (3GPP RAN1#78, R1-143469 "Summary of 3D channel model calibration
results", Nokia Networks): https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_78/Docs/R1-143469.zip
with the spreadsheets

* ``3DPhase1CalibrationGeogrDistance_v20.xlsx``: coupling loss, geometry and
  LOS ZOD of the serving cell, no fast fading (TR 36.873 Table 8.2-1);
  the 'Mean' column of the companies;
* ``NOKNET_3DPhase2CalibrationGeogrDistance_v59.xls``: wideband SINR, ZSD,
  ZSA, largest/smallest singular value, their ratio and coupling loss with
  fast fading (Table 8.2-2); the 'Median' column of the companies.

Both use geographical-distance wrap-around. Values are stored at the 5, 10,
..., 95 % points.

Usage: python tools/extract_36873_calibration.py phase1.xlsx phase2.xls propagon/data/calibration_36873.json
"""
import json
import re
import sys
from pathlib import Path

import openpyxl
import xlrd

PCT = list(range(5, 100, 5))


def key(sheet):
    m = re.match(r"3D-(UM[ai]) \((.*)\)", sheet)
    ant = m.group(2).replace("=", "").replace(",", "").replace(" ", "")
    ant = {"KM1": "K1M1", "KM10": "K10M10", "K1M2": "K1M2"}[ant]
    return f"3D-{m.group(1)}", ant


def phase1(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for ws in wb.worksheets[1:]:
        scen, ant = key(ws.title)
        rows = list(ws.iter_rows(values_only=True))
        start = next(i for i, r in enumerate(rows) if r[0] == "Coupling Loss") + 1  # row of 0 %
        assert rows[start][0] == 0 and rows[start + 100][0] == 100
        for col, metric in ((30, "coupling_loss"), (61, "geometry"), (92, "los_zod")):
            out[f"phase1/{scen}/{ant}/{metric}"] = [round(float(rows[start + p][col]), 3) for p in PCT]
    return out


def phase2(path):
    wb = xlrd.open_workbook(path)
    out = {}
    names = {"Wideband SINR (dB)": "sinr", "ZSD (degrees)": "zsd", "ZSA (degrees)": "zsa",
             "Ratio singular value": "sv_ratio", "Largest singular value": "sv_max",
             "Smallest singular value": "sv_min", "Coupling Loss": "coupling_loss"}
    for sh in (wb.sheet_by_index(i) for i in range(wb.nsheets)):
        if not sh.name.startswith("3D-"):
            continue
        scen, ant = key(sh.name)
        hdr = next(r for r in range(sh.nrows) if sh.row_values(r)[0] == "Wideband SINR (dB)")
        labels = sh.row_values(hdr)
        src = sh.row_values(hdr - 3)  # 'Source' row with the 'Median' columns
        med = [i for i, v in enumerate(src) if v in ("Median", "Mean")]  # one sheet says Mean
        starts = [i for i, v in enumerate(labels) if v in names]
        for s in starts:
            col = min(m for m in med if m > s)
            assert sh.row_values(hdr + 1)[0] == 0 and sh.row_values(hdr + 101)[0] == 100
            out[f"phase2/{scen}/{ant}/{names[labels[s]]}"] = [
                round(float(sh.row_values(hdr + 1 + p)[col]), 3) for p in PCT]
    return out


def main(p1, p2, dst):
    data = {"_source": "R1-143469 (3GPP RAN1#78): TR 36.873 phase-1 (company mean) and phase-2 "
                       "(company median) calibration, geographical-distance wrap-around; 5..95 %"}
    data.update(phase1(p1))
    data.update(phase2(p2))
    Path(dst).write_text(json.dumps(data, indent=0), encoding="utf-8")
    print(f"wrote {dst}: {len(data) - 1} curves")


if __name__ == "__main__":
    main(*sys.argv[1:4])
