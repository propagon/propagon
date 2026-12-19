"""Build propagon/data/se_imt2020.json from the 3GPP IMT-2020 self-evaluation
spectral-efficiency results.

Source: 3GPP TR 37.910 V19.0.0, Annex B.4.1, attachment "B.4.1_eMBB_SE.zip":
three workbooks (SpectralEfficiency - 01 InH-eMBB, 02 DenseUrban-eMBB,
03 Rural-eMBB) with the evaluation assumptions of every company and every
company's DL and UL average spectral efficiency (bit/s/Hz/TRxP) and 5th
percentile user spectral efficiency (bit/s/Hz). TR 37.910 Clause 5.4 prints
the company means of these sheets.

Results sheets (``Results_*``, the simulation bandwidth; the ``*_LargerBW``
sheets, which rescale the same results to larger carriers, and the 30 / 70 GHz
sheets, which pool channel models A and B in one block, are not kept):
row 1 names the companies, first for channel model A (from column I or J),
then, after the column "Channel model B", for channel model B; each block ends
with "Mean", "Var" and "Number of samples". Columns B to F describe the
configuration (RIT, antenna and TXRU mapping, scheme, numerology, frame
structure) on the row of the average; the next row holds the 5th percentile.
Section rows name the link ("DL Spectral efficiency" / "UL ...") and the
duplexing ("FDD" / "TDD").

Overhead sheet (``DL_OH``): per company the DL overhead after the agreed
PDCCH and guard-period assumptions ("Total OH (%) w/ OH2") and its parts
(resource elements of DM-RS, CSI-RS, CSI-IM, TRS, SSB, PDCCH, the guard
period's DL half, the total and the overhead total), with the antenna
configuration and frame structure, for every block ("Frequency Range
1 - TDD", "Assumption: 20 MHz BW, 30kHz SCS, 10ms duration", ...). The
reported spectral efficiencies are normalized to this overhead (TR 37.910
Clause 5.1: overhead = REs not used for data over the REs of the effective
bandwidth-time product, 50 % of the guard period counted as DL overhead).

For every row the JSON keeps the company values, their mean, minimum and
maximum and the count, and checks the mean against the sheet's own "Mean".

Usage:  python tools/extract_imt2020_se.py <dir with the 3 xlsx> [out.json]
"""
from __future__ import annotations

import glob
import json
import os
import sys

WORKBOOKS = {"InH-eMBB": "01 InH-eMBB", "DenseUrban-eMBB": "02 DenseUrban-eMBB", "Rural-eMBB": "03 Rural-eMBB"}


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def _txt(v):
    return " ".join(str(v).split()) if v is not None else None


def read_results(ws):
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]
    names = [_txt(v) for v in hdr]
    try:
        b0 = names.index("Channel model B")
    except ValueError:
        raise ValueError(f"{ws.title}: no 'Channel model B' column")
    means = [c for c, v in enumerate(names) if v == "Mean"]
    if len(means) != 2 or not means[0] < b0 < means[1]:
        raise ValueError(f"{ws.title}: unexpected Mean columns {means}")
    try:
        req = names.index("Req.")
    except ValueError:
        raise ValueError(f"{ws.title}: no 'Req.' column")
    label = req                     # metric label column ("Average ..." / "5th percentile ...")
    bw_col = names.index("Bandwidth [MHz]") if "Bandwidth [MHz]" in names else None
    blocks = {"A": [c for c in range(req + 2, means[0]) if names[c]],
              "B": [c for c in range(b0 + 1, means[1]) if names[c]]}
    mean_col = {"A": means[0], "B": means[1]}
    out = []
    link = duplex = None
    desc = {}
    for r, row in enumerate(rows[1:], start=2):
        a, b = _txt(row[0]), _txt(row[1])
        if a and "spectral efficienc" in a.lower():
            link = "UL" if a.upper().startswith("UL") else "DL"
        if b in ("FDD", "TDD") and not _txt(row[2]):
            duplex = b
            continue
        lab = _txt(row[label])
        if not lab:
            continue
        low = lab.lower()
        metric = "avg" if low.startswith("average") else ("p5" if low.startswith("5th") else None)
        if metric is None:
            continue
        if metric == "avg" and any(_txt(row[c]) for c in range(1, 6)):
            desc = dict(rit=_txt(row[1]), antenna=_txt(row[2]), scheme=_txt(row[3]), numerology=_txt(row[4]),
                        frame=_txt(row[5]), row=r)
            if bw_col is not None:
                desc["bandwidth_mhz"] = _num(row[bw_col])
            out.append(dict(link=link, duplex=duplex, **desc, requirement={}, A={}, B={}))
        if not out:
            continue
        ent = out[-1]
        ent["requirement"][metric] = _num(row[req + 1])
        for m in ("A", "B"):
            vals = {names[c]: _num(row[c]) for c in blocks[m] if _num(row[c]) is not None}
            if not vals:
                continue
            v = list(vals.values())
            mean = sum(v) / len(v)
            sheet_mean = _num(row[mean_col[m]])
            if sheet_mean is not None and abs(sheet_mean - mean) > 1e-6 * max(1.0, abs(mean)):
                raise ValueError(f"{ws.title} row {r} model {m}: mean {mean} != sheet {sheet_mean}")
            ent[m][metric] = dict(companies=vals, mean=mean, min=min(v), max=max(v), n=len(v))
    return [e for e in out if e["A"] or e["B"]]


#: DL_OH columns kept per row (resource elements per 10 ms after the agreed "OH2" assumptions)
PARTS = {"dmrs": "DMRS", "csirs": "CSI-RS", "csi_im": "CSI-IM", "trs": "TRS", "ssb": "SSB", "pdcch": "PDCCH",
         "gp": "GP(50%)", "total_re": "Total RE w/ OH2", "oh_re": "Total OH RE w/ OH2"}


def read_overhead(ws):
    rows = list(ws.iter_rows(values_only=True))
    out = []
    block = None
    cols = None
    for r, row in enumerate(rows, start=1):
        b = _txt(row[1])
        if b and (b.startswith("Frequency Range") or b.startswith("Assumption")):
            if b.startswith("Frequency Range"):
                block = dict(range=b)
            else:
                block = dict(block or {}, assumption=b)
            cols = None
            continue
        names = [_txt(v) for v in row]
        if any(n and n.startswith("Total OH (%) w/ OH2") for n in names):
            cols = {n: c for c, n in enumerate(names) if n}
            continue
        if cols is None or not b or _num(row[0]) is None:
            continue
        oh2 = _num(row[cols["Total OH (%) w/ OH2"]])
        if oh2 is None:
            continue
        ent = dict(block, company=b, antenna=_txt(row[2]), oh2_percent=oh2, row=r)
        frame = cols.get("TDD Frame Structure")
        if frame is not None:
            ent["frame"] = _txt(row[frame])
        parts = {}
        for key, name in PARTS.items():
            if name in cols and _num(row[cols[name]]) is not None:
                parts[key] = _num(row[cols[name]])
        if parts:
            ent["parts"] = parts
        out.append(ent)
    return out


def main(src, dst):
    import openpyxl
    data = dict(source="3GPP TR 37.910 V19.0.0 Annex B.4.1, attachment B.4.1_eMBB_SE.zip "
                       "(IMT-2020 self-evaluation, eMBB spectral efficiency, every company's result)",
                units=dict(avg="bit/s/Hz/TRxP", p5="bit/s/Hz"), environments={})
    for env, stem in WORKBOOKS.items():
        files = glob.glob(os.path.join(src, f"SpectralEfficiency - {stem}*.xlsx"))
        if len(files) != 1:
            raise SystemExit(f"{env}: expected one workbook, found {files}")
        wb = openpyxl.load_workbook(files[0], data_only=True)
        sheets = {}
        for name in wb.sheetnames:
            if not name.startswith("Results_") or "LargerBW" in name:
                continue
            hdr = [_txt(v) for v in next(wb[name].iter_rows(min_row=1, max_row=1, values_only=True))]
            if "Channel model B" not in hdr:
                print(f"{env}: {name} has one block ({hdr[0]!r}), skipped")
                continue
            sheets[name] = read_results(wb[name])
        data["environments"][env] = dict(workbook=os.path.basename(files[0]), results=sheets,
                                         dl_overhead=read_overhead(wb["DL_OH"]))
        n = sum(len(v) for v in sheets.values())
        print(f"{env}: {n} configurations in {len(sheets)} sheets, "
              f"{len(data['environments'][env]['dl_overhead'])} overhead rows")
    with open(dst, "w") as f:
        json.dump(data, f, indent=None, separators=(",", ":"))
    print("wrote", dst, os.path.getsize(dst), "bytes")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "propagon", "data",
                                                            "se_imt2020.json")
    main(sys.argv[1], out)
