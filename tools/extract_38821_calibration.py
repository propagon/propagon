"""Extract the TR 38.821 NTN system-level calibration set-up and results.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.821/38821-g20.zip
(V16.2.0, .doc; convert with ``soffice --headless --convert-to docx``).

Reads Tables 6.1.1.1-1/-2 (satellite parameter sets 1 and 2), 6.1.1.1-3
(terminals), 6.1.1.1-6 (adjacent beam spacing, central beam), 6.1.1.1-9
(calibration cases) and 6.1.1.2-1/-2 (company-average DL/UL results).

Usage: python tools/extract_38821_calibration.py 38821-g20.docx propagon/data/calibration_38821.json
"""
import json
import re
import sys
from pathlib import Path

import docx
from extract_38901_sc_tables import table_after


def num(s):
    m = re.search(r"[-+]?\d+(\.\d+)?", s.replace("–", "-").replace("−", "-"))
    return float(m.group(0)) if m else None


def sat_set(d, cap):
    rows = table_after(d, cap)
    orbits = rows[0][1:4]                      # GEO, LEO-1200, LEO-600
    out = {o: {"altitude_km": num(a)} for o, a in zip(orbits, rows[1][1:4])}
    link, band = None, None
    for r in rows[3:]:
        label = r[0].strip()
        if label.startswith("Payload characteristics for DL"):
            link = "DL"
            continue
        if label.startswith("Payload characteristics for UL"):
            link = "UL"
            continue
        if label.startswith("NOTE") or not label:
            continue
        if label.startswith("Equivalent satellite antenna aperture"):
            band = "S" if r[1].startswith("S") else "Ka"
            # aperture: GEO, LEO (same for both LEO altitudes)
            vals = [num(x) for x in r[2:5]]
            key = "aperture_m"
        else:
            vals = [num(x) for x in r[2:5]]
            key = {"Satellite EIRP density": "eirp_dbw_mhz", "Satellite Tx max Gain": "max_gain_dbi",
                   "Satellite Rx max Gain": "max_gain_dbi", "Satellite RX max Gain": "max_gain_dbi",
                   "3dB beamwidth": "hpbw_deg", "Satellite beam diameter (Note 2)": "beam_diameter_km",
                   "G/T": "g_over_t_dbk"}.get(label)
            if key is None:
                continue
        for o, v in zip(orbits, vals):
            out[o].setdefault(link, {}).setdefault(band, {})[key] = v
    return out


def terminals(d):
    rows = table_after(d, "Table 6.1.1.1-3")
    hdr = [h.split("(")[0].strip() for h in rows[0][1:4]]   # VSAT, Handheld, Other
    out = {h: {} for h in hdr}
    keys = {"Rx Antenna gain": "rx_gain_dbi", "Antenna temperature": "antenna_temperature_k",
            "Noise figure": "noise_figure_db", "Tx transmit power": "tx_power_dbm",
            "Tx antenna gain": "tx_gain_dbi"}
    for r in rows[1:]:
        k = keys.get(r[0].strip())
        if not k:
            continue
        for h, v in zip(hdr, r[1:4]):
            if k == "tx_power_dbm":
                m = re.search(r"\(([-\d.]+) dBm\)", v)
                out[h][k] = float(m.group(1)) if m else None
            else:
                out[h][k] = num(v) if "TBD" not in v else None
    return out


def beam_layout(d):
    rows = table_after(d, "Table 6.1.1.1-6")
    out = {}
    for r in rows:
        if r[0].startswith("Adjacent beam spacing"):
            for scen, txt in (("A", r[1]), ("C2/D2", r[2])):
                vals = [float(x) for x in re.findall(r"ABS\s*=\s*([\d.]+)", txt)]
                out[scen] = {"S": {"Set 1": vals[0], "Set 2": vals[1]},
                             "Ka": {"Set 1": vals[2], "Set 2": vals[3]}}
        if r[0].startswith("Central beam bore sight direction coordinates"):
            for scen, txt in (("A", r[1]), ("C2/D2", r[2])):
                m = re.search(r"\(([-\d.]+)\s*,\s*([-\d.]+)\)", txt)
                out.setdefault("center_uv", {})[scen] = [float(m.group(1)), float(m.group(2))]
        if r[0].startswith("Central beam center elevation"):
            out["center_elevation_deg"] = {"A": num(r[1]), "C2/D2": num(r[2])}
    return out


def cases(d):
    rows = table_after(d, "Table 6.1.1.1-9")
    out = {}
    for r in rows[1:]:
        m = re.match(r"(\d+)", r[0])
        if not m:
            continue
        out[m.group(1)] = {"orbit": r[1], "set": r[2], "elevation_deg": num(r[3]),
                           "terminal": r[4], "band": "S" if r[5].startswith("S") else "Ka",
                           "reuse_option": int(num(r[6])), "priority": r[0].count("*") + 1}
    return out


def results(d, cap):
    rows = table_after(d, cap)
    out = {}
    for r in rows[2:]:
        m = re.match(r"SC(\d+)", r[0])
        if not m:
            continue
        v = [float(x) for x in r[1:10]]
        out[m.group(1)] = {"coupling_loss": v[0:3], "sir": v[3:6], "sinr": v[6:9]}
    return out


def main(src, dst):
    d = docx.Document(src)
    data = {
        "_source": "3GPP TR 38.821 V16.2.0, Tables 6.1.1.1-1/2/3/6/9 and 6.1.1.2-1/2 "
                   "(company averages at 5/50/95 %)",
        "satellite": {"Set 1": sat_set(d, "Table 6.1.1.1-1"), "Set 2": sat_set(d, "Table 6.1.1.1-2")},
        "terminal": terminals(d),
        "beams": beam_layout(d),
        "cases": cases(d),
        "dl": results(d, "Table 6.1.1.2-1"),
        "ul": results(d, "Table 6.1.1.2-2"),
    }
    Path(dst).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {dst}: {len(data['cases'])} cases")


if __name__ == "__main__":
    main(*sys.argv[1:3])
