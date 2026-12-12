"""Extract the TR 38.901 Clause 7.7 link-level models (CDL-A..E, TDL-A..E),
the delay-scaling examples (Tables 7.7.3-1/2) and the angle-scaling
reference factors (Table 7.7.5.1-1) from the 3GPP Word file.

Source: https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/38901-j50.zip
Optionally also from TS 36.104 Annex B (EPA/EVA/ETU, Table B.5.2-1 correlation
levels) and TR 37.885 Sec. 6.2.3.1 (V2X CDLs):
https://www.3gpp.org/ftp/Specs/archive/36_series/36.104/36104-j20.zip
https://www.3gpp.org/ftp/Specs/archive/37_series/37.885/37885-f30.zip

Usage:  python tools/extract_38901_cdl_tables.py 38901-j50.docx propagon/data/tr38901_cdl.json \
            [36104-j20.docx 37885-f30.docx]
"""
import json
import re
import sys

import docx
from extract_38901_sc_tables import table_after


def num(s):
    s = s.replace("−", "-").strip()
    return None if s in ("", "N/A") else float(s)


def cdl(doc, caption):
    t = table_after(doc, caption)
    hdr = t[0]
    pas = "Cluster PAS" in hdr
    clusters = []
    for r in t[1:]:
        if r[0].startswith("Per-Cluster") or r[0] == "Parameter":
            continue
        if r[0] == "Value":
            v = [num(x) for x in r[1:]]
            per = dict(zip(("c_asd", "c_asa", "c_zsd", "c_zsa", "xpr_db"), v))
            break
        off = 2 if pas else 1
        los = pas and r[1].lower().startswith("specular")
        d, p, aod, aoa, zod, zoa = (num(x) for x in r[off:off + 6])
        clusters.append({"delay": d, "power_db": p, "aod": aod, "aoa": aoa,
                         "zod": zod, "zoa": zoa, "los": bool(los)})
    return {"clusters": clusters, **per}


def cdl_abs(doc, caption):
    """37.885 CDL: absolute delays in ns; cluster 1 split in a specular (LOS) row
    and a Laplacian row at the same delay, as in 38.901 CDL-D/E."""
    t = table_after(doc, caption)
    clusters, per = [], None
    rows = [r for r in t[1:] if not (r[0].startswith("Per-Cluster") or r[0] == "Parameter")]
    for i, r in enumerate(rows):
        if r[0] == "Value":
            per = dict(zip(("c_asd", "c_asa", "c_zsd", "c_zsa", "xpr_db"), (num(x) for x in r[1:])))
            break
        split = r[0] != "" and i + 1 < len(rows) and rows[i + 1][0] == ""
        d, p, aod, aoa, zod, zoa = (num(x) for x in r[1:7])
        clusters.append({"delay_ns": d, "power_db": p, "aod": aod, "aoa": aoa,
                         "zod": zod, "zoa": zoa, "los": bool(split)})
    return {"clusters": clusters, **per}


def tdl(doc, caption):
    t = table_after(doc, caption)
    taps, k1 = [], None
    for r in t[1:]:
        if r[0].startswith("NOTE"):
            m = re.search(r"K1\s*=\s*([-\d.]+)\s*dB", r[0])
            k1 = float(m.group(1))
            continue
        taps.append({"delay": num(r[1]), "power_db": num(r[2]),
                     "los": r[3].upper().startswith("LOS")})
    return {"taps": taps, "k1_db": k1}


def main(src, dst):
    doc = docx.Document(src)
    out = {"source": "3GPP TR 38.901 V19.5.0 (38901-j50), Clause 7.7: Tables 7.7.1-1..5, "
                     "7.7.2-1..5, 7.7.3-1, 7.7.3-2, 7.7.5.1-1",
           "cdl": {}, "tdl": {}}
    for i, m in enumerate("ABCDE", 1):
        out["cdl"][m] = cdl(doc, f"Table 7.7.1-{i}")
        out["tdl"][m] = tdl(doc, f"Table 7.7.2-{i}")
    t = table_after(doc, "Table 7.7.3-1")
    out["delay_spread_examples_ns"] = {r[0]: num(r[1].replace("ns", "")) for r in t[1:]}
    t = table_after(doc, "Table 7.7.3-2")
    freqs = [num(x) for x in t[1][1:]]
    scen, ex = None, {}
    for r in t[2:]:
        scen = r[0] or scen
        vals = [num(x) for x in r[2:]]
        prof = r[1].replace("-delay profile", "").strip().lower()
        if len(vals) == 1:      # O2I rows: one value for all frequencies
            vals = vals * len(freqs)
        ex.setdefault(scen, {})[prof] = vals
    out["delay_spread_scenarios_ns"] = {"fc_ghz": freqs, "values": ex}
    t = table_after(doc, "Table 7.7.5.1-1")
    keys = ("aod", "aoa", "zoa", "zod")
    sf, cur = {}, None
    for r in t[1:]:
        if r[0].startswith("NOTE"):
            continue
        cur = r[0].replace("CDL-", "") or cur
        d = sf.setdefault(cur, {k: [] for k in keys})
        for j, k in enumerate(keys):
            a, s = num(r[1 + 2 * j]), num(r[2 + 2 * j])
            if a is not None:            # skip a stray cell (CDL-E row 4) with no desired AS
                d[k].append([a, s])
    out["angle_scale_factors"] = sf
    if len(sys.argv) > 3:
        d104 = docx.Document(sys.argv[3])
        out["source"] += "; 3GPP TS 36.104 V19.2.0 (36104-j20) Tables B.2-1..3, B.5.2-1"
        lte = {}
        for i, m in enumerate(("EPA", "EVA", "ETU"), 1):
            t = table_after(d104, f"Table B.2-{i}")
            lte[m] = [[num(r[0]), num(r[1])] for r in t[1:]]
        out["lte"] = {"taps_ns_db": lte, "max_doppler_hz": [5, 70, 300]}
        t = table_after(d104, "Table B.5.2-1")
        v = [num(x) for x in t[2]]
        out["lte"]["correlation"] = {lvl: {"alpha": v[2 * k], "beta": v[2 * k + 1]}
                                     for k, lvl in enumerate(("low", "medium", "high"))}
    if len(sys.argv) > 4:
        d885 = docx.Document(sys.argv[4])
        out["source"] += "; 3GPP TR 37.885 V15.3.0 (37885-f30) Tables 6.2.3.1-1..5"
        names = ("Urban-LOS", "Urban-NLOS", "Urban-NLOSv", "Highway-LOS", "Highway-NLOSv")
        out["v2x"] = {n: cdl_abs(d885, f"Table 6.2.3.1-{i}") for i, n in enumerate(names, 1)}
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
