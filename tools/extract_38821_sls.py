"""Extract the TR 38.821 single-satellite system-level throughput results.

Sources:

* TR 38.821 V16.2.0 (https://www.3gpp.org/ftp/Specs/archive/38_series/38.821/38821-g20.zip,
  .doc; convert with ``soffice --headless --convert-to docx``): Table 4.2-2 (maximum round-trip
  delay of the transparent payload), Table 6.1.1.3-1 (one source,
  Huawei R1-1911858: UE throughput at 20 % and ~50 % resource utilization for study cases
  1, 2, 6, 7, 9, 10, 14, 15) and Table 6.1.1.3-2 (one source, Nomor R1-1913244: study case 14
  at 20 %).
* R1-1913244 (Nomor Research, RAN1#99, https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_99/Docs/
  R1-1913244.zip): Table 2 (bandwidth per beam for each frequency reuse factor), Table 3 (SLS
  configuration) and Table 4 (UE spectral efficiency and throughput).

Usage: python tools/extract_38821_sls.py 38821-g20.docx R1-1913244_SLS_calibration_results.docx \
       propagon/data/ntn_38821_sls.json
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


def huawei(doc):
    rows = table_after(doc, "Table 6.1.1.3-1")
    cases = [int(c) for c in rows[1][2:] if c.strip()]
    out, ru = {}, None
    for r in rows[2:]:
        if r[0].strip():                       # the RU label is a merged cell: first row only
            ru = "20" if "20" in r[0] else "50"
        q = {"5%": "5", "50%": "50", "95%": "95"}[r[1].strip()]
        for c, v in zip(cases, r[2:]):
            out.setdefault(str(c), {}).setdefault(ru, {})[q] = num(v)
    return {c: {ru: [d[ru][q] for q in ("5", "50", "95")] for ru in d} for c, d in out.items()}


def nomor_tr(doc):
    rows = table_after(doc, "Table 6.1.1.3-2")
    vals = {r[1].strip(): num(r[2]) for r in rows[2:]}
    return {"14": {"20": [vals["5%"], vals["50%"], vals["95%"]]}}


def round_trip(doc):
    """Table 4.2-2 maximum round-trip propagation delay of the transparent payload (service and
    feeder links): scenario A (GEO) and scenario C (LEO 600 / 1200 km), in ms."""
    row = next(r for r in table_after(doc, "Table 4.2-2") if r[0].startswith("Max Round Trip Delay"))
    geo = re.search(r"Scenario A:\s*([\d.]+)\s*ms", row[1])
    leo = re.search(r"Scenario C:.*?([\d.]+)\s*ms \(600\s*km\)\s*([\d.]+)\s*ms \(1200\s*km\)", row[2])
    return {"GEO": float(geo.group(1)), "LEO-600": float(leo.group(1)), "LEO-1200": float(leo.group(2))}


def nomor_doc(path):
    d = docx.Document(path)
    cells = [[c.text.strip() for c in r.cells] for r in d.tables[1].rows]
    bw = {}
    for r in cells[1:]:
        frf = int(num(r[0]))
        for band, v in zip(("S", "Ka"), r[1:3]):
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]
            if nums:
                bw.setdefault(band, {})[str(frf)] = nums
    cfg = {r.cells[0].text.strip(): r.cells[1].text.strip() for r in d.tables[2].rows}
    res = [[c.text.strip() for c in r.cells] for r in d.tables[3].rows][1:]
    return {
        "bandwidth_mhz_per_frf": bw,
        "configuration": cfg,
        "table4": {"ue_se_bps_hz": [num(r[1]) for r in res],
                   "ue_throughput_mbps": [num(r[2]) for r in res]},
    }


def main(tr_docx, nomor_docx, dst):
    doc = docx.Document(tr_docx)
    out = {
        "_source": ("3GPP TR 38.821 V16.2.0 Tables 6.1.1.3-1 (Huawei, R1-1911858) and 6.1.1.3-2 "
                    "(Nomor Research, R1-1913244); R1-1913244 Tables 2-4"),
        "percentiles": [5, 50, 95],
        "max_rtt_ms_transparent": round_trip(doc),
        "huawei": {
            "contribution": "R1-1911858",
            "assumptions": ("10 UEs per beam, proportional fair, TR 38.811 rural LOS probability, "
                            "HARQ processes = RTT / T_slot (TR 38.821 6.1.1.3)"),
            "ue_throughput_mbps": huawei(doc),
        },
        "nomor": {
            "contribution": "R1-1913244",
            "assumptions": ("10 UEs per beam, proportional fair, 16 HARQ processes, TR 38.811 rural "
                            "LOS probability (TR 38.821 6.1.1.3)"),
            "ue_throughput_mbps": nomor_tr(doc),
            **nomor_doc(nomor_docx),
        },
    }
    Path(dst).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
