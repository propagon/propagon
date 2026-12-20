"""Build propagon/data/imt2030_38914.json from 3GPP TR 38.914 (study on 6G
scenarios and requirements).

Source: 3GPP TR 38.914 V20.1.0, 38914-k10.docx from
https://www.3gpp.org/ftp/Specs/latest/Rel-20/38_series/38914-k10.zip.

The JSON holds

* ``scenarios``: the attributes of every deployment scenario of clause 4
  (Tables 4.1-1 to 4.14-1), as {attribute: [lines]} keyed by the table
  caption, the lines as the report prints them;
* ``requirements``: the KPI targets of clause 5.1, which TR 38.914 takes
  from Report ITU-R M.[IMT-2030.TECH PERF REQ] plus the 3GPP-internal ones,
  read from Tables 5.1.3-1, 5.1.4-1, 5.1.5-1, 5.1.11-2, 5.1.14-1, 5.1.16-1,
  5.1.17-1 and from the requirement sentences of clauses 5.1.1, 5.1.2,
  5.1.6 to 5.1.10 and 5.1.13 (numbers parsed from the text);
* ``tables``: every clause 5.1 table cell by cell, for reference;
* ``ts38306``: the constants of the NR max data rate formula of TS 38.306
  V19.5.0 clause 4.1.2 (38306-j50.docx, Rel-19): ``r_max`` and the
  overhead per frequency range and direction, used for the peak data rate
  and peak spectral efficiency.

Usage:  python tools/extract_38914.py <38914-k10.docx> <38306-j50.docx> [out.json]
"""
from __future__ import annotations

import json
import os
import re
import sys

import docx
from docx.oxml.ns import qn


def items(doc):
    """Paragraph texts and tables in document order, with the last caption."""
    out, cap, ti = [], None, 0
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = "".join(x.text or "" for x in el.iter(qn("w:t"))).strip()
            if t.startswith("Table "):
                cap = t
            out.append(("p", t))
        elif el.tag == qn("w:tbl"):
            out.append(("t", cap, doc.tables[ti]))
            ti += 1
    return out


def cells(tb):
    return [[c.text.strip() for c in r.cells] for r in tb.rows]


def num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def ts38306(src):
    """Rmax and the overheads OH(j) of TS 38.306 clause 4.1.2."""
    ps = [p.text.strip() for p in docx.Document(src).paragraphs]
    i = next(k for k, t in enumerate(ps) if t.startswith("4.1.2") and "max data rate" in t
             and any(u.startswith("Rmax") for u in ps[k:k + 10]))            # the clause, not its contents line
    body = ps[i:i + 30]
    m = next(re.match(r"Rmax = (\d+)/(\d+)", t) for t in body if t.startswith("Rmax"))
    oh = {}
    for t in body:
        q = re.match(r"(0\.\d+), for frequency range (FR\d) for (DL|UL)", t)
        if q:
            oh[f"{q.group(2)}_{q.group(3)}"] = float(q.group(1))
    return dict(source="3GPP TS 38.306 V19.5.0 clause 4.1.2, 38306-j50.docx", r_max=int(m.group(1)) / int(m.group(2)),
                r_max_text=f"{m.group(1)}/{m.group(2)}", overhead=oh)


def main(src, src306, dst):
    doc = docx.Document(src)
    it = items(doc)
    text = "\n".join(x[1] for x in it if x[0] == "p")
    tables, scen = {}, {}
    for x in it:
        if x[0] != "t" or not x[1]:
            continue
        cap, rows = x[1], cells(x[2])
        key = cap.split(":")[0].replace("Table ", "")
        tables[key] = dict(caption=cap, rows=rows)
        if key.startswith("4.") and len(rows[0]) == 2:
            scen[cap.split(":", 1)[1].strip()] = {r[0].split("\n")[0].strip(): [ln.strip() for ln in r[1].split("\n")
                                                                                if ln.strip()] for r in rows[1:]}

    def scen_rows(key, cols):
        out = {}
        last = None
        for r in tables[key]["rows"][1:]:
            name = r[0] or last                       # a vertically merged cell repeats (or leaves out) the name
            vals = [num(v) for v in r[1:1 + cols]]
            label = name if name not in out else f"{name} (ISD 4 km, optional)"   # the NOTE 1 row of the table
            out[label] = vals
            last = name
        return out

    req = {}
    se = scen_rows("5.1.5-1", 2)
    req["average_se"] = {k: dict(dl=v[0], ul=v[1]) for k, v in se.items()}
    p5 = scen_rows("5.1.4-1", 2)
    req["p5_se"] = {k: dict(dl=v[0], ul=v[1]) for k, v in p5.items()}
    ud = scen_rows("5.1.3-1", 2)
    req["p5_user_data_rate_mbps"] = {k: dict(dl=v[0], ul=v[1]) for k, v in ud.items()}
    mob = tables["5.1.11-2"]["rows"][1:]
    req["mobility"] = []
    last = None
    for r in mob:
        name = r[0] or last
        last = name
        req["mobility"].append(dict(scenario=name, link_rate=num(r[1]), speed_kmh=num(r[2])))
    req["positioning_h90_m"] = {r[0]: num(r[1]) for r in tables["5.1.14-1"]["rows"][1:]}
    sens = tables["5.1.17-1"]["rows"]
    req["sensing"] = {sens[0][j]: {r[0]: r[j] for r in sens[1:]} for j in (1, 2)}
    comp = tables["5.1.16-1"]["rows"]
    req["composite"] = dict(zip(comp[0], comp[1]))

    def find(pat, cast=float):
        m = re.search(pat, text)
        if not m:
            raise ValueError(f"not found in TR 38.914: {pat}")
        return cast(m.group(1))
    req["peak_data_rate_gbps"] = dict(dl=find(r"downlink peak data rate is (\d+) Gbit/s"),
                                      ul=find(r"uplink peak data rate is (\d+) Gbit/s"))
    req["peak_se"] = dict(dl=find(r"Downlink peak spectral efficiency is (\d+) bit/s/Hz"),
                          ul=find(r"Uplink peak spectral efficiency is (\d+) bit/s/Hz"))
    req["area_traffic_capacity_mbps_m2"] = dict(scenario="Indoor Hotspot",
                                                dl=find(r"area traffic capacity in the downlink is (\d+) Mbit/s"))
    req["user_plane_latency_ms"] = dict(IC=find(r"-\s*(\d+)\s*ms for IC"), HRLLC=find(r"-\s*(\d+)\s*ms for HRLLC"))
    req["control_plane_latency_ms"] = find(r"requirement for control plane latency is (\d+) ms")
    req["connection_density_per_km2"] = 10.0 ** find(r"connection density is 10(\d) devices")
    req["reliability"] = dict(success=1 - 10.0 ** -find(r"requirement for the reliability is 1-10-(\d)"),
                              bytes=find(r"PDU \(protocol data unit\) of (\d+) bytes"),
                              within_ms=find(r"bytes within (\d+) ms"), scenario="Indoor Factory")
    req["bandwidth_mhz"] = find(r"requirement for bandwidth is at least (\d+) MHz")
    req["peak_assumed_bandwidth_mhz"] = find(r"assuming (\d+) MHz aggregated bandwidth")
    out = dict(source="3GPP TR 38.914 V20.1.0 (Release 20), Study on 6G Scenarios and Requirements, 38914-k10.docx",
               requirements=req, scenarios=scen, tables={k: v for k, v in tables.items() if k.startswith("5.")},
               ts38306=ts38306(src306))
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dst, len(scen), "scenarios")
    print(json.dumps(req, indent=1))


if __name__ == "__main__":
    src, src306 = sys.argv[1], sys.argv[2]
    dst = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "propagon", "data",
                                                            "imt2030_38914.json")
    main(src, src306, dst)
