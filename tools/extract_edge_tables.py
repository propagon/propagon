"""Build propagon/stack/data/edge_tables.json: messages about servers at the
edge of the network, and neural networks that are split between a phone and a
server.

Sources (all from https://www.3gpp.org/ftp/Specs/archive/):

* TS 24.501 V19.9.0 (24501-j90.docx): codes of the session management
  messages, Table 9.7.2; types of a payload, Table 9.11.3.40.1; identifiers
  of the information elements, Tables 8.2.11.1.1 and 8.3.9.1.1;
* TS 24.008 V20.2.0 (24008-k20.docx): containers in the protocol
  configuration options, Table 10.5.154;
* TS 22.261 V20.8.1 (22261-k81.docx): requirements for neural networks that
  are split between a phone and a server, Table 7.10.1-1;
* TR 22.874 V18.2.0 (22874-i20.docx, converted from 22874-i20.doc with
  ``soffice --headless --convert-to docx``): bytes between the layers of
  AlexNet and VGG-16, Tables 5.1.1-1 and 5.1.1-2, and their operations,
  Clause 5.1.1.

Usage:  python tools/extract_edge_tables.py <folder with the four .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from extract_l2_tables import blocks, table
from extract_l3_tables import codes, text, value

OUT = Path(__file__).resolve().parents[1] / "propagon" / "stack" / "data" / "edge_tables.json"


def containers(rows) -> dict:
    """Container identifiers of the additional parameters that go to the
    phone (``"down"``) and to the network (``"up"``)."""
    cell = max((c for r in rows for c in r), key=len)
    up, down = cell.split("MS to network direction:")[1].split("Network to MS direction:")
    out = {}
    for name, part in (("up", up), ("down", down)):
        found = re.findall(r"([0-9A-F]{4})H \((EAS rediscovery[^)]*(?:\([^)]*\)[^)]*)*)\)", part)
        out[name] = {t.strip(): int(h, 16) for h, t in found}
    return out


def elements(rows) -> dict:
    """Identifiers of the optional information elements of a message."""
    return {r[1].strip(): int(r[0], 16) for r in rows if re.fullmatch(r"[0-9A-F]{2}", r[0].strip())}


def splits(rows) -> list:
    """[what the phone does, MByte to the server, Mbit/s at 30 pictures per
    second] for every split point; None: nothing is sent."""
    out = []
    for r in rows[1:]:
        name = re.search(r"\((.*?)\)", r[0].replace("\n", " ")).group(1)
        out.append([name] + [None if "N/A" in c else value(c) for c in r[1:3]])
    return out


def requirements(rows) -> dict:
    """Service -> ``up`` and ``down``: longest delay (ms), rate (Mbit/s) and
    size (MByte) of what is sent; None where the table is empty."""
    def number(cell, unit):
        return round(value(cell) * unit, 9) if re.search(r"\d", cell) else None

    def side(delay, rate, size):
        return dict(delay_ms=number(delay, 1), mbps=number(rate, 1), mbyte=number(size, 1e-3 if "kB" in size else 1))
    return {r[9].strip(): dict(up=side(*r[:3]), down=side(*r[5:8])) for r in rows[2:] if len(r) == 10}


def main():
    src = Path(sys.argv[1])
    find = lambda k: next(iter(sorted(src.rglob(k + "*.docx"))))  # noqa: E731
    t24, _ = blocks(find("24501"), text)
    t008, _ = blocks(find("24008"), text)
    t261, _ = blocks(find("22261"), text)
    t874, p874 = blocks(find("22874"), text)
    down, change = elements(table(t24, "Table 8.2.11.1.1:")), elements(table(t24, "Table 8.3.9.1.1:"))
    said = next(m for m in (re.search(r"AlexNet.*?VGG-16.*?require ([\d.]+)M, ([\d.]+)G", p) for p in p874) if m)
    data = dict(
        sources=dict(nas="TS 24.501 V19.9.0 Tables 8.2.11.1.1, 8.3.9.1.1, 9.7.2 and 9.11.3.40.1",
                     containers="TS 24.008 V20.2.0 Table 10.5.154",
                     splits="TR 22.874 V18.2.0 Tables 5.1.1-1 and 5.1.1-2",
                     operations="TR 22.874 V18.2.0 Clause 5.1.1",
                     requirements="TS 22.261 V20.8.1 Table 7.10.1-1"),
        nas=dict(message=codes(table(t24, "Table 9.7.2:"), 8), payload=codes(table(t24, "Table 9.11.3.40.1:"), 4),
                 element={"PDU session ID": down["PDU session ID"], "Extended protocol configuration options":
                          change["Extended protocol configuration options"]}),
        containers=containers(table(t008, "Table 10.5.154/")),
        splits={"AlexNet": splits(table(t874, "Table 5.1.1-1:")), "VGG-16": splits(table(t874, "Table 5.1.1-2:"))},
        operations={"AlexNet": float(said.group(1)) * 1e6, "VGG-16": float(said.group(2)) * 1e9},
        requirements=requirements(table(t261, "Table 7.10.1-1")))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
