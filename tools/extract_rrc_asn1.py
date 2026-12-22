"""Build propagon/stack/data/rrc_asn1.json: the message definitions of
TS 38.331 as a compact type table for :mod:`propagon.stack.asn1`.

Source: TS 38.331 V19.5.0 (38331-j50.docx in
https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/38331-j50.zip). The
ASN.1 stands between the lines ``-- ASN1START`` and ``-- ASN1STOP``; the
modules NR-RRC-Definitions, PC5-RRC-Definitions and NR-InterNodeDefinitions
are read completely; of the module NR-UE-Variables only the two inputs of the
integrity code are read, the only UE variables that are ever encoded. The
table keeps names, order, optionality, defaults, constraints and extension
markers, which is all that the unaligned packed encoding rules need.

Usage:  python tools/extract_rrc_asn1.py <38331-j50.docx or its ASN.1 text> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from propagon.stack.asn1c import compile_asn1  # noqa: E402

OUT = ROOT / "propagon" / "stack" / "data" / "rrc_asn1.json"
MODULES = ("NR-RRC-Definitions", "PC5-RRC-Definitions", "NR-InterNodeDefinitions")
VARIABLES = ("VarResumeMAC-Input", "VarShortMAC-Input")


def asn1_text(path: Path) -> str:
    """The ASN.1 of the specification, one line per paragraph."""
    if path.suffix != ".docx":
        lines = path.read_text().split("\n")
    else:
        import docx
        from docx.oxml.ns import qn
        lines = ["".join("\t" if t.tag == qn("w:tab") else t.text or "" for t in p.iter(qn("w:t"), qn("w:tab")))
                 for p in docx.Document(str(path)).element.body.iter(qn("w:p"))]
    out, on = [], False
    for s in lines:
        s = s.replace("\xa0", " ")
        if s.strip().startswith("-- ASN1ST"):
            on = "START" in s
        elif on:
            out.append(re.sub(r"--.*", "", s))
    return "\n".join(out)


def extract(text: str) -> dict:
    """The table: the types of ``MODULES`` and those of ``VARIABLES``."""
    parts = []
    for name in MODULES:
        a = text.index(name + " DEFINITIONS")
        parts.append(text[a:re.compile(r"^END\b", re.M).search(text, a).end()])
    d = compile_asn1("\n".join(parts), "TS 38.331 V19.5.0")
    first = {k: v for k, v in compile_asn1(text)["types"].items() if k in VARIABLES}
    return dict(source=d["source"], modules=d["modules"], types=first | d["types"], constants=d["constants"])


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    d = extract(asn1_text(src))
    out.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    print(f"{len(d['types'])} types, {len(d['constants'])} constants, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
