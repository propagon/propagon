"""Build propagon/oran/data/e2ap_asn1.json and e2sm_asn1.json: the messages
of the O-RAN E2 interface as type tables for :mod:`propagon.stack.asn1`.

Sources, published by ETSI free of charge:

* E2AP v04.00: ETSI TS 104 039 V4.0.0 (2024-10), Clause 9.3,
  https://www.etsi.org/deliver/etsi_ts/104000_104099/104039/04.00.00_60/ts_104039v040000p.pdf
* E2SM v04.00 (the parts that all service models share): ETSI TS 104 040
  V4.0.0 (2024-10), Clause 6.3,
  https://www.etsi.org/deliver/etsi_ts/104000_104099/104040/04.00.00_60/ts_104040v040000p.pdf
* E2SM-KPM v06.00: ETSI TS 104 300 V6.0.0 (2026-11), Clause 8.4,
  https://www.etsi.org/deliver/etsi_ts/104300_104399/104300/06.00.00_60/ts_104300v060000p.pdf

The ASN.1 stands between the lines ``-- ASN1START`` and ``-- ASN1STOP``. The
PDF breaks long lines, also inside names and comments, and puts page headers
in between; :func:`asn1_text` mends that.

Usage:  python tools/extract_e2_asn1.py <104039.pdf> <104040.pdf> <104300.pdf> [folder for the .asn text]
(a .txt made with ``pdftotext -layout`` does as well)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from propagon.stack.asn1c import compile_asn1  # noqa: E402

OUT = ROOT / "propagon" / "oran" / "data"
TABLES = {"e2ap_asn1.json": ("ETSI TS 104 039 V4.0.0 (E2AP v04.00)", [0]),
          "e2sm_asn1.json": ("ETSI TS 104 040 V4.0.0 (E2SM v04.00), ETSI TS 104 300 V6.0.0 (E2SM-KPM v06.00)", [1, 2])}


def asn1_text(path: Path) -> str:
    """The ASN.1 of an ETSI specification, with whole lines."""
    text = path.read_text() if path.suffix == ".txt" else subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True, text=True).stdout
    lines, on = [], False
    for s in text.replace("\f", "\n").split("\n"):
        s = s.replace("\xa0", " ").replace("\u2026", "...").rstrip()
        if s.strip().startswith("-- ASN1ST"):
            on = "START" in s
        elif on and s.strip() and not re.fullmatch(r"\s*(\d+\s+)?ETSI( TS 104 \d+ V[\d.]+ \(\d{4}-\d\d\))?", s):
            lines.append(s)
    out: list[str] = []
    comment = False                                                   # the last line is a full line of comment
    for s in lines:
        words = s.strip()
        if out and "--" not in out[-1] and out[-1][-1] in "-:":       # broken at a hyphen or inside parameters
            out[-1] += words if out[-1][-1] == "-" else " " + words
        elif comment and not words.startswith("--") and "::=" not in s and len(s) - len(s.lstrip()) < 2:
            comment = len(s) > 80                                     # the rest of the comment
            continue
        elif words.endswith("--,") and "--" in out[-1]:               # ... -- a comment over
            out[-1] += " " + words                                    # two lines --,
        else:
            out.append(s)
        comment = words.startswith("--") and len(s) > 80
    return "\n".join(out) + "\n"


def main():
    texts = [asn1_text(Path(p)) for p in sys.argv[1:4]]
    if len(sys.argv) > 4:
        for name, t in zip(("e2ap", "e2sm-common", "e2sm-kpm"), texts):
            (Path(sys.argv[4]) / f"{name}.asn").write_text(t)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (source, parts) in TABLES.items():
        d = compile_asn1("\n".join(texts[i] for i in parts), source, aligned=True)
        (OUT / name).write_text(json.dumps(d, separators=(",", ":")) + "\n")
        print(f"{name}: {len(d['modules'])} modules, {len(d['types'])} types, {len(d['constants'])} constants, "
              f"{(OUT / name).stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
