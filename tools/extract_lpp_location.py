"""Build propagon/twin/data/lpp_location.json: the types a phone's position and
velocity have in its measurement reports.

Source: TS 37.355 V19.4.0 (37355-j40.docx in
https://www.3gpp.org/ftp/Specs/archive/37_series/37.355/37355-j40.zip). TS
38.331 carries them as octet strings (``CommonLocationInfo-r16``) and refers
to TS 37.355 for what is inside.

Usage:  python tools/extract_lpp_location.py <37355-j40.docx>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from extract_rrc_asn1 import asn1_text  # noqa: E402

from propagon.stack.asn1c import compile_asn1  # noqa: E402

OUT = ROOT / "propagon" / "twin" / "data" / "lpp_location.json"
ROOTS = ("LocationCoordinates", "Velocity")


def main():
    text = asn1_text(Path(sys.argv[1]))
    d = compile_asn1(text + "\nX DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nUTCTime ::= OCTET STRING\nEND\n")   # not used here
    keep, todo = {}, list(ROOTS)

    def names(t):
        if isinstance(t, str):
            if t in d["types"]:
                yield t
        elif isinstance(t, list):
            for x in t:
                yield from names(x)
    while todo:
        n = todo.pop()
        if n not in keep:
            keep[n] = d["types"][n]
            todo += names(keep[n])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(dict(source="TS 37.355 V19.4.0", types=dict(sorted(keep.items()))), indent=1) + "\n")
    print(f"{len(keep)} types")


if __name__ == "__main__":
    main()
