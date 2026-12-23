"""Build propagon/oran/data/a1_policies.json: the JSON schemas of the A1
policy types of the O-RAN ALLIANCE for :mod:`propagon.oran.a1`.

Source, published by ETSI free of charge: ETSI TS 103 988 V9.0.0 (2025-05),
Clause 7.1.2 (common definitions, policy status) and Clause 7.2 (policy
types),
https://www.etsi.org/deliver/etsi_ts/103900_103999/103988/09.00.00_60/ts_103988v090000p.pdf

The base schema of every policy type leaves a gap for the common definitions,
which :func:`propagon.oran.policy_types` fills as Clause 7.1.3.1 describes
("compound schema"). Misprints are mended: the space in front of
``successProbability``, ``$type`` instead of ``type``, and references to the
common definitions that do not lead to the address that the document gives
them (all begin with ``/a1td/``, one has the ``#`` in the wrong place).

Usage:  python tools/extract_a1_schemas.py <103988.pdf>
(a .txt made with ``pdftotext -layout`` does as well)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "oran" / "data" / "a1_policies.json"
COMMON = "https://schemas.o-ran.org/jsonschemas/a1td/common_1.0.0"


def document(path: Path) -> tuple[str, list[str]]:
    """The title of the document and its lines without page headers."""
    text = path.read_text() if path.suffix == ".txt" else subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True, text=True).stdout
    return re.search(r"ETSI TS 103 988 V[\d.]+ \(\d{4}-\d\d\)", text)[0], [
        s.rstrip() for s in text.replace("\f", "\n").replace("\xa0", " ").split("\n")
        if s.strip() and not re.fullmatch(r"\s*(\d+\s+)?ETSI( TS 103 988 V[\d.]+ \(\d{4}-\d\d\))?", s)]


def schema(lines: list[str], start: int) -> dict:
    """The JSON object that begins in the first line with ``{`` after
    ``start``; the gap for the common definitions becomes null."""
    text = re.sub(r'(common_1\.0\.0"\s*:)(\s*[}\]])', r"\1 null\2", "\n".join(lines[start:]))
    return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]


def main(path: Path):
    title, lines = document(path)
    body = max(i for i, s in enumerate(lines) if s.startswith("7.1.2.1  "))        # behind the table of contents
    common = schema(lines, body)
    assert common["$id"] == COMMON
    status = schema(lines, next(i for i in range(body, len(lines)) if lines[i].startswith("7.1.2.2  ")))
    types, name = {}, None
    for i in range(body, len(lines)):
        s = lines[i].strip()
        if s.startswith("PolicyTypeId: "):
            name = s.split()[1]
        elif re.fullmatch(r"7\.2\.\d+\.3\.1\s+Policy schema", s):
            v = json.loads(json.dumps(schema(lines, i)).replace('" successProbability"', '"successProbability"')
                           .replace('"$type"', '"type"').replace('"#/a1td/common_1.0.0/', '"common_1.0.0#/')
                           .replace('"/a1td/common_', '"common_'))
            v["$id"] = v["$id"].replace(" ", "")
            assert v["$id"].endswith("/a1td/" + name.lower()) and v["$defs"][COMMON] is None
            del v["$defs"][COMMON]
            types[name] = v
    OUT.write_text(json.dumps({"source": title, "common": common, "status": status,
                               "types": types}, separators=(",", ":")) + "\n")
    print(f"{OUT.name}: {OUT.stat().st_size} bytes, {len(common['$defs'])} common definitions,", ", ".join(types))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
