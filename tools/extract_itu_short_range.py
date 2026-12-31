#!/usr/bin/env python3
"""Read the loss coefficients of Rec. ITU-R P.1238-13 (indoors) and P.1411-13
(outdoors, short range) from the official Word files (needs python-docx).

    python tools/extract_itu_short_range.py P.1238-13.docx P.1411-13.docx

Writes ``propagon/data/itu_short_range.json``. The files are on
https://www.itu.int/rec/R-REC-P.1238/en and https://www.itu.int/rec/R-REC-P.1411/en.
Only numbers and short labels are kept."""
import json
import re
import sys
from pathlib import Path

from docx import Document

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "itu_short_range.json"
ENV = {"Office": "office", "Corridor": "corridor", "Industrial": "industrial", "Conference/lecture room": "conference",
       "Urban high-rise": "urban-high-rise", "Urban low-rise/Suburban": "urban-low-rise", "Residential": "residential"}


def cells(table):
    return [[re.sub(r"\s+", " ", c.text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2011", "-")).strip()
             for c in r.cells] for r in table.rows]


def num(s):
    return float(re.sub(r"\(\d\)$", "", s.strip()).replace(" ", ""))


def span(s):
    return [float(x) for x in re.sub(r"\(\d\)$", "", s).split("-")]


def find(tables, *head):
    return [t for t in tables if [c.replace(" ", "") for c in t[0][:len(head)]] == [h.replace(" ", "") for h in head]]


def loss_1238(t, f_col, d_col, out):
    for r in t[1:]:
        if r[1] in ("LoS", "NLoS"):
            out.setdefault(ENV[r[0]], {})[r[1].lower()] = dict(
                f_ghz=span(r[f_col]), d_m=span(r[d_col]), **dict(zip(("alpha", "beta", "gamma", "sigma"), map(num, r[4:8]))))


def loss_1411(t, out):
    for r in t[1:]:
        if r[3] not in ("LoS", "NLoS"):                                    # the notes below the table
            continue
        for name in re.split(r",\s*", r[2]):
            out.setdefault(ENV[name.strip().replace("/ ", "/")], {})[r[3].lower()] = dict(
                f_ghz=span(r[0]), d_m=span(r[1]), **dict(zip(("alpha", "beta", "gamma", "sigma"), map(num, r[4:8]))))


def floors(s):
    """``{"1": 9, "2": 19}`` for tabulated floors, ``[first, each further]`` for a rule."""
    if m := re.fullmatch(r"(\d+) n", s):
        return [float(m[1])] * 2
    if m := re.fullmatch(r"(\d+) ?\+ ?(\d+) ?\(n ?- ?1\)", s):
        return [float(m[1]), float(m[2])]
    if v := re.findall(r"(\d+) \((\d) floors?\)", s):
        return {n: float(x) for x, n in v}
    return {"1": float(s)} if re.fullmatch(r"\d+", s) else None        # losses "per wall" and "house" are no floors


def main(indoor, outdoor):
    a, b = ([cells(t) for t in Document(p).tables] for p in (indoor, outdoor))
    omni, narrow, below, above = {}, {}, {}, {}
    loss_1238(find(a, "Environment", "LoS/NLoS", "Frequency range (GHz)", "Distance range (m)")[0], 2, 3, omni)
    loss_1238(find(a, "Environment", "LoS/NLoS", "Distance range (m)", "Frequency range (GHz)")[0], 3, 2, narrow)
    four, four_end, eight = find(b, "Frequency range (GHz)", "Distance range (m)", "Type of environment", "LoS/NLoS")
    loss_1411(four, below)
    loss_1411(four_end, below)
    loss_1411(eight, above)
    rows = {}
    for r in find(a, "Frequency (GHz)", "Residential", "Office", "Commercial")[0][1:]:
        if v := {k: v for k, v in zip(("residential", "office", "commercial"), map(floors, r[1:])) if v}:
            rows[r[0]] = v
    assert [len(x) for x in (omni, narrow, below, above)] == [4, 3, 3, 2]
    out = {"source": "Rec. ITU-R P.1238-13 Tables 2, 3 and 5; Rec. ITU-R P.1411-13 Tables 4 and 8 (09/2025)",
           "P.1238-13": {"loss": omni, "loss_directional": narrow, "floors": rows},
           "P.1411-13": {"below_roof": below, "above_roof": above}}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
