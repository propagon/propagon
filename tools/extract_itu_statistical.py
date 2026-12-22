#!/usr/bin/env python3
"""Read the coefficient tables of Rec. ITU-R P.2108-2 and P.2109-2 from the
text of the official PDFs (``pdftotext -layout``).

    python tools/extract_itu_statistical.py P.2108.txt P.2109.txt
"""
import json
import re
import sys
from pathlib import Path


def table(text, title, names, rows):
    """Rows of numbers following ``title``: one line per name in ``rows``."""
    part = text.replace("\u2212", "-").split(title)[-1]
    out = {}
    for key, label in rows.items():
        m = re.search(rf"^\s*{label}\s+((?:-?\d+(?:\.\d+)?\s*)+)$", part, re.M)
        v = [float(x) for x in m.group(1).split()]
        assert len(v) == len(names), (title, key, v)
        out[key] = dict(zip(names, v))
    return out


a, b = (Path(p).read_text() for p in sys.argv[1:3])
rise = {"low-rise": "Low-rise", "mid-rise": "Mid-rise", "high-rise": "High-rise"}
los = table(a, "parameters for equations (7) and (8)", "ak bk ck aC bC aV bV".split(), rise)
fres = table(a, "parameters for equations (9) and (10)", "ak bk ac bc1 bc2 bc3 bc4 cc aV bV".split(), rise)


def single(text, title, n):
    for line in text.replace("\u2212", "-").split(title)[-1].splitlines():
        v = line.split()
        if len(v) == n and all(re.fullmatch(r"-?\d+(\.\d+)?", x) for x in v):
            return [float(x) for x in v]


nlos = dict(zip("a1 a2 b1 b2 g1 g2".split(), single(a, "parameters for equation (13)", 6)))
clear = dict(zip("t1 t2 s1 s2".split(), single(a, "Parameters for LoS clutter loss in equation (15)", 4)))
bel = table(b, "Model coefficients", "r s t u v w x y z".split(),
            {"traditional": "Traditional", "thermally-efficient": "Thermally-"})
out = {"source": "Rec. ITU-R P.2108-2 Tables 7-10 and Rec. ITU-R P.2109-2 Table 1",
       "P.2108-2": {"los": los, "fresnel": fres, "nlos": nlos, "clear": clear}, "P.2109-2": bel}
Path(__file__).resolve().parents[1].joinpath("propagon/data/itu_statistical.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out)[:1500])
