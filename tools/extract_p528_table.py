#!/usr/bin/env python3
"""Read the Nakagami-Rice tables (Tables 4 and 5) of Rec. ITU-R P.528-5 from
the text of the official PDF (``pdftotext -layout``) and write
``propagon/data/p528_nakagami_rice.json``.

    python tools/extract_p528_table.py R-REC-P.528-5-202109-I.txt
"""
import json
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text().replace("\u2212", "-")
parts = [text.split("Low time percentage values for the Nakagami-Rice")[1],
         text.split("High time percentage values for the Nakagami-Rice")[1]]
rows = []
for part in parts:
    r = {}
    for line in part.splitlines():
        v = re.findall(r"-?\d+(?:\.\d+)?", line)
        if len(v) == 9 and re.fullmatch(r"[-\d.\s]+", line):
            r[float(v[0])] = [float(x) for x in v[1:]]
        if len(r) == 17:
            break
    rows.append(r)
K = sorted(rows[0])
assert K == sorted(rows[1]) and len(K) == 17, (len(rows[0]), len(rows[1]))
# The tables give the change of the loss; the model uses the change of the signal, eqs. (128)-(130) only its size.
out = {"source": "Rec. ITU-R P.528-5 (09/2021), Annex 2, Tables 4 and 5", "K": K,
       "p": [1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 99],
       "Y": [rows[0][k] + [0.0] + rows[1][k] for k in K]}
Path(__file__).resolve().parents[1].joinpath("propagon/data/p528_nakagami_rice.json").write_text(json.dumps(out))
print("17 rows of K,", len(out["p"]), "percentages")
