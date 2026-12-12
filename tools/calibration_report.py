"""Run the 38.901 calibration for all cases and write a JSON report.

Usage: python tools/calibration_report.py out.json [n_ue]
"""
import json
import sys

import numpy as np

from propagon.calibration import PERCENTILES, reference, run_calibration

METRICS = ("coupling_loss", "geometry", "ds", "asd", "asa", "zsd", "zsa")
out = {"percentiles": PERCENTILES.tolist(), "cases": {}}
n_ue = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
CASES = [(s, f, 18) for s in ("UMa", "UMi", "InH") for f in (6, 30, 70)]
CASES += [("UMa", 6, 19), ("UMi", 6, 19), ("UMa", 7, 19), ("UMi", 7, 19), ("SMa", 7, 19),
          ("SMa-1732", 7, 19)]
for scen, f, rel in CASES:
    r = run_calibration(scen, f * 1e9, n_ue=n_ue, seed=1, release=rel)
    case = {}
    for m in METRICS:
        ref = reference(scen, f, m, release=rel)
        case[m] = {"propagon": np.round(r.percentiles(m), 2).tolist(),
                   "3gpp": None if ref is None else ref.tolist()}
    out["cases"][f"{scen}/{f}" + ("/rel19" if rel == 19 else "")] = case
    print(scen, f, rel, "done", file=sys.stderr)
json.dump(out, open(sys.argv[1], "w"))
