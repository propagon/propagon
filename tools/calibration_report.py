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
for scen in ("UMa", "UMi", "InH"):
    for f in (6, 30, 70):
        r = run_calibration(scen, f * 1e9, n_ue=n_ue, seed=1)
        case = {}
        for m in METRICS:
            ref = reference(scen, f, m)
            case[m] = {"propagon": np.round(r.percentiles(m), 2).tolist(),
                       "3gpp": None if ref is None else ref.tolist()}
        out["cases"][f"{scen}/{f}"] = case
        print(scen, f, "done", file=sys.stderr)
json.dump(out, open(sys.argv[1], "w"))
