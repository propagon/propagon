"""Reproduce the TR 38.901 Sec. 7.8.1 calibration and compare with 3GPP."""
import numpy as np

from propagon.calibration import reference, run_calibration

for scen in ("UMa", "UMi", "InH"):
    for f in (6, 30, 70):
        r = run_calibration(scen, f * 1e9, n_ue=2000, seed=1)
        cl, ref = np.median(r.coupling_loss), reference(scen, f, "coupling_loss")[9]
        print(f"{scen:3s} {f:2d} GHz  median coupling loss {cl:7.1f} dB (3GPP {ref:7.1f} dB)")
