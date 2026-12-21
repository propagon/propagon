"""Reproduce the TR 38.901 Sec. 7.8 calibrations and compare with 3GPP.

Original campaign (release=18 tables): UMa, UMi, InH at 6/30/70 GHz.
Rel-19 campaign (R1-2506406, release=19 tables): UMa, UMi at 6/7 GHz, SMa at 7 GHz.
"""
import numpy as np

from propagon.calibration import reference, run_calibration

# 1. The TR 38.901 Sec. 7.8 calibration: coupling loss, geometry and spreads against the 3GPP companies
print("Original 38.901 campaign (Rel-14 to Rel-18 tables)")
for scen in ("UMa", "UMi", "InH"):
    for f in (6, 30, 70):
        r = run_calibration(scen, f * 1e9, n_ue=2000, seed=1, release=18)
        cl, ref = np.median(r.coupling_loss), reference(scen, f, "coupling_loss")[9]
        print(f"{scen:3s} {f:2d} GHz  median coupling loss {cl:7.1f} dB (3GPP {ref:7.1f} dB)")

# 2. The Release 19 campaign for 7-24 GHz, including suburban macro (SMa)
print("\nRel-19 7-24 GHz campaign (R1-2506406)")
for scen, f in (("UMa", 7), ("UMi", 7), ("SMa", 7), ("SMa-1732", 7)):
    r = run_calibration(scen, f * 1e9, n_ue=2000, seed=1, release=19)
    for m in ("coupling_loss", "geometry", "ds", "asa"):
        mine, ref = np.median(getattr(r, m)), reference(scen, f, m, release=19)[9]
        print(f"{scen:8s} {f} GHz  {m:13s} median {mine:7.1f} (3GPP {ref:7.1f})")
