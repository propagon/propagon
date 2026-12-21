"""Propagon System, module 5: calibration against the 3GPP IMT-2020 campaign.

Before 3GPP submitted 5G NR to ITU-R, the companies that evaluated it calibrated
their system-level simulators on the same configurations (RP-180524; averages in
TR 37.910 Annex A). This script rebuilds the ten sub-6 GHz configurations with
channel model B (antenna sub-arrays, the Dense Urban beam set, port-0 RSRP
attachment) and prints Propagon's coupling gain and DL geometry next to the mean
and the range of the companies at the 5th, 50th and 95th percentiles.

Three drops of 10 users per TRxP per case (the numbers in docs/system.md); about
8 minutes in total.
"""
import numpy as np

from propagon.system import IMT2020_CASES, calibrate_imt2020

# 1. The ten IMT-2020 configurations against the 3GPP companies
rows = []
for case in IMT2020_CASES:
    r = calibrate_imt2020(case, drops=3, seed=1)
    print(r.table())
    s = r.summary()
    rows.append((case, s))
    print()

# 2. The summary table
print("Summary: Propagon minus the 3GPP company mean (dB); 'in range' = share of the 5..95 % "
      "percentiles between the lowest and the highest company")
print(f"{'case':14s} {'CG median':>9s} {'CG in range':>11s} {'geometry median':>15s} {'max |error|':>11s} "
      f"{'in range':>8s} {'companies at median':>19s}")
for case, s in rows:
    cg, g = s["coupling_gain"], s["geometry"]
    print(f"{case:14s} {cg['median_error_db']:+9.2f} {cg['within_company_range']:11.2f} "
          f"{g['median_error_db']:+15.2f} {g['max_error_5_95_db']:11.2f} {g['within_company_range']:8.2f} "
          f"{'+/-' + format(g['company_spread_at_median_db'], '.2f'):>19s}")
med = np.array([abs(s["geometry"]["median_error_db"]) for _, s in rows])
print(f"\nGeometry median error over the ten cases: mean {med.mean():.2f} dB, largest {med.max():.2f} dB")
