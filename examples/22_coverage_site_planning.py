"""Coverage and site planning on a real city block (1130 S Michigan Ave, Chicago).

Three-sector site on JuliaSpace's roof: ray-traced received power, best server,
SINR and delay spread; then greedy placement of extra rooftop sites.
"""
from pathlib import Path

import numpy as np

import propagon as pg

# 1. The Chicago block and a grid of users every 10 m
data = Path(__file__).resolve().parents[1] / "tests" / "data" / "chicago_1130_s_michigan.geojson"
scene = pg.from_geojson(data, center=(41.8685, -87.6244), radius_m=150)
x = np.linspace(-140, 140, 29)

# 2. Coverage of a three-sector site: ray traced against the 3GPP model
sites = pg.Site.tri_sector([12.0, -20.0, 25.0], power_dbm=40, downtilt_deg=8)
cov = pg.coverage_map(sites, x, x, fc=3.5e9, scene=scene, method="raytrace", bandwidth=100e6, max_depth=2)
print("ray traced:", {k: round(v, 3) if isinstance(v, float) else v for k, v in cov.summary(rx_dbm=-90).items()})
cov3 = pg.coverage_map(sites, x, x, fc=3.5e9, scene=scene, method="3gpp", bandwidth=100e6)
print("3GPP UMa: ", {k: round(v, 3) if isinstance(v, float) else v for k, v in cov3.summary(rx_dbm=-90).items()})

# greedy rooftop planning at 28 GHz: maximise the share of points above -70 dBm
cands = pg.roof_candidates(scene, min_height=15, max_sites=10)
plan = pg.plan_sites(cands, x, x, n_sites=3, fc=28e9, scene=scene, method="raytrace",
                     objective="coverage", rx_dbm=-70)
for i, (k, v) in enumerate(zip(plan.selected, plan.history)):
    print(f"pick {i + 1}: roof at {cands[k].round(0)} -> coverage {100 * v:.1f} %")
