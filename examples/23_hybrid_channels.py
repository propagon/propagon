"""Map-based hybrid channels (TR 38.901 Clause 8) on the Chicago block.

Ray-traced paths plus the stochastic random clusters of the scenario table:
delay spread, cluster counts and a MIMO channel; then a hybrid coverage map
with links that have no ray-traced path filled by the Clause 7.5 model.
"""
from pathlib import Path

import numpy as np

import propagon as pg

# 1. Ray-traced paths with 3GPP clusters around them (TR 38.901 Sec. 8.4)
data = Path(__file__).resolve().parents[1] / "tests" / "data" / "chicago_1130_s_michigan.geojson"
scene = pg.from_geojson(data, center=(41.8685, -87.6244), radius_m=150)
rt = pg.RayTracer(scene, max_depth=2, diffraction=True)
tx = np.array([12.0, -20.0, 10.0])                         # street small cell (UMi)
rx = np.array([[40.0, 60.0, 1.5], [60.0, 40.0, 1.5], [40.0, -60.0, 1.5], [-100.0, 100.0, 1.5]])
paths = rt.trace(tx, rx, fc=28e9)
hyb = pg.HybridModel("UMi", seed=1).apply(paths)
for i, L in enumerate(hyb.info["links"]):
    print(f"RX {i}: {L['state']:5s} {L['L_RT']} deterministic + {L['L_RC']} random clusters, "
          f"DS {paths.delay_spread()[i] * 1e9:5.1f} -> {hyb.delay_spread()[i] * 1e9:5.1f} ns, "
          f"gain {paths.gain_db()[i]:6.1f} -> {hyb.gain_db()[i]:6.1f} dB")

# 2. The hybrid channel for a 4 x 8 panel
bs = pg.AntennaArray(rows=4, cols=8, polarization="X", element="3gpp")
H = hyb.to_channel(tx_array=bs, rx_index=[0])[0].frequency_response(100e6, 64)
print("channel", H.shape)

# 3. A hybrid coverage map: 3GPP fills in where no ray arrives
x = np.linspace(-140, 140, 29)
cov = pg.coverage_map(pg.Site(tx), x, x, fc=28e9, scene=scene, method="hybrid", scenario="UMi",
                      hybrid=dict(no_path="3gpp"))
print("hybrid coverage:", {k: round(v, 3) if isinstance(v, float) else v for k, v in cov.summary(rx_dbm=-60).items()})
