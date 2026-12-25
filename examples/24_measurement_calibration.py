"""Calibrating a digital twin with measurements on the Chicago block.

Synthetic "measurements" come from a twin whose glass and concrete differ from
the library values and whose logged receiver positions carry GPS errors. The
calibration first corrects the positions (PDP alignment), then fits the
materials (path gain at all locations).
"""
from pathlib import Path

import numpy as np

import propagon as pg
from propagon.measurement import _scaled

# 1. A digital twin of the Chicago block
data = Path(__file__).resolve().parents[1] / "tests" / "data" / "chicago_1130_s_michigan.geojson"


def twin():
    return pg.from_geojson(data, center=(41.8685, -87.6244), radius_m=150)


# 2. Measurements from a twin with a different concrete (standing in for a real drive test)
truth = twin()
for k, m in enumerate(truth.materials):
    if m.name == "concrete":
        truth.materials[k] = _scaled(m, 1.8, 1.0)                 # the real walls
rng = np.random.default_rng(4)
tx = np.array([12.0, -20.0, 10.0])
rx = np.array([[40.0, 60.0, 1.5], [60.0, 40.0, 1.5], [40.0, -60.0, 1.5]])
P = pg.RayTracer(truth, max_depth=2, diffraction=True, n_rays=3000).trace(tx, rx, 6.75e9)
gps = rx + np.c_[rng.normal(0, 2.5, (len(rx), 2)), np.zeros(len(rx))]
meas = [pg.measurement_from_paths(P, i, noise_db=0.0, rx=gps[i], rng=rng) for i in range(len(rx))]

# 3. Fit the material to the measurements
scene = twin()
rt = pg.RayTracer(scene, max_depth=2, diffraction=True, n_rays=3000)
for i, m in enumerate(meas):
    # time-synchronised sounder: absolute delays are kept (align="none"). The number of paths is not compared
    # (w_unmatched=0): with the library's concrete, a weak path of the real walls can fall below the 25 dB threshold
    r = pg.calibrate_location(rt, m, "rx", d_max=6.0, coarse=1.5, loss_kw=dict(align="none", w_unmatched=0.0))
    print(f"RX {i}: GPS error {np.linalg.norm(gps[i] - rx[i]):.1f} m -> {np.linalg.norm(r.rx - rx[i]):.1f} m, "
          f"PDP loss {r.loss_before:.2f} -> {r.loss_after:.2f} ({r.n_traces} traces)")
    m.rx = r.rx
res = pg.calibrate_materials(rt, meas, ["concrete"], fit="eps")
print("concrete permittivity scale:", round(res.scales["concrete"][0], 2), "(true 1.8)")
print(f"path-gain RMSE {res.rmse_before:.2f} -> {res.rmse_after:.2f} dB")
