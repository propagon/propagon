"""Ray tracing on a real city block: paths, a coverage map and a MIMO channel.

Runs offline on the bundled Overture buildings around 1130 S Michigan Ave, Chicago.
"""
from pathlib import Path

import numpy as np

import propagon as pg

# 1. Trace the paths from a rooftop base station to street-level users in Chicago
data = Path(__file__).resolve().parents[1] / "tests" / "data" / "chicago_1130_s_michigan.geojson"
scene = pg.from_geojson(data, center=(41.8685, -87.6244), radius_m=150)

rt = pg.RayTracer(scene, max_depth=2, diffraction=True, scattering=True, roughness=0.002)
tx = np.array([12.0, -20.0, 25.0])                      # a street-side small cell on Michigan Ave
rx = np.array([[40.0, 60.0, 1.5], [60.0, 40.0, 1.5], [40.0, -60.0, 1.5]])
paths = rt.trace(tx, rx, fc=28e9)
print(paths.summary())
for i in range(len(rx)):
    g = paths.gain_db()[i]
    print(f"RX {i}: {paths.n_paths[i]} paths, gain {g:.1f} dB, "
          f"delay spread {paths.delay_spread()[i] * 1e9:.0f} ns, LOS {paths.los()[i]}")

# a coverage map (path gain, dB) and a 4x8 dual-polarized channel for one user
x = np.linspace(-140, 140, 29)
cov = rt.coverage(tx, x, x, z=1.5, fc=28e9)
print("median outdoor gain:", np.nanmedian(np.where(np.isfinite(cov["gain_db"]), cov["gain_db"], np.nan)))
bs = pg.AntennaArray(rows=4, cols=8, polarization="X", element="3gpp")
ch = paths.to_channel(tx_array=bs, rx_index=[0])[0]
H = ch.frequency_response(100e6, 64)
print("H shape:", H.shape)
