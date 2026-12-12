"""Materials and terrain: ITU-R P.2040 walls, layered glass, and a hill in San Francisco.

Runs offline on a bundled Copernicus GLO-30 excerpt around Twin Peaks (30 m grid).
Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence
and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA.
"""
from pathlib import Path

import numpy as np

import propagon as pg

# 1) The ITU-R P.2040-4 Table 3 library: reflection and transmission vs frequency
for name in ("itu-concrete", "itu-brick", "itu-glass", "itu-wood"):
    for fc in (3.5e9, 28e9, 100e9):
        rte, rtm, tte, ttm = pg.slab_coefficients(name, fc, cos_i=1.0)
        print(f"{name:14s} {fc / 1e9:5.1f} GHz  |R| {abs(rte):.2f}  T {pg.get_material(name).transmission_loss_db(fc):5.1f} dB")

# a double-glazed window: 4 mm glass, 16 mm air gap, 4 mm glass
pg.layered_material("double-glazing", [("itu-glass", 0.004), ("itu-vacuum", 0.016), ("itu-glass", 0.004)])
print("double glazing at 28 GHz:", round(pg.get_material("double-glazing").transmission_loss_db(28e9), 1), "dB")

# 2) Terrain: Twin Peaks, San Francisco
d = np.load(Path(__file__).resolve().parents[1] / "tests" / "data" / "sf_twin_peaks_dem.npz")
terrain = pg.Terrain(d["x"], d["y"], d["z"], origin=tuple(d["origin"]), elevation_at_origin=float(d["elevation_at_origin"]),
                     source="Copernicus DEM GLO-30")
print("terrain", terrain.z.shape, "relief", round(float(terrain.z.max() - terrain.z.min())), "m")

tx = [0.0, 0.0, 30.0]                                  # a 30 m mast on the hill
x = np.linspace(-2000, 2000, 21)
loss = pg.terrain.terrain_loss_map(terrain, tx, x, x, z_rx=1.5, fc=3.5e9)
print("Bullington diffraction loss, median / 90 %:", np.round(np.percentile(loss, [50, 90]), 1), "dB")

# 3) Ray tracing over the terrain mesh (the hill replaces the flat ground)
scene = pg.Scene()
terrain.add_to(scene, step=2)
rt = pg.RayTracer(scene, max_depth=1, diffraction=False)
rx = np.array([[1500.0, 0.0, 1.5], [-1500.0, -1500.0, 1.5]])
rx[:, 2] += terrain.height(rx[:, 0], rx[:, 1])
tx_abs = np.array(tx) + [0, 0, terrain.height(0, 0)]
paths = rt.trace(tx_abs, rx, fc=3.5e9)
print("LOS over the hill:", paths.los(), "gain", np.round(paths.gain_db(), 1), "dB")
