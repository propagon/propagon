"""Scenario files (2.10): trace a city once, save it as one .pgs file, open it anywhere.

Runs on the CPU with NumPy in about half a minute. Writes my-city.pgs in a temporary folder.
"""
import os
import tempfile

import numpy as np

import propagon as pg
from propagon import atlas

# 1. A 3 x 3 block city, two base stations and a street-level grid of users every 5 m
scene = pg.city_grid(3, 3, seed=1)
bs = np.array([[-60.0, -60.0, 35.0], [60.0, 60.0, 30.0]])
grid = atlas.user_grid(scene, half_size=100, spacing=5, height=1.5)
print(f"{len(grid.positions)} outdoor users on the grid")

# 2. Trace every base station to every user, and the base stations to each other, at two carriers
sc = atlas.trace_scenario("my-city", scene, {"bs": bs}, {"grid": grid, "bs": bs},
                          carriers=[3.5e9, 28e9], pairs=[("bs", "grid"), ("bs", "bs")],
                          max_depth=2, diffraction=True, max_paths=32)
path = os.path.join(tempfile.mkdtemp(), "my-city.pgs")
sc.save(path)
print(f"saved {path}: {os.path.getsize(path) / 1e6:.1f} MB")

# 3. Open the file again: the paths come back as propagon.Paths, ready for any antenna
sc = atlas.load(path)
print("summary:", {k: v for k, v in sc.summary().items() if k in ("name", "carriers", "transmitters", "receivers")})
p = sc.paths("bs", "grid", 28e9, tx_index=0)
gain = p.gain_db()
print(f"28 GHz from BS 0: {np.isfinite(gain).mean():.0%} of users reached, median gain {np.median(gain[np.isfinite(gain)]):.1f} dB")

# 4. Trace the same scene and devices at another carrier and add it to the file
sc.retrace(60e9)
p60 = sc.paths("bs", "grid", 60e9, tx_index=0)
g60 = p60.gain_db()
print(f"60 GHz from BS 0: median gain {np.median(g60[np.isfinite(g60)]):.1f} dB")
