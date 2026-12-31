"""Links behind many buildings: trees, several bounces and waves over the roofs, one after the other.

Runs in some ten seconds. python examples/99_whole_town.py
"""
import numpy as np

import propagon as pg

# 1. A town of blocks with streets 18 m wide, a park with trees, and a mast on a roof near the edge.
#    A real one: from propagon import atlas; scene, sources = atlas.city_scene(51.5305, -0.134, 1100, trees=True)
rng, scene = np.random.default_rng(3), pg.Scene()
for i in range(-4, 5):
    for j in range(-4, 5):
        if (i, j) != (1, 1):
            x, y = 58 * i, 48 * j
            scene.add_building([(x - 20, y - 15), (x + 20, y - 15), (x + 20, y + 15), (x - 20, y + 15)], height=rng.uniform(10, 22))
mast = np.array([-174.0 + 19, -96.0 + 14, scene.buildings[11].top + 4])
x, y = np.arange(-250, 251, 2.0), np.arange(-210, 211, 2.0)
X, Y = np.meshgrid(x, y)
trees = np.where((np.abs(X - 58) < 25) & (np.abs(Y - 48) < 20) & (rng.random(X.shape) < 0.6), 14.0, 0.0)      # their heights

# 2. People in the streets
at = np.c_[rng.uniform(-240, 240, 900), rng.uniform(-200, 200, 900), np.full(900, 1.5)]
at = at[scene.inside(at) < 0]
far = np.hypot(*(at - mast)[:, :2].T)

# 3. The same trace with one more part each time
plain = dict(scattering=True, wall_model="slab", tiles_per_user=400)
steps = [("one contact, one edge", None, {}), ("+ trees in the park", trees, {}),
         ("+ up to three contacts", trees, dict(scattering_depth=3)),
         ("+ waves over the roofs", trees, dict(scattering_depth=3, roof_waves=True))]
for fc in (0.9e9, 3.5e9):
    print(f"{fc / 1e9:g} GHz, {len(at)} places, loss in dB (median) at      40-150 m  150-300 m  300-450 m   places without a path")
    for name, heights, more in steps:
        scene.set_tree_map(heights, x, y)
        p = pg.RayTracer(scene, **plain, **more).trace(mast, at, fc)
        loss = np.where(p.valid.any(1), -p.gain_db("V"), np.inf)
        rows = [np.median(loss[(far >= a) & (far < b)]) for a, b in ((40, 150), (150, 300), (300, 450))]
        print(f"   {name:46s}" + "".join(f"{v:11.1f}" for v in rows) + f"{np.mean(~p.valid.any(1)):12.0%}")
