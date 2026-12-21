"""The last gaps to NVIDIA Sionna RT closed (2.13.1): a perfect absorber,
shoot-and-bounce radio maps, compiled ray queries and ray-traced images.

Install numba for the fast paths (``pip install propagon[fast]``); without it
everything still runs, more slowly. Writes ``city_paths.png`` and
``city_map.png`` next to where it runs.
"""
import time

import numpy as np

import propagon as pg
from propagon import radiomap as rm
from propagon.coverage import Site
from propagon.kernels import HAVE_NUMBA

print("compiled kernels:", "on" if HAVE_NUMBA else "off (pip install propagon[fast])")
scene = pg.city_grid(3, 3, seed=2)                     # streets along x, y = +-40
fc = 3.5e9
tx = np.array([-42.0, -42.0, 10.0])                    # a street crossing

# 1. A perfect absorber: a wall across the street swallows every ray that touches it
rx = np.array([[40.0, -40.0, 1.5], [20.0, -42.0, 1.5], [-42.0, 30.0, 1.5]])
before = pg.RayTracer(scene, max_depth=2).trace(tx, rx, fc)
scene.add_object(pg.objects.box(name="absorber wall", position=(0.0, -40.0, 0.0), length=0.5, width=12.0,
                                height=8.0, material="absorber"))
after = pg.RayTracer(scene, max_depth=2).trace(tx, rx, fc)
print("paths per receiver without / with the absorber:", before.valid.sum(1), after.valid.sum(1))
scene.remove("absorber wall")

# 2. A shoot-and-bounce radio map: 10 million rays, cost independent of the cell count
x = np.arange(-110, 110.1, 2.0)
street = rm.ground(x, x, 1.5, scene)
rt = pg.RayTracer(scene, max_depth=2, diffraction=False)
rm.radio_map([Site(tx)], street, fc, tracer=rt, method="sbr", samples=100_000)   # compile once
t = time.perf_counter()
m = rm.radio_map([Site(tx)], street, fc, tracer=rt, method="sbr", samples=10_000_000)
dt = time.perf_counter() - t
print(f"SBR map of {street.n} cells: {dt:.2f} s, median received power {m.summary()['median_rss_dbm']:.1f} dBm")

# 3. The same map from exact paths (one trace per cell): slower, without Monte Carlo noise
coarse = rm.ground(x[::4], x[::4], 1.5, scene)
t = time.perf_counter()
ex = rm.radio_map([Site(tx)], coarse, fc, tracer=rt)
sb = rm.radio_map([Site(tx)], coarse, fc, tracer=rt, method="sbr", samples=10_000_000)
ok = coarse.valid & (ex.path_gain[0] > 0) & (sb.path_gain[0] > 0)
d = 10 * np.log10(sb.path_gain[0][ok] / ex.path_gain[0][ok])
print(f"exact paths on {coarse.n} cells: {time.perf_counter() - t:.1f} s; SBR - exact: median {np.median(np.abs(d)):.2f} dB")

# 4. Ray-traced images: paths and the radio map in the city
paths = pg.RayTracer(scene, max_depth=2, diffraction=True).trace(tx, rx, fc)
cam = pg.Camera.overview(scene, azimuth_deg=-125, elevation_deg=40)
img, info = pg.render(scene, cam, paths=paths, filename="city_paths.png", return_info=True)
print(f"city_paths.png {img.shape[1]}x{img.shape[0]} in {info['seconds']:.1f} s")
img, info = pg.render(scene, cam, radio_map=m, transmitters=[tx],
                      filename="city_map.png", return_info=True)
print(f"city_map.png in {info['seconds']:.1f} s, colour range {info['range'][0]:.0f} to {info['range'][1]:.0f} dBm")
