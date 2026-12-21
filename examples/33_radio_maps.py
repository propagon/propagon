"""Radio maps 2.0 (2.7): maps on facades, a vertical plane and a route, a beam
sweep with the best beam per point, and user positions drawn from the map.

Runs on the CPU with NumPy in a few seconds.
"""
import numpy as np

import propagon as pg
from propagon import radiomap as rm
from propagon.coverage import Site

scene = pg.city_grid(3, 3, seed=2)                     # streets along x, y = +-40
fc = 3.5e9
ant = pg.AntennaArray(4, 8, element="3gpp")            # 32-element panel
site = Site([0.0, 40.0, 25.0], power_dbm=43, antenna=ant, azimuth_deg=-90, downtilt_deg=6)
rt = pg.RayTracer(scene, max_depth=2)

# 1. A street-level map with a beam sweep: 16 beams, best beam per point
x = np.linspace(-110, 110, 56)
street = rm.ground(x, x, 1.5, scene)
book = rm.dft_codebook(ant, fc, n_az=8, n_el=2, az_range=(-60, 60), el_range=(-25, -5), orientation=(-90, 6, 0))
m = rm.radio_map([site], street, fc, tracer=rt, precoders=[book])
first = rm.radio_map([site], street, fc, tracer=rt)    # no precoder: one element of the panel
ok = street.valid & np.isfinite(m.metric("rss")) & np.isfinite(first.metric("rss"))
print("street map:", m.summary())
gain = m.metric("rss")[ok] - first.metric("rss")[ok]
print(f"beam sweep gain over a single element: median {np.median(gain):.1f} dB")
print("points served by each beam:", np.bincount(m.best_beam[0][ok], minlength=16))

# 2. Facades (one row per floor) and a vertical plane across the street
f = rm.facades(scene, spacing=4, floor_height=3)
mf = rm.radio_map([site], f, fc, tracer=rt, precoders=[book])
print(f"\nfacades: {f.n} points, {mf.coverage('rss', -90):.0%} above -90 dBm")
wall = rm.plane([0, 30.5, 15], (60, 30), 2, normal=(0, 1, 0), scene=scene)   # just outside a wall
mw = rm.radio_map([site], wall, fc, tracer=rt, precoders=[book])
g = wall.grid(mw.metric("rss"))
print("vertical plane, received power by height (dBm):",
      np.round(np.nanmedian(np.where(np.isfinite(g), g, np.nan), axis=1)[::3], 1))

# 3. A drive along a route
r = rm.route([[-110, -40], [110, -40]], spacing=5)
mr = rm.radio_map([site], r, fc, tracer=rt, precoders=[book])
print("\nroute every 20 m (dBm):", np.round(mr.metric("rss")[::4], 1))

# 4. Users where the SINR is between 0 and 20 dB, 20 to 150 m from the site
users = m.sample_positions(8, metric="sinr", min_val=0, max_val=20, min_dist=20, max_dist=150, seed=1)
print("\nsampled users:\n", np.round(users["positions"], 1), "\nSINR (dB):", np.round(users["value"], 1))
