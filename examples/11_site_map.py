"""Site-specific scene: OpenStreetMap buildings, map-based LOS and a channel on the map.

Run with:  python examples/11_site_map.py            (bundled West Oakland extract)
      or:  python examples/11_site_map.py 40.7484 -73.9857 300   (downloads via Overpass)
"""
import sys
from pathlib import Path

import numpy as np

import propagon as pg

# 1. Buildings from OpenStreetMap: a bundled extract, or any place given on the command line
if len(sys.argv) >= 3:
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    radius = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
    scene = pg.fetch_osm(lat, lon, radius, cache="osm_cache.json")
else:
    scene = pg.from_osm(Path(__file__).parent.parent / "tests" / "data" / "west_oakland.osm.bz2")
print(scene.summary())

# 2. Line of sight from a rooftop base station, from the map
lo, hi = scene.bounds()
tx = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 25.0])     # rooftop-height BS at the centre
x = np.linspace(lo[0], hi[0], 80)
y = np.linspace(lo[1], hi[1], 80)
m = scene.los_map(tx, x, y, z=1.5)
print(f"LOS {np.mean(m == 1):.0%}, NLOS {np.mean(m == 0):.0%}, indoor {np.mean(m == -1):.0%} of the area")

# channels whose LOS state and indoor distance come from the map
sim = pg.Simulation("UMi", fc=28e9, seed=1, scene=scene)
bs = pg.Transmitter(tx)
for p in ([x[10], y[40], 1.5], [x[60], y[20], 1.5]):
    ch = sim.run(bs, pg.Receiver(pg.Track.static(p)))
    print(f"UE at ({p[0]:6.1f}, {p[1]:6.1f}): {ch.state:4s}  loss {ch.loss_db[0]:6.1f} dB")
scene.to_obj("site.obj")
print("wrote site.obj (open it in Blender or any 3D viewer)")
