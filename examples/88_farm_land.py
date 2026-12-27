"""Farm land (9.2): waves over hills with woods, hedges and houses.

Height maps show the ground, but no trees and houses. Over farm land the loss then comes out about 9 dB too low.
fullwave.LandWave takes them along.
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw
from propagon.terrain import fetch_tree_heights

# 1. One line over hills, with an antenna 10 m above the ground
x = np.arange(-100.0, 5001.0, 50.0)
z = 12 * np.sin(x / 500) + 5 * np.sin(x / 210 + 1)
places = np.array([1000.0, 2000.0, 3000.0, 4000.0])
bare = fw.LandWave(x, z, 868e6, height=10, radius=8.5e6)
print("bare ground: ", bare.loss_db(places, 1.5).round(1), "dB beyond free space")

# 2. A wood, two hedges and a farmhouse stand on it
land = [fw.Cover(1400, 1700, 15.0), fw.Cover(2300, 2304, 5.0), fw.Cover(3150, 3154, 5.0),
        fw.Cover(3500, 3515, 7.0, "house")]
farm = fw.LandWave(x, z, 868e6, height=10, radius=8.5e6, cover=land)
print("with cover:  ", farm.loss_db(places, 1.5).round(1), "dB beyond free space")
print(f"a crown takes {land[0].loss_db_per_m(868e6):.1f} dB per m at 868 MHz")

# 3. A real place: ground from the Copernicus height map, trees from an open map of tree heights
lat, lon, azimuth = 57.3416, 9.9803, np.radians(60.0)            # farm land in the north of Denmark
s = np.arange(0.0, 5001.0)
east, north = s * np.sin(azimuth), s * np.cos(azimuth)
la, lo = lat + north / 111320, lon + east / (111320 * np.cos(np.radians(lat)))
ground = pg.fetch_dem(la.min() - 0.005, lo.min() - 0.01, la.max() + 0.005, lo.max() + 0.01, origin=(lat, lon), remove_objects_m=150)
heights = np.asarray(ground.height(east, north))
trees = fetch_tree_heights(la, lo)
print(f"trees stand on {np.mean(trees >= 2):.0%} of the line and are up to {trees.max():.0f} m high")

# 4. The loss along this line without and with its trees
cover = [c for c in fw.cover_from_heights(s, trees) if c.start > 30]             # the antenna stands free
d = np.arange(500.0, 4950.0, 10.0)
kw = dict(height=10, radius=8.5e6)
without = fw.LandWave(s[::30], heights[::30], 868e6, **kw).loss_db(d, 1.5)
with_trees = fw.LandWave(s[::30], heights[::30], 868e6, cover=cover, **kw).loss_db(d, 1.5)
print(f"{len(cover)} pieces of wood and hedge: median loss {np.median(without):.1f} dB without them, {np.median(with_trees):.1f} dB with them")
