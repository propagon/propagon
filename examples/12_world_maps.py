"""Site maps anywhere on Earth: bundled Overture data, cached OSM tiles, Overture download.

The first part runs offline with the test data around 1130 S Michigan Ave, Chicago
(JuliaSpace's home). The other parts need internet access.
"""
from pathlib import Path

import numpy as np

import propagon as pg

# 1. Overture Maps buildings around 1130 South Michigan Avenue, Chicago
data = Path(__file__).resolve().parents[1] / "tests" / "data" / "chicago_1130_s_michigan.geojson"
scene = pg.from_geojson(data, center=(41.8685, -87.6244), radius_m=150)
home = next(b for b in scene.buildings if b.name == "1130 South Michigan")
print(scene.summary()["n_buildings"], "buildings;", home.name, f"{home.top:.0f} m tall")
fp = home.footprint
tx = np.array([fp[:, 0].max() + 1.0, fp[:, 1].mean(), home.top + 3.0])   # roof edge over Michigan Ave
los = scene.los_map(tx, np.linspace(-150, 150, 61), np.linspace(-150, 150, 61))
print(f"LOS share around the building: {(los == 1).mean():.0%}")
print(pg.ATTRIBUTION["overture"])

# 2. Downloading OpenStreetMap or Overture data for another place (off by default)
if __name__ == "__main__" and False:      # set to True to download (needs internet)
    loop = pg.fetch_osm_bbox(41.875, -87.635, 41.885, -87.620)           # tiles cached on disk
    print(loop.summary())
    doc = pg.fetch_overture(41.862, -87.632, 41.885, -87.617, out="south_loop.geojson")
    print(pg.from_geojson(doc).summary())
