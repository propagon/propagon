"""Satellites over a real place: trace the sky once, then fly any orbit through it.

With the satellite library, ``sky = atlas.Sky.open("havana-sky")`` opens a ready-made place. This example makes a small
one of its own from a street grid, so it runs without a download (about a minute, less with ``pip install propagon[fast]``).
"""
import numpy as np

import propagon as pg
from propagon import atlas

# 1. The sky over a place: every direction traced once (a coarse sky here; the library has 131 directions)
scene = pg.city_grid(4, 4, seed=3)
sc = atlas.city_sky("grid-sky", 41.9, -87.6, scene=scene, n_users=40, radius_m=60.0, elevations=(15, 30, 50, 70), n_azimuth=12,
                    carriers=(2e9, 20e9), out="grid-sky.pgs")
sky = atlas.Sky.open("grid-sky.pgs")
print(sky)
for r in sky.statistics(2e9):
    print(f"  elevation {r['elevation']:2.0f}: {r['los']:4.0%} of the links in line of sight, blocked ones lose {r['blocked_excess_db']} dB (10, 50, 90 %)")

# 2. Ten minutes under a constellation: the highest satellite serves
con = atlas.example_constellation("leo-550")
f = sky.fly(con, 20e9, times=np.arange(0, 600, 1.0))
print(f"{f.handovers()} satellite changes in ten minutes, elevation {f.elevation.min():.0f} to {f.elevation.max():.0f} degrees")
print(f"line of sight {f.los.mean():.0%} of the time, Doppler up to {np.nanmax(np.abs(f.doppler_hz)) / 1e3:.0f} kHz")

# 3. MIMO channels of all users at one moment: a small terminal array under a satellite with one beam
p = f.paths(300)
ch = p.to_channel(rx_array=pg.AntennaArray(4, 4, "V", "3gpp"), rx_orientation=(np.degrees(np.arctan2(-p.dod[0, 0, 1], -p.dod[0, 0, 0])), -45.0, 0.0))
print("channels of", len(ch), "users")

# 4. A geostationary satellite and a high-altitude platform use the same file
geo = sky.fly(pg.Constellation.gso(1, -90.0), 20e9)
haps = sky.fly(dict(position=(10e3, 5e3, 20e3)), 2e9)
print(f"geostationary: elevation {geo.elevation[0]:.0f}, median gain {np.median(geo.gain_db):.0f} dB; "
      f"platform at 20 km: elevation {haps.elevation[0]:.0f}, median gain {np.median(haps.gain_db):.0f} dB")
