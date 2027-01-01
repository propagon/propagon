"""Ready-made radio channels of a place on the Moon: a mast, a drive, and a relay satellite.

Downloads one file of the Moon and Mars library (some MB) the first time.
python examples/100_moon_and_mars_library.py [name]
"""
import sys

import numpy as np

from propagon import atlas
from propagon.deepspace import mars_orbiters
from propagon.orbit import lunar_relays

for e in atlas.search(world=True):
    print(f"{e['name']:22s} {e['title']:28s} heights every {e['map_spacing_m']:g} m")

name = sys.argv[1] if len(sys.argv) > 1 else "moon-southridge"
sc = atlas.load(name)
print(f"\n{sc.meta['title']}: {sc.meta['what']}")

# 1. How far does a mast of 10 m reach? -------------------------------------------
for fc in (0.44e9, 2.6e9, 5.8e9):
    p = sc.paths("base", "grid", fc)
    gain = 10 * np.log10(np.sum(np.where(p.valid[..., None, None], np.abs(p.a) ** 2, 0), (1, 2, 3)) / 2 + 1e-30)
    print(f"{fc / 1e9:4.2f} GHz: {np.mean(p.los()):4.0%} of the places within 2 km see the mast, {np.mean(gain > -130):4.0%} lose less than 130 dB")

# 2. A relay satellite over one day -------------------------------------------------
sky = atlas.Sky(sc)
relays = lunar_relays() if sky.world == "moon" else mars_orbiters()
fc = sky.carriers[1]
f = sky.fly(relays, fc, times=np.arange(0, 86400, 300.0), min_elevation_deg=5)
print(f"relay satellites at {fc / 1e9:.2f} GHz: one of them in view for {np.mean(f.los, 1).mean():.0%} of the day")
