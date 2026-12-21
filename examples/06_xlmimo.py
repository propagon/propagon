"""A 2.7 m uniform linear array at 28 GHz: near field and visibility regions."""
import numpy as np

import propagon as pg
from propagon.xlmimo import array_power_profile

# 1. A 512-element array at 28 GHz: near field, visibility regions and the power across the array
fc = 28e9
arr = pg.AntennaArray(1, 512, "V", "omni", fc=fc)
print(f"Rayleigh distance {pg.rayleigh_distance(arr):.0f} m")
bs = pg.Transmitter([0, 0, 10], arr)
ue = pg.Receiver(pg.Track.static([40, 25, 1.5]), pg.AntennaArray(1, 1, "V", "omni"))
sim = pg.Simulation("UMi", fc=fc, seed=3, spherical_waves=True,
                    visibility=pg.Visibility(fraction=0.5, corr_length=0.4))
ch = sim.run(bs, ue)
p = 10 * np.log10(array_power_profile(ch))
print(f"{ch.state}: power across the array ranges {p.min():.1f} to {p.max():.1f} dB")
