"""A RIS on a wall reaches a user who has no direct line of sight."""
import numpy as np

import propagon as pg

# 1. A base station, a user without line of sight and a RIS on a wall
fc = 28e9
bs = pg.Transmitter([0, 0, 10], pg.AntennaArray(4, 4, "V", "3gpp"), (0, 0, 0))
ue = pg.Receiver(pg.Track.static([60, -40, 1.5]), pg.AntennaArray(1, 1, "V", "omni"))
ris = pg.RIS([60, 20, 6], rows=32, cols=32, fc=fc, orientation=(-90, 0, 0))  # faces -y

# 2. The received power with a focused, a 1-bit and a specular surface
sim = pg.Simulation("UMi", fc=fc, seed=7)
for name, prof in (("focused", lambda r: r.focus(bs.position, ue.track.positions[0])),
                   ("1-bit", lambda r: r.focus(bs.position, ue.track.positions[0], bits=1)),
                   ("mirror", lambda r: r.specular())):
    prof(ris)
    ch = sim.run_ris(bs, ue, ris, include_direct=False)
    p = 10 * np.log10(np.sum(np.abs(ch.coeff[0]) ** 2))
    print(f"{name:8s} RIS path gain {p:6.1f} dB")
direct = sim.run(bs, ue)
print(f"direct ({direct.state}) gain {10 * np.log10(np.sum(np.abs(direct.coeff[0]) ** 2)):6.1f} dB")
