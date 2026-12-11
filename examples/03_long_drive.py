"""Long drive with segments, several carriers and a moving transmitter."""
import numpy as np

import propagon as pg

bs = pg.Transmitter([0, 0, 10], pg.AntennaArray(1, 1, "V", "omni"))
track = pg.Track.linear([30, -150, 1.5], heading=90, distance=300, speed=10, spacing=0.5)
ue = pg.Receiver(track, pg.AntennaArray(1, 1, "V", "omni"))
sim = pg.Simulation("UMi", fc=3.5e9, seed=1)

# 1) a 300 m drive is split into overlapping 20 m segments
ch = sim.run(bs, ue)
print(f"{len(ch.segments)} segments:", " ".join(s["state"] for s in ch.segments))

# 2) the same drive at three carriers, with shared scatterers
for c in sim.run_multifrequency(bs, ue, [3.5e9, 28e9, 70e9]):
    print(f"{c.fc / 1e9:5.1f} GHz  mean loss {np.mean(c.loss_db):6.1f} dB")

# 3) vehicle-to-vehicle: both ends move
tx_track = pg.Track.linear([0, 0, 1.5], heading=0, distance=20, speed=20, spacing=0.05)
rx_track = pg.Track.linear([100, 5, 1.5], heading=180, distance=20, speed=20, spacing=0.05)
v2v = sim.run(pg.Transmitter(track=tx_track), pg.Receiver(rx_track))
print("V2V state:", v2v.state, " snapshots:", v2v.n_snapshots)
