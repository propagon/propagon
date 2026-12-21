"""Indoor factory (0.2): the five TR 38.901 InF sub-scenarios, a custom hall and its clutter.

Runs on the CPU with NumPy in a few seconds.
"""
import numpy as np

import propagon as pg
from propagon.scenarios import InF

# 1. LOS probability and path loss of the five sub-scenarios at 28 GHz, BS at 8 m, robot at 1.5 m
d2d = np.array([10.0, 40.0, 80.0])
d3d = np.hypot(d2d, 8.0 - 1.5)
for sub in ("SL", "DL", "SH", "DH", "HH"):
    sc = InF(sub)
    p = sc.los_probability(d2d, 1.5, h_bs=8.0)
    nlos, _ = sc.pathloss(d2d, d3d, 8.0, 1.5, 28.0, los=False)   # fc in GHz here
    print(f"InF-{sub}: P(LOS) {np.round(p, 2)}, NLOS path loss {np.round(nlos, 1)} dB at {d2d} m")

# 2. A custom hall: 300 m x 150 m, 10 m high, dense clutter of 3 m objects, 5 m tall
sim = pg.Simulation(InF("DH", hall=(300, 150, 10), clutter_density=0.5, clutter_size=3, clutter_height=5),
                    fc=28e9, seed=1)
tx = pg.Transmitter([0.0, 0.0, 8.0], array=pg.AntennaArray(4, 4, element="3gpp"))
rng = np.random.default_rng(2)
links = [sim.large_scale(tx, pg.Receiver(pg.Track.static([x, y, 1.5]))) for x, y in rng.uniform(-60, 60, (50, 2))]
print(f"\ncustom InF-DH hall, 50 robots: {np.mean([r['los'] for r in links]):.0%} in LOS, "
      f"median loss {np.median([r['loss_db'][0] for r in links]):.1f} dB, "
      f"median delay spread {np.median([r['lsp']['DS'] for r in links]) * 1e9:.0f} ns")

# 3. One robot's channel along a 5 m aisle at 1 m/s
track = pg.Track.linear(start=[20.0, 10.0, 1.5], heading=0, distance=5, speed=1.0, spacing=0.05)
ch = sim.run(tx, pg.Receiver(track))
print("channel:", ch.state, ch.shape, "(snapshots, rx, tx, paths);",
      f"RMS delay spread {ch.rms_delay_spread() * 1e9:.1f} ns")
