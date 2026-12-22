"""Editable builders (2.17): stop between the statistics and the channel, and change what you need.

Runs on the CPU with NumPy in a few seconds.
"""
import numpy as np

import propagon as pg

# 1. A builder generates the parameters of every link in stages
sim = pg.Simulation("UMi", fc=3.5e9, seed=7, spread_matching=True)
tx = pg.Transmitter([0.0, 0.0, 10.0])
users = [pg.Receiver(position=[60.0 + 20.0 * k, 30.0, 1.5], name=f"user {k}") for k in range(4)]
b = pg.Builder(sim, tx, users).generate("large_scale")
print(b)
print("delay spread [ns]:", np.round(b.values("DS") * 1e9), " states:", [x.large_scale["state"] for x in b])

# 2. Change a stage: the later ones follow (fast fading moves each channel a little off 100 ns)
b.set_values("DS", 100e-9)
print("after the edit [ns]:", [round(row[0].rms_delay_spread() * 1e9) for row in b.channels()])

# 3. Add a cluster at a place on the map: every user sees the same building
wall = [40.0, 60.0, 8.0]
c = b.copy().add_clusters(wall, power_db=-6.0, radius=2.0)
for x in c:
    ch = x.channel()
    extra = (ch.delays[0, -1] - x.distance / pg.SPEED_OF_LIGHT) * 1e9
    print(f"{x.rx.name}: echo of the wall {extra:4.0f} ns after the direct path, from {ch.path_info['aoa'][-1]:4.0f} deg")

# 4. Combine two scenarios on one link
d = pg.Builder(sim, tx, users[0]).generate()
n = d[0].clusters.n_clusters
d.add_paths("UMa_NLOS")
print(f"clusters: {n} of UMi, {d[0].clusters.n_clusters - n} added from UMa")

# 5. Two transmitters 2 m apart: similar links only with consistency at both ends
rx = pg.Receiver(position=[120.0, 40.0, 1.5])
for mode in ("rx", "both"):
    s = pg.Simulation("UMi", fc=3.5e9, seed=7, link_consistency=mode)
    sf = [s.large_scale(pg.Transmitter([x, 0.0, 10.0]), rx, force_state="NLOS")["lsp"]["SF"]
          for x in (0.0, 2.0)]
    print(f"link_consistency={mode!r:6}: shadow fading {sf[0]:5.1f} and {sf[1]:5.1f} dB")

# 6. A long drive through Berlin-like streets, piece by piece, with clusters that die and appear
drive = pg.Track.street(length=400.0, street_length="berlin", spacing=0.5, speed=10.0, rng=2,
                        start=(30.0, 20.0, 1.5))
for piece in sim.stream(tx, pg.Receiver(drive), segment_length=40.0, transition="paired"):
    print(f"{piece.times[0]:5.1f} s: {piece.state:4s} {piece.n_paths} paths, "
          f"{np.mean(piece.received_power_db()):6.1f} dB")
