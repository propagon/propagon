"""Quick start: a moving user in 3GPP UMa at 3.5 GHz."""
import numpy as np

import propagon as pg

# 1. A simulation (scenario, carrier, seed) and a base station with a 4 x 4 cross-polarized panel
sim = pg.Simulation("UMa", fc=3.5e9, seed=7)

bs = pg.Transmitter(position=[0, 0, 25],
                    array=pg.AntennaArray(rows=4, cols=4, polarization="X", element="3gpp"),
                    orientation=(0, 10, 0))          # bearing, downtilt, slant [deg]

# 2. A user walking 10 m, and the channel along the walk
track = pg.Track.linear(start=[120, 40, 1.5], heading=90, distance=10, speed=3, spacing=0.02)
ue = pg.Receiver(track, array=pg.AntennaArray(1, 2, "X", "omni"))

ch = sim.run(bs, ue)                                 # Channel object
print("state:", ch.state, "| paths:", ch.n_paths, "| coeff shape (T, rx, tx, paths):", ch.shape)
print(f"path loss + shadowing: {ch.loss_db[0]:.1f} dB, rms delay spread: {ch.rms_delay_spread() * 1e9:.0f} ns")

# 3. The OFDM channel: one matrix per snapshot and subcarrier
H = ch.frequency_response(bandwidth=100e6, n_subcarriers=273)  # (T, F, rx, tx)
print("OFDM channel tensor:", H.shape, "mean gain", f"{10 * np.log10(np.mean(abs(H) ** 2)):.1f} dB")
