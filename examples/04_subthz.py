"""Gaseous absorption from 1 to 400 GHz, and a 140 GHz indoor link."""
import warnings

import numpy as np

import propagon as pg

# 1. Specific attenuation of oxygen and water vapour (ITU-R P.676) from 28 to 300 GHz
for f in (28, 60, 94, 140, 183.31, 240, 300):
    dry, wet = pg.specific_attenuation(f, split=True)
    print(f"{f:7.2f} GHz  oxygen {dry:7.3f}  water {wet:7.3f}  dB/km")

# 2. A 140 GHz indoor link on a humid day
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pg.ExtrapolationWarning)
    sim = pg.Simulation("InH", fc=140e9, seed=2, atmosphere=dict(
        pressure_hpa=1013.25, temperature_k=298.15, humidity_gm3=20.0))  # humid day
ch = sim.run(pg.Transmitter([0, 0, 3]), pg.Receiver(pg.Track.static([20, 5, 1.0])))
print("140 GHz InH:", ch.state, f"{ch.received_power_db()[0]:.1f} dB")
