"""FR3 (7-24 GHz): suburban macro (SMa) with the TR 38.901 Rel-19 model.

A 35 m macro serves a residential UT indoors (low-loss A walls), an outdoor UT in a
car and an outdoor pedestrian at 10 GHz, with cluster-number and polarization
power variability switched on and the Rel-19 stochastic SNS at the base station.
"""
import numpy as np

import propagon as pg

# 1. Suburban macro at 10 GHz: users in houses, in cars and outdoors
fc = 10e9
bs = pg.Transmitter([0, 0, 35], pg.AntennaArray(8, 16, "X", "3gpp", fc=fc), orientation=(0, 5, 0))
users = [
    pg.Receiver(position=(400, 120, 4.5), indoor=True, o2i_model="low-A", building="residential",
                name="indoor"),
    pg.Receiver(position=(650, -200, 1.5), in_car="standard", name="car"),
    pg.Receiver(position=(250, 60, 1.5), name="pedestrian"),
]
sim = pg.Simulation(pg.scenarios.SMa(vegetation="sparse"), fc=fc, seed=11,
                    n_clusters=None, polarization_variability=True,
                    visibility=pg.StochasticSNS())
for ue in users:
    ch = sim.run(bs, ue)
    print(f"{ue.name:10s} {ch.state:4s} loss {ch.loss_db[0]:6.1f} dB  "
          f"DS {ch.rms_delay_spread() * 1e9:5.1f} ns  paths {ch.n_paths}")

# Rel-19 vs Rel-18 UMa tables at 15 GHz
for rel in (18, 19):
    p = pg.get_scenario("UMa", release=rel).params("NLOS", 15.0, 300.0, 1.5, 25.0)
    print(f"UMa NLOS Rel-{rel}: median DS {10 ** p.mu['DS'] * 1e9:5.0f} ns, "
          f"ASD {10 ** p.mu['ASD']:4.1f} deg, ASA {10 ** p.mu['ASA']:4.1f} deg")
