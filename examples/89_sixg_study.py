"""The 6G radio study of 3GPP, first full draft (TR 38.760-1 V1.0.0, December 2026).

3GPP has sent the draft out for information, so its numbers may still change. There is no 6G radio specification yet.
Runs in about half a minute. python examples/89_sixg_study.py
"""
import dataclasses

import numpy as np

import propagon as pg
from propagon.scenarios.tr36777 import SMaAV
from propagon.system import PowerModel, XRTraffic, bs_array_38760, sensing

# 1. A drone over a suburb, 1 km from a mast of 35 m, at 7 GHz
sma = SMaAV()
print("height   line of sight   loss with it   loss without it")
for h in (1.5, 15.0, 30.0, 100.0, 300.0):
    d = np.hypot(1000.0, h - 35.0)
    with_los, without = (float(sma.pathloss(1000.0, d, 35.0, h, 7.0, los)[0]) for los in (True, False))
    print(f"{h:5.1f} m {float(sma.los_probability(1000.0, h)):12.0%} {with_los:14.1f} dB {without:13.1f} dB")

# 2. A phone on the ground sees the same drone by its echo
sim = pg.ISACSimulation("SMa", 7e9, seed=1)
echo = sim.run(pg.SensingNode([0, 0, 1.5], "ue"), None, [pg.SensingTarget([200, 0, 100], "uav-small")], background=False)
print(f"echo at a phone: {echo.power_db(0):.0f} dB, {echo.n_paths} paths")

# 3. The masts of a suburb find drones (distance between sites 1299 m; two sensing symbols per slot, because drones far
#    from the mast fly almost straight towards it, up to 180 km/h)
cfg = dataclasses.replace(sensing.BASELINE_1, scenario="SMa", isd=1299.0, h_bs=35.0, max_range_m=1200.0, period_symbols=7)
found = sensing.SensingSimulation(cfg, seed=1).run(5).summary()
print(f"drones missed {found['missed_detection']:.0%}, position within {found['horizontal_90']:.1f} m for 90 % of the others")

# 4. Base station around 7 GHz: an array of the draft and its power
array = bs_array_38760("7GHz", 1)
print(f"{array.coupling.shape[0]} antenna elements on {array.coupling.shape[1]} transceivers")
power = PowerModel(ref_set=4)
print(f"full load {float(power.p_dl()):.0f}, awake without data {power.p['micro_sleep']:.0f}, three quarters of the transceivers "
      f"asleep {power.partial_sleep('micro_sleep', 'deep_sleep', 0.25):.0f}, all asleep {power.p['deep_sleep']:.0f} (relative)")

# 5. Immersive games: 300 Mbit/s, 120 pictures per second
game = XRTraffic("gaming", rate_mbps=300, fps=120)
packets = game.arrivals(n_ues=10, duration=5.0, seed=1)
print(f"{game.name}: pictures of {packets.bits.min() / 8e3:.0f} to {packets.bits.max() / 8e3:.0f} kB, {packets.bits.sum() / 50e6:.0f} Mbit/s per player")
