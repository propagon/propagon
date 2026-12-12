"""Integrated sensing and communication (TR 38.901 Clause 7.9).

1. A TRP senses a walking person (monostatic): range-Doppler map of the
   target and background channels.
2. A car with five scattering points seen by a TRP-UE bistatic pair.
3. A wall (type-2 environment object) adds a mirror-image "ghost".
4. Large-scale calibration against the 3GPP campaign (R1-2509126).
"""
import numpy as np

from propagon import ISACSimulation, SensingNode, SensingTarget, Wall
from propagon.isac_calibration import reference, run_isac_calibration, sheet_name

# 1. monostatic TRP, person walking towards it at 1.5 m/s
sim = ISACSimulation("UMi", fc=30e9, seed=1)
trp = SensingNode([0, 0, 10.0], "trp")
person = SensingTarget([15, 5, 0], "human", velocity=(-1.5, 0, 0))
times = np.arange(128) * 0.5e-3
ch = sim.run(trp, None, [person], times=times)
print(f"{ch.mode}: {ch.n_paths} paths, target {ch.power_db(0):.1f} dB, background {ch.power_db(-1):.1f} dB")
rng, dop, rd = ch.range_doppler(400e6, 512, component=0)
t, f = np.unravel_index(np.argmax(rd), rd.shape)
print(f"  target peak at {rng[f] / 2:.1f} m (one way), {dop[t]:.0f} Hz "
      f"(expected {2 * 1.5 * 15 / np.linalg.norm([15, 5, -8.5]) / sim.lam:.0f} Hz)")

# 2. bistatic TRP -> UE with a car (five scattering points)
car = SensingTarget([40, -5, 0], "vehicle-5", velocity=(0, 10, 0), orientation=(90, 0, 0))
ue = SensingNode([70, 20, 1.5], "ue")
ch = sim.run(trp, ue, [car], times=times)
for p in range(5):
    sel = (ch.component == 0) & (ch.point == p)
    print(f"  car point {p}: {10 * np.log10(ch.path_powers()[sel].sum()):.1f} dB")

# 3. a concrete wall behind the person
sim_w = ISACSimulation("UMi", fc=30e9, seed=2, walls=[Wall((-50, 30), (50, 30), z=(0, 20))])
ch = sim_w.run(trp, None, [person], background=False)
for d in np.unique(np.round(ch.delays * 3e8 / 2, 1))[:4]:
    print(f"  path at {d:.1f} m")

# 4. calibration
for mode in ("TRPmo", "TRP-TRP"):
    r = run_isac_calibration("Human-UMa", mode, 6e9, n_drops=150)
    ref = reference("Human-UMa", "LS", sheet_name(mode, "t", 6e9), "coupling_loss")
    print(f"Human UMa {mode}: median coupling loss {np.median(r['t/coupling_loss']):.1f} dB "
          f"(3GPP {ref[9]:.1f} dB)")
