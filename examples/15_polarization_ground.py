"""Geometric polarization, ground reflection and multi-frequency channels (v1.5).

1. Two-ray fading over flat ground (TR 38.901 Sec. 7.6.8).
2. Ground reflection added to a stochastic UMi LOS link.
3. Geometric (Jones-calculus) polarization: power-preserving transfer matrices.
4. Multi-frequency channels with the alternative generation method (Sec. 7.6.5.1).
"""
import numpy as np

import propagon as pg
from propagon.geometry import SPEED_OF_LIGHT as C

# 1. Two-ray fading over the ground
tx = pg.Transmitter([0, 0, 25])
print("1. two-ray fading at 28 GHz, medium-dry ground (gain relative to free space)")
for d in (20, 50, 100, 200, 400):
    rx = pg.Receiver(position=[d, 0, 1.5])
    ch = pg.Simulation("TwoRayGR", fc=28e9, seed=1, ground_reflection="medium-dry-ground").run(tx, rx)
    fs = (C / (4 * np.pi * 28e9 * np.hypot(d, 23.5))) ** 2
    g = abs(ch.coeff[0, 0, 0].sum()) ** 2
    print(f"   d = {d:3d} m: {10 * np.log10(g / fs):+6.1f} dB")

# 2. The ground-reflected path inside a 3GPP channel
rx = pg.Receiver(position=[40, 10, 1.5])
ch = pg.Simulation("UMi", fc=3.5e9, seed=6, ground_reflection="wet-ground").run(tx, rx)
if "ground_reflection" in ch.path_info:
    i = ch.path_info["ground_reflection"]
    print(f"2. UMi {ch.state}: ground path is column {i}, ZOD {ch.path_info['zod'][i]:.1f} deg, "
          f"eps = {ch.path_info['ground_permittivity']:.2f}")
else:
    print(f"2. UMi link is {ch.state}: no ground path (it needs a LOS component)")

# 3. Geometric polarization: Jones matrices from the path directions
ch = pg.Simulation("UMa", fc=3.5e9, seed=4, polarization="geometric").run(tx, pg.Receiver(position=[200, 50, 1.5]))
J = ch.clusters.jones
print("3. geometric polarization: |Jones columns|^2 =",
      np.round(np.mean(np.abs(J[..., 0]) ** 2 + np.abs(J[..., 2]) ** 2), 6),
      "| median ray XPR", np.round(10 * np.log10(np.median(ch.clusters.xpr)), 1), "dB")

# 4. One drop at three carriers that share the same clusters
rx = pg.Receiver(position=[200, 50, 1.5])
chs = pg.Simulation("UMa", fc=3.5e9, seed=3).run_multifrequency(
    tx, rx, [2e9, 6e9, 28e9], method="alternative")
print("4. alternative multi-frequency method: same cluster delays, different powers")
for c in chs:
    p, t = c.clusters.powers, c.clusters.delays
    ds = np.sqrt((p * t ** 2).sum() - (p * t).sum() ** 2)
    print(f"   {c.fc / 1e9:4.0f} GHz: delays {np.round(t[:4] * 1e9)} ns, DS target "
          f"{c.lsp['DS'] * 1e9:5.1f} ns, realised {ds * 1e9:5.1f} ns")
