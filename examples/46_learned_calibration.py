"""Learned calibration (AI part 2): fit wall materials, path loss and a scenario
table to measurements, and get the uncertainty with every value.

Parts 1, 3 and 4 simulate their measurements, so the true answer is known; part 2
uses 22 published reflections off a real glass wall at 234 and 318 GHz. NumPy only.
"""
import numpy as np

import propagon as pg
from propagon import ai
from propagon.measurement import _scaled
from propagon.scenarios.generic import bundled_table

rng = np.random.default_rng(1)

# 1. Wall and ground permittivity from the multipath powers of a few street links
fc = 3.5e9
scene = pg.city_grid(3, 3, seed=2)
rt = pg.RayTracer(scene, max_depth=2)
tx = np.array([0.0, 40.0, 25.0])
rx = np.c_[rng.uniform(-100, 100, 12), rng.choice([-40.0, 40.0], 12) + rng.uniform(-6, 6, 12), np.full(12, 1.5)]
library = scene.materials[0]                                    # the city's walls: 38.901 concrete
scene.materials[0] = _scaled(library, 1.3, 1.0)                 # the real walls have eps_r 6.9 instead of 5.3
P = rt.trace(tx, rx, fc)
meas = [pg.measurement_from_paths(P, i, noise_db=2.0, rng=rng) for i in np.flatnonzero(P.valid.any(1))]
scene.materials[0] = library                                    # what we believe before measuring
post = ai.infer_materials(rt, meas, ["concrete", "medium-dry-ground"], observable="paths")
print(post.summary())
print(f"true wall eps_r 6.90. Narrowed by the data: eps_r {post.learned('concrete.eps_r'):.0%}, "
      f"conductivity {post.learned('concrete.sigma'):.0%}\n")
band = post.predict(rt, tx, [[55.0, 38.0, 1.5]])                # a place that was not measured
print(f"path gain at a new place: {band['mean'][0]:.1f} dB, 90 % interval {band['low'][0]:.1f} "
      f"to {band['high'][0]:.1f} dB\n")

# 2. A real glass wall at 234 and 318 GHz, compared with the ITU-R P.2040 glass
loss_db, incidence, f, receiver = ai.glass_wall_measurements()
glass = ai.infer_reflections(incidence, loss_db, f, "itu-glass", group=receiver)
lo, hi = glass.interval("itu-glass.eps_r")
itu = pg.get_material("itu-glass").relative_permittivity(234e9)
print(f"glass wall, {len(loss_db)} reflections: eps_r {glass.median('itu-glass.eps_r'):.1f} "
      f"(90 % interval {lo:.1f} to {hi:.1f}); ITU-R P.2040 gives {itu:.1f}\n")

# 3. Path loss of five sites, one with 4 measurements, a third of the links below the noise floor
site = np.repeat(["A", "B", "C", "D", "new"], [80, 80, 80, 80, 4])
exponent = dict(A=2.9, B=3.3, C=3.1, D=3.5, new=3.2)
d = 10 ** rng.uniform(1.5, 3.0, len(site))
loss = 110 + 10 * np.array([exponent[s] for s in site]) * np.log10(d / 150) + 7 * rng.standard_normal(len(d))
limit = np.quantile(loss, 0.67)                                 # the largest loss the receiver can still measure
below = loss > limit
pl = ai.infer_pathloss(d, np.minimum(loss, limit), site=site, censored=below)
cut = ai.infer_pathloss(d[~below], loss[~below], site=site[~below])
print(f"mean exponent: {pl.median('exponent'):.2f} with the links below the floor, "
      f"{cut.median('exponent'):.2f} when they are left out (true mean {np.mean(list(exponent.values())):.2f})")
for s in ("A", "new", None):
    m, lo, hi = pl.site(s)["exponent"]
    print(f"  {'a site never measured' if s is None else 'site ' + s:22s} exponent {m:.2f} ({lo:.2f} to {hi:.2f})")

# 4. A 3GPP scenario table updated with 15 measured delay spreads, then simulated
base = bundled_table("3GPP_38.901_UMa_NLOS")
mu, sd = base.lsp_moments("DS", 6.0)
ds = mu - 0.3 + 0.8 * sd * rng.standard_normal(15)              # this city: half the median delay spread
tab = ai.infer_table(base, {"DS": ds}, fc=6e9)
new = tab.parameters()
print(f"\nmedian delay spread: 3GPP {1e9 * 10 ** mu:.0f} ns, measured {1e9 * 10 ** ds.mean():.0f} ns, "
      f"fitted table {1e9 * 10 ** new.lsp_moments('DS', 6.0)[0]:.0f} ns")
city = pg.GenericScenario({"LOS": bundled_table("3GPP_38.901_UMa_LOS"), "NLOS": new}, los_probability="UMa",
                          name="MyCity")
ch = pg.Simulation(city, fc=6e9, seed=1).run(pg.Transmitter([0, 0, 25]), pg.Receiver(position=[300, 0, 1.5]))
print("channel from the fitted table:", ch.coeff.shape)
