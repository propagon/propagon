"""Interaction physics (2.5): walls you can see through, paths that mix reflection
with diffraction or scattering, and scattering patterns.

Runs on the CPU with NumPy in under a minute.
"""
import numpy as np

import propagon as pg
from propagon.raytrace import KIND_NAMES

scene = pg.city_grid(4, 4, seed=3)                       # 16 concrete blocks
tx = np.array([0.0, 40.0, 20.0])
rng = np.random.default_rng(1)
rx = np.c_[rng.uniform(-150, 150, (400, 2)), np.full(400, 1.5)]
fc = 3.5e9


def report(label, p):
    g = p.gain_db()
    ok = np.isfinite(g)
    n_int = (p.interactions > 0).sum(-1)
    mixed = int((p.valid & (n_int > 1) & (p.kind != 1)).sum())
    kinds = {KIND_NAMES[k]: int((p.valid & (p.kind == k)).sum()) for k in range(5)}
    print(f"{label:28s} covered {ok.mean():5.1%}  median gain {np.median(g[ok]):7.1f} dB  "
          f"mixed paths {mixed:5d}  {kinds}")


# 1. 2.4 physics: outdoor receivers only, single diffraction
outdoor = rx[scene.inside(rx) < 0]
report("2.4 physics", pg.RayTracer(scene, max_depth=2).trace(tx, outdoor, fc))

# 2. reflections combined with diffraction (R-D, D-R, R-D-R)
report("mixed diffraction", pg.RayTracer(scene, max_depth=3, mixed=True).trace(tx, outdoor, fc))

# 3. refraction: every receiver, indoor ones too, through up to two walls
p = pg.RayTracer(scene, max_depth=2, refraction=True, wall_model="slab").trace(tx, rx, fc)
indoor = scene.inside(rx) >= 0
report("refraction, all receivers", p)
print(f"   indoor receivers with a path: {np.isfinite(p.gain_db()[indoor]).mean():.0%}, "
      f"walls crossed by their strongest path: "
      f"{np.bincount(p.transmissions[indoor, 0][np.isfinite(p.gain_db()[indoor])]).tolist()}")

# 4. diffuse scattering patterns: same tiles, different lobes
for pat in ("lambertian", pg.DirectivePattern(alpha_r=8), pg.BackscatteringPattern(8, 8, 0.6)):
    rt = pg.RayTracer(scene, max_depth=1, diffraction=False, scattering=True, scattering_pattern=pat,
                      scattering_xpd=0.2, max_tiles=200)
    q = rt.trace(tx, outdoor[:100], fc)
    s = q.valid & (q.kind == 4)
    print(f"   scattering {str(pat):48s} scattered power {10 * np.log10((np.abs(q.a[s]) ** 2).sum()):6.1f} dB")

# 5. only diffraction into the shadow
full = pg.RayTracer(scene, max_depth=1, reflection=False).trace(tx, outdoor, fc)
shadow = pg.RayTracer(scene, max_depth=1, reflection=False, diffraction_lit_region=False).trace(tx, outdoor, fc)
print("diffracted paths, all / shadow only:", int((full.valid & (full.kind == 2)).sum()),
      int((shadow.valid & (shadow.kind == 2)).sum()))
