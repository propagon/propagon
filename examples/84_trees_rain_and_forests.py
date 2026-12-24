"""Trees, forests and rain that waves pass through (7.5).

Leaves, branches and drops take power from the direct wave and send a part of
it on in new directions. Behind a tree that part is often stronger than
what is left of the direct wave.

Runs in about 20 seconds. python examples/84_trees_rain_and_forests.py
"""
import numpy as np

import propagon as pg
from propagon import volumes

# 1. What a cubic metre does to a wave ----------------------------------------
for medium in (volumes.oak(), volumes.oak(in_leaf=False), volumes.conifer(), volumes.vegetation("london plane")):
    text = []
    for fc in (3.5e9, 28e9):
        o = medium.optics(fc)
        text.append(f"{o.loss_db():.1f} dB/m at {fc / 1e9:g} GHz ({100 * o.albedo:.0f} % of it scattered)")
    print(f"{medium.name:23s}", ", ".join(text))

# 2. A link through one tree --------------------------------------------------
scene = pg.Scene()
scene.add_tree((20, 0), height=9, width=5, medium="oak", wind=5.0, name="oak")
tx, rx = (0, 0, 5.0), [[40, 0, 3.0]]
print(f"{scene.volumes['oak'].depth(tx, rx)[0]:.1f} m of the way are inside the crown")
tracer = pg.RayTracer(scene, max_depth=1)
for fc in (3.5e9, 28e9, 60e9):
    p = tracer.trace(tx, rx, fc)
    free = pg.SPEED_OF_LIGHT / fc / (4 * np.pi * np.linalg.norm(p.rx[0] - p.tx))
    power = np.where(p.valid, p.path_gain(), 0) / free ** 2         # beyond free space
    direct, scattered = (10 * np.log10(power[p.kind == k].sum()) for k in (0, 10))
    print(f"{fc / 1e9:4g} GHz: direct wave {direct:6.1f} dB, scattered by leaves and branches {scattered:6.1f} dB, "
          f"all paths {10 * np.log10(power.sum()):6.1f} dB")

# 3. The wind makes it fade ---------------------------------------------------
fc, times = 28e9, np.arange(0, 3, 0.02)
tracer = pg.RayTracer(scene, max_depth=0)
for wind in (1.0, 5.0, 12.0):
    scene.volumes["oak"].wind = np.array(wind)
    h = np.array([np.sum(p.a[0, :, 0, 0] * np.exp(-2j * np.pi * fc * p.delay[0]) * p.valid[0]) for p in tracer.trace_series(tx, rx, fc, times)])
    L = 20 * np.log10(np.abs(h))
    print(f"wind {wind:4.0f} m/s: the level spreads by {L.std():.1f} dB, from {L.min() - L.mean():+.0f} to {L.max() - L.mean():+.0f} dB")

# 4. Rain on a long link ------------------------------------------------------
for rate in (5, 25, 80):
    o = volumes.rain(rate).optics(38e9)
    itu = [float(pg.environment.rain_loss(38e9, rate, 1000.0, 0.0, q)) for q in "VH"]
    print(f"rain {rate:3d} mm/h at 38 GHz: {1000 * o.loss_db('V'):.1f} dB/km vertical, {1000 * o.loss_db('H'):.1f} horizontal "
          f"(ITU-R P.838: {itu[0]:.1f}, {itu[1]:.1f})")
air = pg.Scene()
air.set_weather(rain=25, fog=0.1, gases=True, temperature_c=12)
dry, wet = (pg.RayTracer(s, max_depth=0).trace((0, 0, 30), [[1850, 0, 40]], 38e9) for s in (pg.Scene(), air))
print(f"rain, fog and air take {dry.gain_db()[0] - wet.gain_db()[0]:.1f} dB on 1.85 km")

# 5. A forest of single trees -------------------------------------------------
rng, wood = np.random.default_rng(4), pg.Scene()
for x, y in rng.uniform((0, -20), (70, 20), (110, 2)):
    wood.add_tree((x, y), height=rng.uniform(8, 14), width=rng.uniform(3, 5.5), crown_base=1.0, medium="conifer", shape="cone")
rx = np.c_[np.linspace(4, 68, 17), np.zeros(17), np.full(17, 1.6)]
depth = sum(v.depth((-15, 0, 2), rx) for v in wood.volumes.values())
p = pg.RayTracer(wood, max_depth=1).trace((-15, 0, 2), rx, 28e9)
free = 20 * np.log10(pg.SPEED_OF_LIGHT / 28e9 / (4 * np.pi * np.linalg.norm(rx - p.tx, axis=1)))
direct = depth * volumes.conifer().loss_db(28e9)
for i in np.argsort(depth)[::4]:
    print(f"{rx[i, 0]:3.0f} m into the forest, {depth[i]:4.1f} m of needles on the way: loss {free[i] - p.gain_db()[i]:5.1f} dB, "
          f"of the direct wave alone {direct[i]:5.1f} dB")
