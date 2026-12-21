"""Moving scenes (2.6): cars and a bus on the street, a walking user, Doppler
of every path, and the channel over time.

Runs on the CPU with NumPy in under a minute.
"""
import numpy as np

import propagon as pg
from propagon import objects as O

scene = pg.city_grid(3, 3, seed=2)                       # 9 concrete blocks, streets along x, y = +-40
bus = scene.add_object(O.bus(position=(-80, -44, 0), velocity=(12, 0, 0)))         # 43 km/h east
car = scene.add_object(O.car(position=(60, -37, 0), orientation=(180, 0, 0), velocity=(-15, 0, 0)))
van = scene.add_object(O.van(position=(-37, -90, 0), orientation=(90, 0, 0), velocity=(0, 10, 0),
                             angular_velocity=(0, 0, 0.2)))  # turning left
print(scene.summary())

fc = 28e9
tx = np.array([-100.0, -32.0, 6.0])                      # roadside unit on a lamp post
rx = np.array([[20.0, -48.0, 1.5]])                      # pedestrian on the sidewalk
v_rx = np.array([0.0, 1.4, 0.0])                         # walking north
rt = pg.RayTracer(scene, max_depth=2, mixed=True)

# 1. Doppler of every path at t = 0
p = rt.trace(tx, rx, fc, rx_velocity=v_rx)
v = p.valid[0]
print(f"\n{v.sum()} paths at t = 0 (delay ns, gain dB, Doppler Hz, type):")
names = pg.raytrace.KIND_NAMES
g = 10 * np.log10(p.path_gain()[0, v])
for t, gg, fd, k in sorted(zip(p.delay[0, v] * 1e9, g, p.doppler[0, v], p.kind[0, v]))[:12]:
    print(f"  {t:8.2f}  {gg:7.1f}  {fd:+8.1f}  {names[k]}")

# 2. The channel over 2 ms from this one trace (each path turns by its Doppler) ...
ts = np.linspace(0, 2e-3, 21)
ch = p.to_channel(times=ts)[0]
h_doppler = ch.coeff[:, 0, 0].sum(-1)
# ... against re-tracing the moving scene at every time
series = rt.trace_series(tx, rx, fc, ts, rx_velocity=v_rx)
h_traced = np.array([s.to_channel()[0].coeff[0, 0, 0].sum() for s in series])
err = np.max(np.abs(h_doppler - h_traced) / np.abs(h_traced))
print(f"\nnarrowband channel over 2 ms: Doppler extrapolation vs re-tracing, max relative error {err:.1e}")

# 3. One second at 10 snapshots: the scene really moves (paths appear and vanish)
series = rt.trace_series(tx, rx, fc, np.linspace(0, 1, 11), rx_velocity=v_rx)
for t, s in zip(np.linspace(0, 1, 11), series):
    print(f"  t = {t:3.1f} s  paths {int(s.valid.sum()):3d}  gain {s.gain_db()[0]:6.1f} dB  "
          f"max |Doppler| {np.abs(s.doppler).max(initial=0):6.1f} Hz")
print("bus back at", bus.position, "after trace_series")

# 4. Edit the scene: take the bus away and make one block glass
scene.remove("bus")
scene.set_material("block 1,0", "itu-glass")
print(f"\nwithout the bus, block 1,0 of glass: gain {rt.trace(tx, rx, fc).gain_db()[0]:.1f} dB")
