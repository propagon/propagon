"""Antennas on cars and aircraft, edges, and waves around round masts (7.3).

1. an antenna on the roof of a car, solved exactly at 433 MHz
2. the same car by physical optics with edge waves, also at 5.9 GHz where the exact way is too big
3. the installed antenna in a street
4. a radio antenna under an aircraft
5. the echo of a metal plate, with and without its edges
6. the shadow of a round mast

Run: python examples/82_cars_aircraft_and_masts.py   (about a minute; needs SciPy: pip install propagon[fast])
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw


def level(field):
    """Gain in dBi from field vectors ``(directions, 3)``."""
    return 10 * np.log10(np.sum(np.abs(field) ** 2, 1) + 1e-6)


# 1. An antenna on the roof of a car, solved exactly ------------------------------
fc = 433e6
lam = pg.wavelength(fc)
rod = dict(height=0.24 * lam, width=0.02 * lam, segments=6)            # quarter-wave antenna
roof = (-0.45, 0, 1.45)                                               # middle of the roof
car, foot = fw.mount(fw.car_body(lam / 7), roof, rod["width"])        # a mesh with an edge for the antenna's foot
antenna, port = fw.monopole(base=foot.base, axis=foot.normal, across=foot.across, **rod)
exact = fw.Model([car, antenna], port).solve(fc)                       # large metal bodies go to the fast solver
print(f"car at 433 MHz: {exact.model.n_unknowns} unknowns, input impedance {exact.impedance():.0f} ohm")

# 2. The same by physical optics with edge waves ------------------------------------
alone = fw.Model(*fw.monopole(**rod), ground=True).solve(fc)           # the antenna over a flat plane, once
body = fw.car_body(9.0)                                               # only the shape: no fine mesh is needed
fast = fw.Installed(alone, body, position=roof, gain="gain")
t = np.radians(np.arange(-90, 91, 15))
cut = np.c_[np.sin(t), 0 * t, np.cos(t)]                               # from the rear over the top to the front
gain = exact.pattern_array("gain", res_deg=2).gain_local(np.abs(t), np.where(t < 0, np.pi, 0))[:, 0]
print("angle from the vertical" + "".join(f"{x:6.0f}" for x in np.degrees(t)))
print("exact (dBi)            " + "".join(f"{x:6.1f}" for x in 10 * np.log10(gain)))
print("optics and edges (dBi) " + "".join(f"{x:6.1f}" for x in level(fast.field(cut)[..., 0])))
fc = 5.9e9                                                            # vehicle radio: 5 million unknowns the exact way
rod = dict(height=0.24 * pg.wavelength(fc), width=0.02 * pg.wavelength(fc), segments=6)
alone = fw.Model(*fw.monopole(**rod), ground=True).solve(fc)
v2x = fw.Installed(alone, body, position=roof, gain="gain")
print("at 5.9 GHz (dBi)       " + "".join(f"{x:6.1f}" for x in level(v2x.field(cut)[..., 0])))

# 3. The installed antenna in a street -----------------------------------------------
pattern = v2x.pattern_array(res_deg=1)                                 # an antenna like any other of Propagon
street = pg.Scene()                                                   # add buildings as usual
rt = pg.RayTracer(street, max_depth=1)
x = np.array([10.0, 20, 40, 80])
rx = np.c_[x, np.full(4, 3.0), np.full(4, 0.6)]                        # sensors near the ground beside the road ahead
paths = rt.trace((roof[0], 0, roof[2]), rx, fc)
print("\nsensors 0.6 m above the ground ahead of the car:" + "".join(f"{q:7.0f} m" for q in x))
for name, a in (("antenna alone", fw.Installed(alone, fw.box((1e-3,) * 3, 1), (0, 0, -9), gain="gain").pattern_array(res_deg=1)),
                ("on the car", pattern)):
    p = [10 * np.log10(np.sum(np.abs(c.coeff[..., 0]) ** 2)) for c in paths.to_channel(tx_array=a)]
    print(f"  {name:14s} received power" + " " * 16 + "".join(f"{q:7.1f} dB" for q in p))

# 4. A radio antenna under an aircraft ------------------------------------------------
fc = 121.5e6                                                          # aeronautical voice radio
lam = pg.wavelength(fc)
bodies = fw.aircraft(12.0, lam / 12)                                   # fuselage, wings and tail as metal
rod = dict(height=0.24 * lam, width=0.02 * lam, segments=6)
hull, foot = fw.mount(bodies[0], (1.0, 0, -5), rod["width"])
if foot.normal[2] > 0:
    raise SystemExit("the antenna should point down")
antenna, port = fw.monopole(base=foot.base, axis=foot.normal, across=foot.across, **rod)
s = fw.Model([hull] + bodies[1:] + [antenna], port).solve(fc)
g = 10 * np.log10(s.pattern_array("gain", res_deg=5).gain_local(np.radians(100), np.radians([0, 90, 180]))[:, 0])
print(f"\naircraft of 12 m at 121.5 MHz: {s.model.n_unknowns} unknowns, {s.impedance():.0f} ohm; "
      f"10 degrees below the horizon {g[0]:.1f} dBi ahead, {g[1]:.1f} to the side, {g[2]:.1f} behind")

# 5. The echo of a metal plate -----------------------------------------------------------
fc = 5.12e9
plate = fw.box((0.0016, 0.267, 0.152), 9.0)
a = np.radians([0, 20, 40, 60, 80])
ki = -np.c_[np.cos(a), np.sin(a), 0 * a]
print("\nmetal plate of 27 x 15 cm turned by       " + "".join(f"{x:7.0f}" for x in np.degrees(a)))
for name, e in (("physical optics", False), ("with edge waves", True)):
    S = pg.radar.rcs((plate.vertices, plate.faces), fc, ki, two_sided=False, edges=e)
    print(f"  {name}, vertical polarization  " + "".join(f"{x:7.1f}" for x in 20 * np.log10(np.abs(S[:, 0, 0]))) + " dBsm")

# 6. The shadow of a round mast ------------------------------------------------------------
fc = 3.5e9
scene = pg.Scene(ground_material="concrete")
rt = pg.RayTracer(scene, max_depth=1)
tx, y = np.array([-20.0, 0, 6.0]), np.array([0, 0.2, 0.4, 0.6, 1.0, 2.0])
rx = np.c_[np.full(6, 5.0), y, np.full(6, 1.5)]
clear = rt.trace(tx, rx, fc).gain_db()
scene.add_pillar("mast", (0, 0), radius=0.3, height=12)                # round, metal; other materials work too
paths = rt.trace(tx, rx, fc)
print("\n5 m behind a mast of 60 cm, to the side by" + "".join(f"{v:7.1f} m" for v in y))
print("  change of the received power            " + "".join(f"{v:6.1f} dB" for v in paths.gain_db() - clear))
print("  waves creeping around the mast          " + "".join(f"{n:7d}  " for n in (paths.valid & (paths.kind == 9)).sum(1)))
