"""Walls, windows and antenna panels solved by finite elements (7.2): structures that repeat every few centimetres.

1. how much a wall of hollow blocks lets through, next to a solid one
2. the extra directions into which such a wall sends power
3. a window with an energy-saving coating, with and without a pattern of thin lines
4. a room behind a hollow wall in the ray tracer
5. one patch antenna inside a large panel

Run: python examples/81_walls_with_an_inside.py   (about 20 s)
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw

db = lambda x: 20 * np.log10(np.abs(x))                              # noqa: E731

# 1. A wall of hollow blocks ----------------------------------------------------
blocks = fw.hollow_blocks(length=0.39, thickness=0.19, web=0.03)      # two holes per block, concrete
print("carrier   hollow blocks   solid concrete (loss straight through, vertical polarisation)")
for f in (0.9e9, 1.8e9, 3.5e9, 5.8e9):
    hollow = blocks.solve(f).transmission()[0, 0]
    solid = pg.materials.slab_coefficients([("itu-concrete", 0.19)], f, np.array([1.0]))[2][0]
    print(f"{f / 1e9:4.1f} GHz {-db(hollow):10.1f} dB {-db(solid):14.1f} dB")

# 2. Extra directions -----------------------------------------------------------
fc = 3.5e9
s = blocks.solve(fc, theta=40)
print(f"\nwave at 40 degrees, {fc / 1e9} GHz: {100 * s.absorbed()[0]:.0f} % of the power is lost in the concrete")
for o in s.orders():
    if o["power"][0] > 0.005:
        angle = np.degrees(np.arctan2(o["direction"][0], abs(o["direction"][2])))
        print(f"  {o['side']:11s} order {o['order'][0]:+d} at {angle:6.1f} degrees: {100 * o['power'][0]:5.1f} %")

# 3. A window with an energy-saving coating ---------------------------------------
plain, coated = fw.coated_window(resistance=1e9), fw.coated_window(resistance=4.0)
lines = fw.coated_window(resistance=4.0, pitch=0.003, line=0.0002)      # uncoated lines 0.2 mm wide every 3 mm
print("\ndouble glazing       no coating   coating   coating with lines")
for f in (0.9e9, 3.5e9):
    print(f"{f / 1e9:4.1f} GHz loss " + "".join(f"{-db(w.solve(f, order=2).transmission()[0, 0]):10.1f} dB" for w in (plain, coated, lines)))

# 4. In the ray tracer ------------------------------------------------------------
fw.wall_material("hollow-blocks", blocks)                             # now a material like any other
wall = np.array([[0, 0, 0], [12, 0, 0], [12, 0, 3], [0, 0, 3.0]])
tx, x = np.array([3.0, -8.0, 2.0]), np.linspace(2, 10, 17)
rx = np.c_[x, np.full(17, 2.5), np.full(17, 1.5)]                      # a line of receivers 2.5 m behind the wall
print("\nbehind the wall     median path gain   paths over extra directions")
for name in ("itu-concrete", "hollow-blocks"):
    scene = pg.Scene()
    scene.ground_plane = False
    material = pg.layered_material("solid-wall", [(name, 0.19)]) if name == "itu-concrete" else name
    scene.add_mesh(wall, np.array([[0, 1, 2], [0, 2, 3]]), material=material)
    rt = pg.RayTracer(scene, wall_model="slab", refraction=True, max_depth=1, diffraction=False)
    p = rt.trace(tx, rx, fc)
    print(f"{name:15s} {np.median(p.gain_db()):15.1f} dB {(p.valid & (p.kind == 8)).sum() / 17:17.1f} per receiver")

# 5. A patch inside a large panel ----------------------------------------------------
lam = pg.wavelength(fc)
a, h, L = 0.5 * lam, 0.02 * lam, 0.292 * lam
patch = fw.Cell((a, a), h, 2.55 - 0.003j, backing="metal").sheet(((a - L) / 2, (a + L) / 2), ((a - L) / 2, (a + L) / 2), h)
patch.port((a / 2 + 0.055 * lam, a / 2), (0, h), 0.02 * a)
print("\npatch among many, half a wavelength apart: scan angle, impedance, realised gain")
for t in (0, 20, 40, 60):
    q = patch.solve(fc, t, 0)
    print(f"  {t:2d} degrees {q.impedance():18.1f} ohm {10 * np.log10(np.sum(np.abs(q.element_field()) ** 2)):6.1f} dBi")
panel_element = patch.element_pattern(fc, res_deg=30)                 # for a Transmitter; use a finer step in earnest
print(f"as an antenna for the simulator: {panel_element.gain_dbi()[0]:.1f} dBi")
