"""Full-wave accuracy (7.1): solve an antenna and the objects next to a link exactly.

1. a dipole and a five-element Yagi: impedance, matching and gain
2. what a head next to a phone does to its antenna
3. a metal box in the direct path of a ray-traced link
4. the radar cross section of a shape that physical optics gets wrong

Run: python examples/80_full_wave.py   (about 20 s; faster with numba: pip install propagon[fast])
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw

# 1. Antennas: impedance, matching and gain ------------------------------------
fc = 3e9
lam = pg.wavelength(fc)
s = fw.Model(*fw.dipole(0.47 * lam, radius=0.002 * lam, segments=30)).solve(fc)
print(f"dipole: {s.impedance():.1f} ohm, {s.pattern_array('gain').gain_dbi()[0]:.2f} dBi, "
      f"reflects {100 * abs(s.s_matrix(73)[0, 0]) ** 2:.1f} % of the power from a 73 ohm line")
yagi = fw.yagi(np.array([0.482, 0.442, 0.428, 0.424, 0.428]) * lam, np.array([0.2, 0.2, 0.25, 0.25]) * lam, 0.004 * lam)
y = fw.Model(*yagi).solve(fc).pattern_array("gain")
print(f"Yagi with five elements: {y.gain_dbi()[0]:.2f} dBi, beam {y.beamwidth()['azimuth']:.0f} degrees wide")

# 2. A head next to a phone ----------------------------------------------------
f2 = 0.9e9
antenna, port = fw.dipole(0.15, radius=0.001, segments=16)
free = fw.Model(antenna, port).solve(f2)
print("\ndistance to the head   efficiency   gain away from / through the head")
for gap in (0.05, 0.02, 0.01):
    head = fw.sphere(0.09, 0.03, center=(0.09 + gap, 0, 0), material=41.5 - 19.4j)      # tissue-like liquid
    near = fw.Model([antenna, head], port).solve(f2)
    away, through = 10 * np.log10(near.pattern_array("gain").gain_local(np.pi / 2, np.array([np.pi, 0.0]))[:, 0])
    print(f"{100 * gap:12.0f} cm {100 * near.efficiency()[0]:14.0f} % {away:14.1f} / {through:.1f} dBi")
print(f"        alone {100 * free.efficiency()[0]:14.0f} % {free.pattern_array('gain').gain_dbi()[0]:14.1f} dBi all around")

# 3. An object in a ray-traced link ---------------------------------------------
scene = pg.Scene()                                                 # flat ground, add buildings as usual
rt = pg.RayTracer(scene, max_depth=1)
tx, y = np.array([-3.0, 0, 1.5]), np.linspace(-1.5, 1.5, 61)
rx = np.c_[np.full(61, 3.0), y, np.full(61, 1.5)]
box = fw.FullWaveObject(fw.box((0.1, 0.3, 0.3), lam / 7), fc, position=(1.8, 0, 1.5), name="metal box")
print(f"\nmetal box, 1 x 3 x 3 wavelengths: {box.model.n_unknowns} unknowns")
empty = rt.trace(tx, rx, fc).gain_db(coherent=True)
paths = fw.trace_with_objects(rt, tx, rx, box, fc)
change = paths.gain_db(coherent=True) - empty
print(f"change of the received power behind it: {change[30]:.1f} dB in the middle, "
      f"{change.min():.1f} dB at worst, {change.max():+.1f} dB at best")

# 4. Radar cross section --------------------------------------------------------
corner = [fw.plate(0.2, 0.2, lam / 8, center=(0.1, 0.1))]
R = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])                  # turn the plate onto the other two walls
corner += [corner[0].moved(rotation=R), corner[0].moved(rotation=R @ R)]
corner = fw.merge(*corner)
look = np.array([[1.0, 1, 1]]) / np.sqrt(3)
exact = fw.Model(corner).solve(fc, -look).monostatic()[0]
po = pg.radar.rcs(corner.triangles(), fc, -look)[0]
print(f"\ntrihedral corner of 2 wavelengths: {pg.radar.rcs_dbsm(exact):.1f} dBsm full wave, "
      f"{pg.radar.rcs_dbsm(po):.1f} dBsm with single-bounce physical optics")
print(f"textbook peak for three bounces: {10 * np.log10(12 * np.pi * 0.2 ** 4 / lam ** 2):.1f} dBsm")
