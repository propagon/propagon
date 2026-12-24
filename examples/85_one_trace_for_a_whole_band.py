"""One ray trace for a whole band (7.6).

Walls, edges and antennas change with the frequency. The tracer searches the
paths once and finds their amplitudes at as many frequencies as they need.

Runs in a few seconds. python examples/85_one_trace_for_a_whole_band.py
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw

# 1. A street whose walls have a front and a back ------------------------------
street = pg.Scene()
for (x, y), material in zip(((-30, 0), (30, 0), (0, 40), (0, -40)), ("concrete", "brick", "itu-glass", "concrete")):
    street.add_building([(x - 12, y - 11), (x + 12, y - 11), (x + 12, y + 11), (x - 12, y + 11)], 15, material=material)
tracer = pg.RayTracer(street, wall_model="slab")
tx, rx = [0.0, 5.0, 8.0], [[5.0, -14.0, 1.5], [-3.0, 17.0, 1.5]]
paths = tracer.trace_band(tx, rx, (57e9, 66e9))
print(f"street, 57 to 66 GHz: {paths.valid.sum()} paths, amplitudes known at {len(paths.nodes)} frequencies, "
      f"largest error in between {100 * paths.error:.2f} % with half of them")
strongest = np.argsort(-paths.path_gain()[0])[:4]
for j in strongest:
    gain = 20 * np.log10(np.linalg.norm(paths.a_at(np.linspace(57e9, 66e9, 200))[:, 0, j], axis=(1, 2)))
    print(f"  {pg.raytrace.KIND_NAMES[paths.kind[0, j]]:12s} {paths.delay[0, j] * 1e9:6.1f} ns, {gain.min():7.1f} to {gain.max():6.1f} dB over the band, "
          f"energy {abs(paths.late[0, j]) * 1e9:.2f} ns later")

# 2. What one amplitude per path misses, and channels that keep it --------------
f = np.linspace(57e9, 66e9, 1001)
H = paths.response(f)
for copies in (1, 5, None):
    channel = paths.to_channel(taps=copies)[0]
    G = channel.frequency_response(1.0, carriers=f - paths.fc, excess_delay=False)[0]
    miss = np.sqrt(np.mean(np.abs(G - H[0]) ** 2) / np.mean(np.abs(H[0]) ** 2))
    print(f"channel with {channel.path_info['taps']} copies of every path: response off by {100 * miss:.1f} %")

# 3. A short pulse around the corner of a metal container -----------------------
yard = pg.Scene()
yard.add_building([(0, 0), (6, 0), (6, 6), (0, 6)], 3, material="metal")
corner = pg.RayTracer(yard, max_depth=1).trace_band([4.0, -2.0, 1.5], [[-0.8, 1.2, 1.5]], (3.1e9, 10.6e9))
t, h = corner.impulse_response()
p = np.abs(h[0, :, 0, 0]) ** 2
low, high = (corner.power([x])[0, 0] for x in (3.1e9, 10.6e9))
print(f"around the corner: first energy after {t[np.argmax(p > 0.01 * p.max())] * 1e9:.1f} ns, {10 * np.log10(low / high):.1f} dB more at 3.1 than at 10.6 GHz "
      f"({20 * np.log10(10.6 / 3.1):.1f} dB in free space)")

# 4. 64 antennas with phase shifters set for 145 GHz: the beam turns with the frequency
array = pg.AntennaArray(rows=1, cols=64, polarization="V", fc=145e9)
angle = np.radians(45)
steer = np.exp(-1j * np.pi * np.sin(angle) * np.arange(64)) / 8
field = pg.RayTracer(pg.Scene(), max_depth=0).trace_band([0, 0, 10.0], [[30 * np.cos(angle), 30 * np.sin(angle), 10.0]], (140e9, 150e9))
for x in (140e9, 145e9, 150e9):
    got = np.abs(field.response([x], array)[0, 0, 0] @ steer) / (pg.SPEED_OF_LIGHT / (4 * np.pi * x * 30))
    print(f"beam at 45 degrees, {x / 1e9:.0f} GHz: {20 * np.log10(got):.1f} dBi")

# 5. A wire of 40 mm, solved at as many frequencies as it needs -----------------
wire = fw.Model(*fw.dipole(0.04, radius=1e-3, segments=20))
antenna = pg.BandAntenna.over((3.1e9, 10.6e9), lambda x: wire.solve(x).pattern_array(res_deg=6.0))
print(f"wire antenna: {len(antenna.freqs)} solutions")
for elevation in (0, 50):
    e = np.radians(elevation)
    to = [[5 * np.cos(e), 0.0, 20 + 5 * np.sin(e)]]
    link = pg.RayTracer(pg.Scene(), max_depth=0).trace_band([0, 0, 20.0], to, (3.1e9, 10.6e9))
    gain = 20 * np.log10(np.abs(link.response(np.array([3.5e9, 7e9, 10.5e9]), tx_array=antenna)[0, :, 0, 0])
                         / (pg.SPEED_OF_LIGHT / (4 * np.pi * np.array([3.5e9, 7e9, 10.5e9]) * 5)))
    print(f"  {elevation} degrees up: {gain[0]:.1f}, {gain[1]:.1f} and {gain[2]:.1f} dBi at 3.5, 7 and 10.5 GHz")
