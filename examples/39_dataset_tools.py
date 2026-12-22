"""Dataset tools (2.12): pick users, filter paths, add Doppler and merge datasets.

Runs on the CPU with NumPy in under a minute. Traces a small city first (see 37_scenario_files.py).
"""
import numpy as np

import propagon as pg
from propagon import atlas

scene = pg.city_grid(3, 3, seed=1)
bs = np.array([[-60.0, -60.0, 35.0], [60.0, 60.0, 30.0]])
grid = atlas.user_grid(scene, half_size=100, spacing=5, height=1.5)
sc = atlas.trace_scenario("my-city", scene, {"bs": bs}, {"grid": grid}, carriers=[28e9], max_depth=2,
                          diffraction=True, max_paths=32)
params = {"scenario": {"tx_set": "bs", "rx_set": "grid", "carrier": 28e9, "tx_index": [0]},
          "tx_array": {"rows": 4, "cols": 4}, "ofdm": {"subcarriers": 32, "spacing": 120e3}}
ds = atlas.generate(sc, params)
print("full dataset:", ds.H.shape)

# 1. Choose users: evenly spaced, random, where the signal is strong, in a box, along a street
print("sample 100:", ds.sample(100).H.shape[1], "| random 100:", ds.sample(100, "random", seed=1).H.shape[1],
      "| weighted by power:", ds.sample(100, weight="power").H.shape[1])
print("in a box:", ds.within(x=(-50, 50), y=(0, 100)).H.shape[1],
      "| with paths:", ds.active().H.shape[1],
      "| SNR above 0 dB:", ds.coverage(min_snr_db=0, tx_power_dbm=43, noise_dbm=-94).H.shape[1])
road = ds.along([[-100, -40], [100, -40]], width=3)
print("along the street y = -40 m:", road.H.shape[1], "users, in order")

# 2. Keep only some paths: line of sight and single reflections, at most 10 per user
first = ds.filter_paths(kinds=["LOS", "reflection"], max_order=1, max_paths=10)
g_all, g_first = 10 * np.log10(np.mean(np.abs(ds.H) ** 2)), 10 * np.log10(np.mean(np.abs(first.H) ** 2))
print(f"mean channel gain, all paths {g_all:.1f} dB, LOS and first-order reflections {g_first:.1f} dB")

# 3. Doppler on a stored scenario: users moving at 15 m/s along y, the channel over 1 ms
v = road.with_velocity(rx_velocity=[0.0, 15.0, 0.0])
ts = v.time_series([0.0, 0.5e-3, 1e-3])
print("time series:", ts.H.shape, "(time, tx, rx, rx ports, tx ports, subcarriers)")

# 4. Statistics, and two datasets merged into one
s = ds.stats()
print("stats:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in list(s.items())[:6]})
both = atlas.merge(ds.within(x=(-100, -1)), ds.within(x=(0, 100)))   # west and east halves
print("merged:", both.H.shape)
