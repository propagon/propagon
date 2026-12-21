"""Dataset generator (2.11): OFDM channels for any antenna arrays from one scenario file.

Runs on the CPU with NumPy in under a minute. Traces a small city first (see 37_scenario_files.py).
"""
import os
import tempfile

import numpy as np

import propagon as pg
from propagon import atlas

# 1. A traced scenario: two base stations and a street-level grid (kept in memory here)
scene = pg.city_grid(3, 3, seed=1)
bs = np.array([[-60.0, -60.0, 35.0], [60.0, 60.0, 30.0]])
grid = atlas.user_grid(scene, half_size=100, spacing=5, height=1.5)
sc = atlas.trace_scenario("my-city", scene, {"bs": bs}, {"grid": grid}, carriers=[28e9], max_depth=2,
                          diffraction=True, max_paths=32)

# 2. The parameters: which links, which arrays, which OFDM grid (a dict, or the same as a TOML file)
params = {
    "scenario": {"tx_set": "bs", "rx_set": "grid", "carrier": 28e9, "tx_index": [0]},
    "tx_array": {"rows": 4, "cols": 8, "polarization": "X", "element": "3gpp", "orientation": "toward_center"},
    "rx_array": {"rows": 1, "cols": 2},
    "ofdm": {"subcarriers": 64, "spacing": 120e3},
    "output": {"kind": "ofdm", "dtype": "complex64"},
}
ds = atlas.generate(sc, params)
print("H:", ds.H.shape, "(tx, rx, rx ports, tx ports, subcarriers)", ds.H.dtype)
ok = np.isfinite(ds.gain_db[0])
print(f"{ok.mean():.0%} of users have paths; LOS share {ds.los[0][ok].mean():.0%}; "
      f"median delay spread {np.nanmedian(ds.delay_spread[0][ok]) * 1e9:.0f} ns")

# 3. Change one setting without tracing again: a bigger array and band-limited impulse responses
big = atlas.generate(sc, params, tx_array={"rows": 8, "cols": 8})
cir = atlas.generate(sc, params, output={"kind": "cir", "taps": 32})
print("8 x 8 array:", big.H.shape, "| impulse responses:", cir.H.shape)

# 4. Save the dataset for training and load it back (to_torch() gives PyTorch tensors)
path = os.path.join(tempfile.mkdtemp(), "my-dataset.npz")
ds.save(path)
back = atlas.load_dataset(path)
print(f"saved {os.path.getsize(path) / 1e6:.1f} MB; loaded H {back.H.shape}, equal: {np.array_equal(back.H, ds.H)}")
