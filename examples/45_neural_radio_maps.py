"""Neural radio maps (v2.20, AI part 2).

A convolutional network predicts the path gain on a ground grid around a
transmitter from the building map, then we compare it with the ray tracer it
learned from, on cities it has never seen.
"""
import time
import warnings

import numpy as np

import propagon as pg
from propagon import ai
from propagon.ai import radiomap as R

warnings.simplefilter("ignore")

# 1. Load the bundled model and make a city it has not seen
model = ai.neural_radio_map()
print("model:", model.info)
city = R.random_city(seed=424242)
tx = R.random_tx(city, np.random.default_rng(7))
print(f"{len(city.buildings)} buildings, transmitter at {np.round(tx, 1)}")

# 2. Predict a 256 x 256 m map and compare it with the ray tracer
p = model.predict(city, tx)
t0 = time.time()
_, g_rt = R.traced_excess(city, tx, p["x"], p["y"], model.fc)
t_rt = time.time() - t0
ok = np.isfinite(g_rt)
err = p["gain_db"][ok] - g_rt[ok]
print(f"network {p['t_features'] + p['t_network']:.2f} s, ray tracer {t_rt:.1f} s")
print(f"gain error on cells the tracer reaches: RMSE {np.sqrt(np.mean(err ** 2)):.1f} dB, "
      f"median |error| {np.median(np.abs(err)):.1f} dB")
nopath = ~ok & np.isfinite(p["gain_db"])
print(f"cells with no traced path: {nopath.mean():.0%} of the map; "
      f"the model marks {np.mean(p['no_path'][nopath]):.0%} of them as no path")

# 3. Evaluate on more unseen cities, and on a Manhattan grid (a different kind of city)
r = ai.evaluate_radio_map(model, n_maps=5, seed=500_000)
print(f"5 random cities: RMSE {r['rmse_db']:.1f} dB (LOS {r['rmse_los_db']:.1f}, NLOS {r['rmse_nlos_db']:.1f}), "
      f"{r['t_model_s']:.2f} s vs {r['t_tracer_s']:.1f} s per map")
grid = pg.scene.city_grid(n_x=3, n_y=3, block=60, street=24, height=(12, 40), seed=1)
r = ai.evaluate_radio_map(model, scenes=[(grid, np.array([0.0, -42.0, 10.0]))])
print(f"Manhattan grid: RMSE {r['rmse_db']:.1f} dB (LOS {r['rmse_los_db']:.1f}, NLOS {r['rmse_nlos_db']:.1f})")
