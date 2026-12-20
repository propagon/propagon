"""Generative channel models (3.0, module 3).

1. Sample serving-link statistics of a TR 38.901 calibration drop from the bundled
   diffusion model at a carrier it was not trained on (30 GHz), and compare them with
   the generator and the 3GPP calibration curves.
2. Sample path loss and delay spread of single links at chosen positions.
3. Train a new model on your own data (here: a small synthetic set) and save it.
"""
import time
import warnings

import numpy as np

from propagon import ai

warnings.simplefilter("ignore")

# 1. Network statistics at an unseen carrier
sm = ai.statistics_model()
t = time.time()
v = ai.validate_statistics(sm, "UMa", 30.0, n=2000)
print(f"UMa 30 GHz (not in training), {time.time() - t:.1f} s")
print(f"{'metric':14s} {'KS vs generator':>16s} {'model-3GPP':>11s} {'generator-3GPP':>15s}")
for k, r in v.items():
    print(f"{k:14s} {r['ks']:16.3f} {r.get('model_vs_3gpp', np.nan):11.2f} {r.get('generator_vs_3gpp', np.nan):15.2f}")

# 2. Link statistics at positions
lm = ai.link_model()
d = np.array([20, 50, 100, 200, 400])
for st in ("LOS", "NLOS"):
    s = lm.sample("UMi", 28.0, np.repeat(d, 500), 1.5, st, seed=1)
    loss = s["loss_db"].reshape(len(d), -1).mean(1)
    ds = np.median(s["ds"].reshape(len(d), -1), 1)
    print(st, "mean loss (dB):", np.round(loss, 1), " median DS (ns):", np.round(ds, 0))

# 3. Train on your own statistics (e.g. measured), conditioned on anything
rng = np.random.default_rng(0)
dist = rng.uniform(10, 300, 5000)
meas = np.c_[40 + 30 * np.log10(dist) + 6 * rng.standard_normal(5000),           # loss
             1.8 + 0.3 * np.log10(dist) + 0.2 * rng.standard_normal(5000)]       # log10 DS
m = ai.ConditionalDiffusion(2, 1, hidden=64, depth=2, T=50)
m.fit(meas, np.log10(dist)[:, None], steps=2000, batch=256)
s = m.sample(np.full((2000, 1), np.log10(100.0)), seed=2)
print(f"own model at 100 m: loss {s[:, 0].mean():.1f} dB (true 100.0), std {s[:, 0].std():.1f} dB (true 6.0)")
m.save("my_channel_model.json")
