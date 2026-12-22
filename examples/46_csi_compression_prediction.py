"""CSI compression and CSI prediction (v2.24, AI part 2, 3GPP TR 38.843).

Compares the Rel-16 enhanced Type II codebook with the bundled two-sided AI
models, and the nearest historical CSI and a Wiener filter with the bundled AI
predictor, then puts the results next to the company results of TR 38.843.
"""
import warnings

import numpy as np

from propagon import ai
from propagon.ai import csi

warnings.simplefilter("ignore")

# 1. Channels with the TR 38.843 CSI assumptions (UMa, 2 GHz, 32 ports, 4 UE antennas)
w = csi.layer1(ai.csi_dataset(500, seed=4242))          # layer-1 eigenvectors, 14 subbands x 32 ports
print("eigenvectors:", w.shape)

# 2. Enhanced Type II codebook against the AI compressors, SGCS against payload
models = csi.csi_models()
ev = csi.evaluate_compression(w, {k: models[k] for k in "XYZ"})
for e in ev["etype2"]:
    print(f"  eType II paramCombination {e['param_combination']}: {e['bits']:3d} bits  SGCS {e['sgcs']:.3f}")
for a in ev["ai"]:
    print(f"  AI model {a['range']}: {a['bits']:3d} bits  SGCS {a['sgcs']:.3f} "
          f"(codebook at or below that payload {a['etype2_same_payload']:.3f})")

# 3. CSI prediction 5 ms ahead from 4 snapshots, at 30 km/h
ds = ai.csi_dataset(60, purpose="prediction", speed_kmh=30.0, seed=4243)
past, fut = csi.prediction_windows(ds)
r = csi.evaluate_prediction(past, fut, speed_kmh=30.0)
for k, v in r.items():
    print(f"  {k:8s} SGCS {v['sgcs']:.3f}  NMSE {v['nmse_db']:6.1f} dB")

# 4. Next to the companies of TR 38.843 (median of their results)
c = csi.compare_38843(ev, {30.0: r})
for k, row in c["compression"].items():
    print(f"  range {k}: codebook {row['propagon_benchmark']:.3f} (companies {row['companies_benchmark']['median']:.3f}),"
          f" AI gain {row['propagon_gain']:+.3f} (companies {row['companies_gain']['median']:+.3f})")
row = c["prediction"][30.0]
print(f"  30 km/h: nearest CSI {row['propagon_benchmark1']:.3f} (companies {row['companies_benchmark1']['median']:.3f}),"
      f" AI gain {row['propagon_gain']:+.3f} (companies {row['companies_gain']['median']:+.3f})")

# 5. Encode and decode yourself: the UE sends the basis indices and the latent bits
m = models["X"]
bases, idx = m.encode(w[:3])
print("latent indices of the first UE:", idx[0][:10], "...", m.payload, "bits per report")
print("SGCS:", np.round(csi.sgcs_subband(m.decode(bases, idx), csi.align_phase(w[:3])).mean(1), 3))
