"""AI/ML datasets with the TR 38.843 evaluation assumptions (3.0, module 1).

Generates small CSI, beam-management and positioning datasets, saves one,
and scores simple non-AI baselines with the study's metrics, the numbers an
AI model trained on these datasets has to beat:

* CSI compression: keep the K strongest of the 32 DFT (angle) components of
  each eigenvector, measured by SGCS.
* Beam prediction (BM-Case1): pick the best Tx beam inside Set B (every
  fourth beam), measured by Top-1, Top-2/1 and the RSRP loss.
* Positioning: weighted centroid of the TRPs by first-path power.

The same datasets come from the shell with
``propagon dataset csi -n 1000 --out csi.npz``.
"""
import os
import tempfile
import warnings

import numpy as np

from propagon import ai

warnings.simplefilter("ignore")

# ---- CSI feedback (Table 6.2.1-1) ----
csi = ai.csi_dataset(100, seed=1)
print(csi.summary())
W = csi["W"][:, 0, :, :1, :]                         # layer 1, (U, subbands, 1, 32)
F8, F2 = np.fft.fft(np.eye(8)) / np.sqrt(8), np.fft.fft(np.eye(2)) / np.sqrt(2)
B = np.kron(F8, np.kron(F2, np.eye(2)))              # 2-D DFT; ports ordered (column, row, pol)
for K in (4, 8, 16):
    c = W @ B.conj()                                 # angle-domain coefficients
    keep = np.argsort(-np.abs(c), axis=-1)[..., :K]
    m = np.zeros_like(c)
    np.put_along_axis(m, keep, np.take_along_axis(c, keep, -1), -1)
    print(f"  K={K:2d} strongest DFT components: mean SGCS {ai.sgcs(m @ B.T, W).mean():.3f}")

# ---- beam management (Table 6.3.1-1) ----
bm = ai.beam_dataset(100, seed=2)
R = bm["rsrp_dbm"][:, 0]                             # (U, 32 Tx beams, 8 Rx beams)
set_b = np.asarray(bm.meta["config"]["set_b"])
scores = np.full(R.shape[:2], -np.inf)
scores[:, set_b] = R[:, set_b].max(-1)               # only Set B is measured
print(bm.summary())
print("  Set B best beam as Set A prediction:", ai.beam_metrics(scores, R, k=2))

# ---- positioning (Table 6.4.1-1) ----
pos = ai.positioning_dataset(40, seed=3)
trp = np.asarray(pos.meta["config"]["trp"])
p = np.abs(pos["cir"][:, :, 0]) ** 2
w = p.max(-1)                                        # strongest tap per TRP
est = (w[..., None] * trp[None, :, :2]).sum(1) / w.sum(1, keepdims=True)
err = np.linalg.norm(est - pos["position"][:, :2], axis=-1)
print(pos.summary())
print(f"  weighted-centroid baseline: median error {np.median(err):.1f} m, 90 % {np.percentile(err, 90):.1f} m")

out = os.path.join(tempfile.mkdtemp(prefix="propagon-"), "beams.npz")
print("saved", bm.save(out), "->", ai.load_dataset(out).summary().splitlines()[0])
