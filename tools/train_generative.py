"""Train the bundled generative channel models (propagon/data/genchan_*.json).

    python tools/train_generative.py            # both models, about 5 minutes on a CPU

Training data come from the TR 38.901 generator (release-18 tables): calibration drops for the
network-statistics model and random links for the link model, on the carriers in
propagon.ai.generative.TRAIN_FCS_GHZ (6, 30 and 70 GHz are left out for validation).
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from propagon.ai import generative as G  # noqa: E402

warnings.simplefilter("ignore")
DATA = Path(__file__).resolve().parent.parent / "propagon" / "data"

X, C, _ = G.statistics_training_data(n_ue=2000)
m = G.ConditionalDiffusion(X.shape[1], C.shape[1])
h = m.fit(X, C, steps=8000)
m.meta = dict(task="statistics", names=list(G.STAT_NAMES), scenarios=list(G.SCENARIOS),
              train_fcs_ghz=list(G.TRAIN_FCS_GHZ), n_ue=2000, release=18)
m.save(DATA / "genchan_statistics.json")
print("statistics model: final loss", float(np.mean(h[-500:])))

X, C = G.link_training_data(n=3000)
m = G.ConditionalDiffusion(X.shape[1], C.shape[1])
h = m.fit(X, C, steps=10000)
m.meta = dict(task="link", names=list(G.LINK_NAMES), scenarios=list(G.SCENARIOS), states=list(G.STATES),
              train_fcs_ghz=list(G.TRAIN_FCS_GHZ), release=18)
m.save(DATA / "genchan_link.json")
print("link model: final loss", float(np.mean(h[-500:])))
