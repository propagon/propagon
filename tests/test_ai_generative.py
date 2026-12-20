import warnings

import numpy as np
import pytest

from propagon import ai
from propagon.ai import generative as G

warnings.simplefilter("ignore")


def test_diffusion_learns_conditional_gaussian(tmp_path):
    rng = np.random.default_rng(0)
    c = rng.uniform(-1, 1, (6000, 1))
    x = np.c_[2 * c[:, 0] + 0.3 * rng.standard_normal(6000), -c[:, 0] + 0.5 * rng.standard_normal(6000)]
    m = ai.ConditionalDiffusion(2, 1, hidden=64, depth=2, T=50)
    h = m.fit(x, c, steps=2500, batch=256)
    assert h[-200:].mean() < h[:50].mean()
    s = m.sample(np.full((4000, 1), 0.5), seed=1)
    assert abs(s[:, 0].mean() - 1.0) < 0.1 and abs(s[:, 1].mean() + 0.5) < 0.1
    assert abs(s[:, 0].std() - 0.3) < 0.1 and abs(s[:, 1].std() - 0.5) < 0.12
    m.save(tmp_path / "m.json")
    m2 = ai.ConditionalDiffusion.load(tmp_path / "m.json")
    assert np.allclose(m2.sample(np.zeros((5, 1)), seed=3), m.sample(np.zeros((5, 1)), seed=3), atol=1e-5)


def test_ks_distance():
    a = np.arange(100.0)
    assert ai.ks_distance(a, a) == 0.0
    assert ai.ks_distance(a, a + 1000) == 1.0


def test_bundled_statistics_model_on_unseen_carrier():
    sm = ai.statistics_model()
    assert 30.0 not in sm.model.meta["train_fcs_ghz"]
    v = ai.validate_statistics(sm, "UMa", 30.0, n=1500)
    for k in G.STAT_NAMES:
        assert v[k]["ks"] < 0.1, k
    # as close to the 3GPP curves as the generator it learned from (within 1.5 dB / deg / 5 ns)
    assert v["coupling_loss"]["model_vs_3gpp"] < v["coupling_loss"]["generator_vs_3gpp"] + 1.5
    assert v["asa"]["model_vs_3gpp"] < v["asa"]["generator_vs_3gpp"] + 2.0
    s = sm.sample("InH", 6.0, 500, seed=0)
    assert np.median(s["ds"]) < 60 and set(s) == set(G.STAT_NAMES)
    with pytest.raises(ValueError):
        sm.sample("RMa", 6.0, 10)


def test_bundled_link_model_follows_distance_and_state():
    lm = ai.link_model()
    near = lm.sample("UMi", 28.0, np.full(800, 30.0), 1.5, "LOS", seed=0)["loss_db"].mean()
    far = lm.sample("UMi", 28.0, np.full(800, 300.0), 1.5, "LOS", seed=0)["loss_db"].mean()
    nlos = lm.sample("UMi", 28.0, np.full(800, 300.0), 1.5, "NLOS", seed=0)["loss_db"].mean()
    # TR 38.901 UMi LOS: 32.4 + 21 log10(d) + 20 log10(fc) -> 21 dB per decade
    assert 15 < far - near < 27
    assert nlos > far + 5
    ds = lm.sample("UMa", 6.0, np.full(800, 200.0), 1.5, "NLOS", seed=0)["ds"]
    assert 100 < np.median(ds) < 900
