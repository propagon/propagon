"""System 2.1: AI beam management (TR 38.843 BM-Case1 / BM-Case2)."""
import numpy as np
import pytest

from propagon.system import ai_ran as A


def test_set_b_beams():
    for n in (4, 8, 16, 32):
        b = A.set_b_beams(n)
        assert len(b) == n and len(set(b.tolist())) == n and b.min() >= 0 and b.max() < 32
    assert np.array_equal(A.set_b_beams(32), np.arange(32))


def test_beam_features_quantize_and_rx_max():
    R = np.full((2, 32, 4), -100.0)
    R[0, 5, 2] = -80.26
    R[1, 9, 0] = -71.7
    f = A.beam_features(R, np.array([5, 9]), quantize_db=1.0)
    assert f.shape == (2, 2)
    assert f[0, 0] == -80.0 and f[1, 1] == -72.0 and f[0, 1] == -100.0


def test_predictor_learns_simple_map():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 4)) * 5 - 90                      # RSRP-like (dBm)
    y = x.argmax(-1)
    m = A.BeamPredictor(4, 4, (32,), seed=0).fit(x, y, epochs=40)
    assert np.mean(m.scores(x).argmax(-1) == y) > 0.9
    assert m.n_params == 5 * 32 + 32 + 32 * 4 + 4          # input: 4 RSRPs + level


def test_reference_38843():
    r = A.reference_38843("BM-Case1", 32, 8)
    assert r["top1"]["n"] >= 50 and 40 < r["top1"]["min"] < r["top1"]["median"] < r["top1"]["max"] <= 100
    assert len(r["companies"]) >= 10
    r2 = A.reference_38843("BM-Case2", 32, 32)
    assert r2["top1"]["n"] >= 50


def test_bm_case1_small():
    res, model = A.bm_case1(n_train=800, n_test=300, set_b=8, epochs=10, chunk=400)
    assert res.rs_overhead_reduction == pytest.approx(0.75)
    assert res.ai["top1"] > res.nonai["top1"]                    # prediction beats the best measured beam
    rows = A.compare_38843(res)
    assert [r["kpi"] for r in rows][0] == "Top-1 (%)" and all(r["n"] > 0 for r in rows)
