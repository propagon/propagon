import warnings

import numpy as np
import pytest

from propagon import ai
from propagon.ai import csi as C

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def w():
    return C.layer1(ai.csi_dataset(150, seed=3))


def test_quantizer_tables_from_38214():
    assert np.isclose(C.REF_AMPLITUDES[-1], 1) and np.isclose(C.REF_AMPLITUDES[0], np.sqrt(1 / 128))
    assert np.isclose(C.DIFF_AMPLITUDES[0], 1 / (8 * np.sqrt(2))) and np.isclose(C.DIFF_AMPLITUDES[-1], 1)
    assert C.PARAM_COMBINATIONS[6] == (4, 0.5, 0.5)


def test_align_phase_keeps_sgcs(w):
    rot = w * np.exp(1j * np.random.default_rng(0).uniform(0, 6.3, w.shape[:2]))[..., None]
    a = C.align_phase(rot)
    assert np.allclose(C.sgcs_subband(a, w), 1.0)
    assert np.all(np.real(np.sum(np.conj(a[:, :-1]) * a[:, 1:], -1)) >= 0)


def test_etype2_quality_grows_with_payload(w):
    res = [C.etype2(w, pc) for pc in (1, 3, 6)]
    bits = [b for _, b in res]
    s = [np.mean(C.sgcs_subband(wh, w)) for wh, _ in res]
    assert bits[0] < bits[1] < bits[2]
    assert 0.6 < s[0] < s[1] < s[2] < 0.99
    sb, ft, a, F = C.select_bases(C.align_phase(w), 6, 14)       # all delay bases: only the beams are lost
    assert np.mean(C.sgcs_subband(C.reconstruct(sb, ft, a, F), w)) > s[2]


def test_beam_delay_transform_is_unitary(w):
    y = C.to_beam_delay(w)
    assert np.allclose(np.linalg.norm(y.reshape(len(y), -1), axis=1), np.linalg.norm(w.reshape(len(w), -1), axis=1))
    assert np.allclose(C.from_beam_delay(y), w)


def test_bundled_compressors_beat_codebook(w):
    m = C.csi_models()
    ev = C.evaluate_compression(w, {k: m[k] for k in "XYZ"}, param_combinations=(1, 2, 3, 4, 5, 6))
    for a in ev["ai"]:
        lo, hi = C.PAYLOAD_RANGES[a["range"]]
        assert lo <= a["bits"] <= hi
        assert a["gain"] > -0.02
    assert ev["ai"][0]["gain"] > 0.0


def test_prediction_baselines_and_model():
    ds = ai.csi_dataset(20, purpose="prediction", speed_kmh=30.0, seed=77)
    P, F = C.prediction_windows(ds)
    assert P.shape[1:2] == (4,) and F.shape == P[:, 0].shape
    r = C.evaluate_prediction(P, F, speed_kmh=30.0)
    assert r["ai"]["sgcs"] > r["wiener"]["sgcs"] > r["nearest"]["sgcs"]
    assert r["ai"]["nmse_db"] < r["nearest"]["nmse_db"] - 5


def test_company_comparison():
    c = C.compare_38843()
    assert c["compression"]["X"]["companies_benchmark"]["n"] > 10
    assert 0.6 < c["compression"]["X"]["companies_benchmark"]["median"] < 0.8
    assert c["prediction"][30.0]["companies_benchmark1"]["n"] > 10
