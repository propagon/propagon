"""Link-to-system abstraction (Propagon Link 2.0 module 5)."""
from fractions import Fraction

import numpy as np
import pytest

from propagon.link import abstraction as L
from propagon.link import adaptation as A


@pytest.fixture(scope="module")
def model():
    return L.L2SModel()


def test_esm_basics():
    s = np.array([-3.0, 0.0, 4.0, 10.0, 15.0])
    flat = np.full(7, 6.0)
    for method in L.ESM_METHODS:
        assert L.esm(flat, method, 4, 3.0) == pytest.approx(6.0, abs=1e-6)
    lin, cap = L.esm(s, "linear"), L.esm(s, "capacity")
    mi = L.esm(s, "miesm", 4)
    assert lin > cap > min(s) and lin > mi > min(s)
    assert L.esm(s, "eesm", 2, 1e6) == pytest.approx(lin, abs=1e-3)          # beta -> inf: linear average
    assert L.esm(s, "miesm", 6) == pytest.approx(A.effective_sinr(s, 6), abs=1e-9)
    with pytest.raises(ValueError):
        L.esm(s, "other")


def test_awgn_fit_reproduces_the_shipped_curves(model):
    """The model's 10 % point on the reference resource matches every simulated curve."""
    for e in A.awgn_reference()["entries"]:
        R = Fraction(e["rate1024"]).limit_denominator(4096) / 1024
        thr = model.threshold(e["qm"], R)
        assert thr == pytest.approx(e["threshold_db"], abs=0.1), (e["qm"], e["rate1024"])
    d, k = model.decoder_params(6, Fraction(600, 1024))
    assert 0.2 < d < 1.2 and 0.6 < k < 2.0
    assert model.decoder_params(1, Fraction(240, 1024)) == model.decoder_params(2, Fraction(240, 1024))


def test_block_length(model):
    """Small allocations need more SNR (short codes); the BLER curve is steeper for long ones."""
    R = Fraction(308, 1024)
    t2, t52 = model.threshold(2, R, n_re=2 * 108), model.threshold(2, R)
    assert t2 > t52 + 0.5
    s = np.array([t52 - 0.3, t52 + 0.3])
    b52 = model.bler(s, 2, R)
    b2 = model.bler(s + (t2 - t52), 2, R, n_re=2 * 108)
    assert b52[0] - b52[1] > b2[0] - b2[1]
    assert model.threshold(2, R, target=0.01) > t52 > model.threshold(2, R, target=0.5)


def test_transmit_matches_uniform_and_maps_code_blocks(model):
    R = Fraction(666, 1024)
    blk = model.transmit(np.full(L.REFERENCE_N_RE, 13.3), 6, R)
    assert blk.bler == pytest.approx(float(model.bler(13.3, 6, R)), rel=1e-9)
    assert blk.layout.C == 3 and blk.cb_bits.tolist() == list(blk.layout.E)
    # code blocks fill the REs in order: a fade on the first third hits the first block only
    s = np.full(L.REFERENCE_N_RE, 16.0)
    s[:L.REFERENCE_N_RE // 3] = 8.0
    blk = model.transmit(s, 6, R)
    assert blk.cb_bler[0] > 0.99 and blk.cb_bler[1:].max() < 1e-3 and blk.bler > 0.99
    # two layers: symbol s goes to layer s mod 2
    two = model.transmit(np.full((L.REFERENCE_N_RE // 2, 2), 13.3), 6, R)
    assert two.bler == pytest.approx(blk_uniform := float(model.bler(13.3, 6, R, n_re=L.REFERENCE_N_RE // 2,
                                                                          layers=2)), rel=1e-6)
    assert 0 < blk_uniform < 1


def test_harq_chase_and_incremental_redundancy(model):
    R = Fraction(602, 1024)
    n = L.REFERENCE_N_RE
    first = model.transmit(np.full(n, -1.0), 2, R)
    assert first.bler > 0.999
    chase = model.transmit(np.full(n, -1.0), 2, previous=first, rv=0)
    ir = model.transmit(np.full(n, -1.0), 2, previous=first, rv=2)
    # QPSK chase combining doubles the SINR of every bit
    assert chase.cb_sinr_db[0] == pytest.approx(-1.0 + 10 * np.log10(2), abs=0.01)
    assert chase.bler == pytest.approx(float(model.bler(-1.0 + 10 * np.log10(2), 2, R)), rel=1e-6)
    # incremental redundancy adds new parity bits: more bits, lower error rate
    assert ir.cb_bits[0] > chase.cb_bits[0] and ir.bler < chase.bler
    assert chase.rvs == (0, 0) and ir.rvs == (0, 2) and ir.n_tx == 2
    assert chase.conditional_bler == pytest.approx(chase.bler / first.bler)
    # a redundancy version that misses systematic bits the parity cannot recover cannot decode
    hi = Fraction(948, 1024)
    assert model.transmit(np.full(n, 40.0), 6, hi, rv=2).bler == 1.0


def test_incremental_redundancy_by_protograph_exit(model):
    """Incremental redundancy goes through a protograph EXIT analysis of the base graph: a
    retransmission that carries nothing leaves the first transmission's SINR, a stronger one
    helps more, code blocks keep their own SINRs, and the shipped decoder checks agree."""
    R = Fraction(666, 1024)
    n = L.REFERENCE_N_RE
    first = model.transmit(np.full(n, 11.0), 6, R)
    assert first.bler > 0.99
    none = model.transmit(np.full(n, -40.0), 6, previous=first, rv=2)
    assert none.cb_sinr_db == pytest.approx(np.full(first.layout.C, 11.0), abs=0.05)
    weak = model.transmit(np.full(n, 0.0), 6, previous=first, rv=2)
    strong = model.transmit(np.full(n, 4.0), 6, previous=first, rv=2)
    assert 11.0 < weak.cb_sinr_db[0] < strong.cb_sinr_db[0] and strong.bler < weak.bler
    assert strong.cb_bits[0] > first.cb_bits[0]
    # a fade on the first code block's REs of the retransmission hurts that block only
    s = np.full(n, 4.0)
    s[:n // 3] = -10.0
    faded = model.transmit(s, 6, previous=first, rv=2)
    assert faded.cb_sinr_db[0] < strong.cb_sinr_db[0] - 0.5
    assert faded.cb_sinr_db[1:] == pytest.approx(strong.cb_sinr_db[1:], abs=0.02)
    data = L.l2s_data()
    assert data["harq"]["ir"]["model_error_db"]["max_abs"] < 0.5
    assert data["harq"]["ir"]["effective_sinr_error_db"]["max_abs"] < 0.2
    assert data["harq_equal"]["ir"]["model_error_db"]["max_abs"] < 0.2
    assert data["harq_equal"]["chase"]["model_error_db"]["max_abs"] < 0.1


def test_chase_combining_in_the_soft_buffer(model):
    """Adding LLRs is maximum-ratio combining for QPSK and a little less for 16QAM and up."""
    a, b = np.array([0.5, 2.0, 10.0]), np.array([0.5, 1.0, 3.0])
    assert np.allclose(model.chase_sinr(a, b, 2), a + b)
    for qm, s in ((4, 4.0), (6, 10.0), (8, 16.0), (10, 22.0)):
        g = np.array([10 ** (s / 10)])
        c = model.chase_sinr(g, g, qm)[0]
        assert g[0] < c < 2 * g[0] * 10 ** (-0.2 / 10)                   # 0.2 dB or more below MRC here
        assert model.chase_sinr(g * 1e4, g * 1e4, qm)[0] == pytest.approx(2e4 * g[0], rel=1e-3)   # high SNR: exact
    data = L.l2s_data()["harq"]
    assert data["chase"]["model_error_db"]["max_abs"] < 0.3


def test_decoder_agrees_on_a_short_block(model):
    """A quick check against the decoder: 6 PRBs, QPSK 308/1024, at the model's 10 % point."""
    R = Fraction(308, 1024)
    ref = A.reference_resource(6)
    thr = model.threshold(2, R, n_re=ref.n_re)
    f = A.awgn_bler(2, R, [thr - 0.75, thr, thr + 0.75], ref, n_tb=300, target_errors=None, rng=3)
    assert f["bler"][0] > 0.2 and 0.04 < f["bler"][1] < 0.2 and f["bler"][2] < 0.05


def test_fading_calibration_data():
    data = L.l2s_data()
    fad = data["fading"]
    assert {e["qm"] for e in fad["entries"]} == {2, 4, 6, 8, 10}
    for v in fad["per_qm"].values():
        assert 0.3 < v["miesm"] < 6 and 0.3 < v["eesm"] < 3000
    eesm = [fad["per_qm"][q]["eesm"] for q in ("2", "4", "6", "8")]
    assert eesm == sorted(eesm)                                 # EESM needs a larger beta for denser QAM
    m = L.L2SModel("eesm")
    assert m.beta(6) == fad["per_qm"]["6"]["eesm"]
    assert L.L2SModel(beta=1.0).beta(6, Fraction(1, 2)) == 1.0


def test_system_abstraction():
    pytest.importorskip("propagon.system.abstraction")
    la = L.system_abstraction(table=2)
    thr = la.thresholds_db(24)
    assert np.all(np.diff(thr[np.isfinite(thr)]) > -0.3)
    m = la.mcs[10]
    tb = la.tbs(10, 24)
    b = la.bler(10 ** (thr[10] / 10), 10, tb, la.n_re(24))
    assert float(b) == pytest.approx(0.1, abs=0.01)
    s = la.effective_sinr(np.array([1.0, 10.0, 100.0]), m.qm)
    assert 1.0 < s < 100.0
    idx, tbs, _eff = la.select_mcs(np.full(50, 10 ** 1.5), 24)
    assert 0 <= idx <= 27 and tbs > 0
