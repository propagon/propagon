"""Link 1.3 (Link 2.0 module 3): link adaptation and HARQ."""
import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

import propagon.link as L
from propagon.link import adaptation as A
from propagon.link.sch import mcs, mcs_table


# --- extracted tables -------------------------------------------------------------------------
def test_cqi_tables_extracted():
    t1 = A.cqi_table("table1")
    assert len(t1) == 16 and t1[0][1] is None
    assert t1[1] == (1, 2, Fraction(78, 1024), 0.1523)
    assert t1[15] == (15, 6, Fraction(948, 1024), 5.5547)
    assert A.cqi_table("table2")[15][1] == 8
    assert A.cqi_table("table3")[1][2] == Fraction(30, 1024)
    assert A.cqi_table("table4-r17")[15][1] == 10
    for t in A.CQI_TABLES:                       # efficiencies increase with the index
        eff = [r[3] for r in A.cqi_table(t)[1:]]
        assert all(b > a for a, b in pairwise(eff))
        assert all(abs(q * float(r) - e) < 6e-4 for _, q, r, e in A.cqi_table(t)[1:])
    assert A.cqi_bler_target("table1") == 0.1 and A.cqi_bler_target("table3") == 1e-5


def test_subband_cqi_and_harq_tables():
    assert [A.subband_cqi_code(o) for o in (-3, -1, 0, 1, 2, 5)] == [3, 3, 0, 1, 2, 2]
    assert [A.subband_cqi_offset(c) for c in range(4)] == [0, 1, 2, -1]
    assert A.rv_sequence(0) == (0, 2, 3, 1) and A.rv_sequence(3) == (3, 1, 0, 2)
    assert A.pdsch_processing_symbols(1) == 13 and A.pdsch_processing_symbols(1, dmrs_pos0=True) == 10
    assert A.pdsch_processing_symbols(0) == 13 and A.pdsch_processing_symbols(0, l1_12=True) == 14
    assert A.pdsch_processing_symbols(1, capability=2) == 4.5
    t = A.adaptation_tables()
    assert t["dci_1_1"]["harq_process_bits"] == 4 and t["dci_1_1"]["mcs_bits"] == 5
    assert t["k1_dci_1_0"] == list(range(1, 9))
    assert t["rrc"]["csi_report_periods_slots"] == [4, 5, 8, 10, 16, 20, 40, 80, 160, 320]


def test_min_k1():
    # N1 = 13 symbols at 30 kHz: a PUCCH at symbol 12 of the next slot is 12 symbols late -> K1 = 2
    assert A.min_k1(1) == 2
    assert A.min_k1(1, pucch_symbol=13) == 1
    assert A.min_k1(0, capability=2) == 1
    assert A.min_k1(3) == 2                       # N1 = 24 at 120 kHz
    with pytest.raises(ValueError):
        A.HARQConfig(k1=16)
    with pytest.raises(ValueError):
        A.HARQConfig(combining="soft")
    assert A.HARQConfig(combining="chase").rv(2) == 0 and A.HARQConfig().rv(2) == 3


def test_reference_resource_and_cqi_tbs():
    ref = A.reference_resource(52)
    assert ref.dmrs_symbols == 3 and ref.n_re == 12 * 9 * 52
    for c in (1, 7, 15):
        _, qm, R, _ = A.cqi_table("table1")[c]
        tbs = A.cqi_tbs(c, "table1", ref)
        G = ref.n_re * qm
        r = A.effective_code_rate(tbs, G, R)
        assert abs(r - float(R)) < 0.01
        assert A.cqi_tbs(c, "table1", ref, mcs_table="qam64") > 0
    assert A.cqi_tbs(0) == 0


# --- mutual information and MIESM --------------------------------------------------------------
def test_bicm_mutual_information():
    # QPSK is two BPSK on the axes at half the energy: I(0 dB) is the binary-input AWGN capacity at
    # 0 dB per real dimension (0.4859); BPSK on one axis gets twice that SNR (0.7215)
    assert abs(float(A.bicm_mi(0.0, 2)) - 0.4859) < 2e-3
    assert abs(float(A.bicm_mi(0.0, 1)) - 0.7215) < 2e-3
    for qm in (2, 4, 6, 8, 10):
        mi = A.bicm_mi(np.arange(-10, 40, 1.0), qm)
        assert np.all(np.diff(mi) >= 0) and mi[-1] > 0.999
        assert abs(float(A.bicm_mi_inverse(A.bicm_mi(12.3, qm), qm)) - 12.3) < 0.05
    # higher orders need more SNR for the same information per bit
    assert A.bicm_mi(10.0, 2) > A.bicm_mi(10.0, 4) > A.bicm_mi(10.0, 6) > A.bicm_mi(10.0, 8)


def test_effective_sinr():
    assert abs(A.effective_sinr(np.full(50, 7.0), 4) - 7.0) < 0.02
    e = A.effective_sinr([0.0, 20.0], 6)
    assert 0.0 < e < 10 * np.log10((1 + 100) / 2)   # below the mean linear SINR (17 dB)
    H = (np.random.default_rng(1).standard_normal((5, 2, 2)) + 1j) / 2
    W = np.eye(2)[None] / np.sqrt(2)
    s = A.post_mmse_sinr(H, W, 0.1)
    assert s.shape == (5, 2) and np.all(s > 0)


# --- AWGN reference curves -----------------------------------------------------------------------
def test_awgn_reference_covers_every_entry():
    ref = A.awgn_reference()
    rows = ref["entries"]
    assert ref["target"] == 0.1
    have = {(e["qm"], e["rate1024"]) for e in rows}
    for t in ("qam64", "qam256", "qam64LowSE", "qam1024"):
        for i, qm, _, _ in mcs_table(t):
            assert (qm, float(mcs(i, t)[1] * 1024)) in have, (t, i)
    for t in A.CQI_TABLES:
        for _, qm, R, _ in A.cqi_table(t)[1:]:
            assert (qm, float(R * 1024)) in have
    for qm in (2, 4, 6, 8, 10):
        e = sorted((x for x in rows if x["qm"] == qm), key=lambda x: x["rate1024"])
        thr = [x["threshold_db"] for x in e]
        assert all(b > a for a, b in pairwise(thr)), qm
        # LDPC with max-log demapping stays 0.5 to 2 dB from the BICM limit (furthest for the
        # lowest QPSK rates, where rate matching repeats the mother code)
        gaps = [x["threshold_db"] - x["mi_db"] for x in e]
        assert min(gaps) > 0.5 and max(gaps) < 2.0, (qm, gaps)


def test_awgn_threshold_and_normal_approximation():
    sim = A.awgn_threshold(2, Fraction(120, 1024))
    na = A.normal_threshold(2, Fraction(120, 1024))
    assert 0.0 < sim - na < 1.5
    # interpolated between two simulated rates
    mid = A.awgn_threshold(2, Fraction(140, 1024))
    assert A.awgn_threshold(2, Fraction(120, 1024)) < mid < A.awgn_threshold(2, Fraction(157, 1024))
    # a lower error target needs more SNR
    assert A.awgn_threshold(2, Fraction(120, 1024), 1e-5) > sim + 0.2
    c1 = A.cqi_thresholds("table1")
    assert c1[0] == -math.inf and all(b > a for a, b in pairwise(c1[1:]))
    c3 = A.cqi_thresholds("table3")
    assert c3[1] > A.awgn_threshold(2, Fraction(30, 1024))


def test_awgn_bler_brackets_the_threshold():
    thr = A.awgn_threshold(2, Fraction(120, 1024))
    r = A.awgn_bler(2, Fraction(120, 1024), [thr - 1.0, thr + 1.0], n_tb=40, target_errors=None, rng=3)
    assert r["bler"][0] > 0.4 and r["bler"][1] < 0.05


# --- feedback, MCS, outer loop -----------------------------------------------------------------
def test_select_cqi_at_thresholds():
    thr = A.cqi_thresholds("table1")
    for c in (3, 9, 14):
        assert A.select_cqi(np.full(10, thr[c] + 0.01), "table1") == c
        assert A.select_cqi(np.full(10, thr[c] - 0.01), "table1") == c - 1
    assert A.select_cqi(np.full(10, -30.0)) == 0
    assert A.select_cqi(np.full(10, 40.0), "table2") == 15


def test_select_mcs_follows_cqi_and_offset():
    m = [A.select_mcs(c) for c in range(16)]
    assert all(b >= a for a, b in pairwise(m)) and m[15] == 28
    assert A.select_mcs(10, offset_db=3.0) < A.select_mcs(10)
    assert A.select_mcs(12, "table2") <= 27
    # the chosen MCS needs no more SNR than the CQI stands for
    thr = A.mcs_thresholds("qam64")
    for c in range(1, 16):
        assert thr[A.select_mcs(c)] <= A.cqi_snr(c) or A.select_mcs(c) == 0


def test_outer_loop_settles_at_target():
    rng = np.random.default_rng(0)
    ol = A.OuterLoop(target=0.1, step_db=0.5)
    nacks = []
    for _ in range(20000):                         # error probability falls 10 x per 2 dB of back-off
        p = min(1.0, 0.5 * 10 ** (-ol.offset_db / 2))
        nack = rng.random() < p
        nacks.append(nack)
        ol.update(not nack)
    assert abs(np.mean(nacks[2000:]) - 0.1) < 0.01
    off = A.OuterLoop(enabled=False)
    off.update(False)
    assert off.offset_db == 0.0


def test_csi_feedback_rank_and_subbands():
    rng = np.random.default_rng(4)
    n_prb = 24
    # two strong orthogonal eigenmodes: rank 2 at high SNR, rank 1 at low SNR
    U = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))[0]
    V = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    H = np.stack([U @ np.diag([1.0, 0.8]) @ V[:, :2].conj().T * np.sqrt(2) for _ in range(n_prb)])
    cfg = L.CSIConfig(codebook="svd")
    hi = A.csi_feedback(H, 10 ** (-2.5), cfg, subband_size=4)
    lo = A.csi_feedback(H, 10 ** (0.5), cfg)
    assert hi.rank == 2 and lo.rank == 1
    assert hi.cqi > lo.cqi and set(hi.rates) == {1, 2}
    assert len(hi.subband_cqi) == 6 and all(c in (0, 1, 2, 3) for c in hi.subband_codes)
    assert hi.efficiency == pytest.approx(A.cqi_table("table1")[hi.cqi][3] * 2)
    one = A.csi_feedback(H, 10 ** (-2.5), cfg, rank=1)
    assert one.rank == 1 and set(one.rates) == {1}
    with pytest.raises(ValueError):
        A.csi_feedback(H, 1.0, cfg, rank=3)


# --- closed loop -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def car():
    return L.Carrier(scs_khz=30, n_rb=12)


def test_run_adaptive_awgn(car):
    r = A.run_adaptive(car, None, 8.0, 60, rng=1)
    assert r.idle_share == 0 and r.n_tb > 40 and r.throughput_mbps > 0
    assert r.settings["k1"] == 2 and r.settings["rtt"] == 4 and r.settings["csi_delay"] == 10
    assert r.bler_first < 0.35 and r.residual_bler == 0
    assert len(r.trace["mcs"]) == 60 and len(r.reports) == 6      # measured every 10 slots, used 10 later
    # one HARQ process with a 4-slot round trip fills one slot in four
    one = A.run_adaptive(car, None, 8.0, 40, harq=A.HARQConfig(processes=1), rng=1)
    assert 0.7 <= one.idle_share <= 0.8
    d = r.as_dict()
    assert d["trace"]["mcs"][0] >= 0 and "throughput_mbps" in d


def test_incremental_redundancy_beats_chase(car):
    kw = {"fixed_mcs": 26, "rng": 2}
    ir = A.run_adaptive(car, None, 12.0, 24, **kw)
    cc = A.run_adaptive(car, None, 12.0, 24, harq=A.HARQConfig(combining="chase"), **kw)
    assert ir.bler_first == 1.0 and cc.bler_first == 1.0
    assert ir.throughput_mbps > 1.5 * cc.throughput_mbps
    assert set(np.unique(ir.trace["rv"][ir.trace["tx"] > 0])) <= {0, 2, 3, 1}
    assert set(np.unique(cc.trace["rv"][cc.trace["tx"] > 0])) == {0}


def test_run_adaptive_fading_mimo(car):
    from propagon import AntennaArray
    from propagon.cdl import CDL
    tx = AntennaArray(rows=1, cols=2, polarization="X", element="3gpp")
    rx = AntennaArray(rows=1, cols=1, polarization="X")
    n = 10 + 30
    ch = CDL.from_3gpp("C", delay_spread=100e-9).channel(3.5e9, tx_array=tx, rx_array=rx, speed=1.0,
                                                          times=np.arange(n + 1) * 0.5e-3, rng=5)
    csi = L.CSIConfig(codebook="type1", port_order=tuple(int(x) for x in L.port_order(tx)))
    r = A.run_adaptive(car, ch, 20.0, 30, csi=csi, genie=True, estimator="lmmse", rng=3)
    assert r.mean_rank >= 1.0 and r.throughput_mbps > 0 and r.genie_mbps > 0
    assert np.all(r.trace["layers"][r.trace["tx"] > 0] <= 2)
    with pytest.raises(ValueError):                     # the channel is too short
        A.run_adaptive(car, ch, 20.0, 60, csi=csi)
    with pytest.raises(ValueError):
        A.run_adaptive(car, ch, 20.0, 10, csi=csi, csi_period=7)


def test_run_harq_counts_errors_after_each_transmission():
    from propagon.link import conformance as V
    car = L.Carrier(scs_khz=30, n_rb=12)
    pd = L.SharedChannel(link="downlink", start_symbol=2, n_symbols=12)
    r = V.run_harq(car, pd, 6, 0.85, [8.0], channel="TDLC300-100", n_rx=2, n_tb=8, rng=1,
                   estimator="perfect")
    b = r.bler_after[0]
    assert b.shape == (4,) and np.all(np.diff(b) <= 0) and b[-1] == r.residual_bler[0]
