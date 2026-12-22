"""Propagon Link module 2: channel coding (TS 38.212) and MCS/TBS (TS 38.214)."""
import math
from fractions import Fraction

import numpy as np
import pytest

from propagon.link import (
    CRC_POLYNOMIALS,
    Carrier,
    bi_awgn_capacity,
    bler_normal_approx,
    crc_attach,
    crc_check,
    crc_parity,
    dci_decode,
    dci_encode,
    ldpc_decode,
    ldpc_encode,
    ldpc_k0,
    ldpc_rate_match,
    ldpc_rate_recover,
    ldpc_segmentation,
    lifting_sizes,
    mcs,
    mcs_table,
    parity_check_matrix,
    polar_code,
    polar_decode,
    polar_encode,
    polar_rate_match,
    polar_rate_recover,
    run_coded,
    sch_decode,
    sch_encode,
    sch_layout,
    small_block_pattern,
    tbs_lbrm,
    transport_block_size,
    uci_decode,
    uci_encode,
    uci_layout,
)
from propagon.link.control import X, Y
from propagon.link.ldpc import _graph
from propagon.link.polar import _SCL
from propagon.link.tables import coding_tables, mcs_tables


def _bpsk_llr(bits, snr_db, rng):
    snr = 10 ** (snr_db / 10)
    y = 1 - 2.0 * bits + rng.normal(0, np.sqrt(1 / (2 * snr)), bits.shape)
    return 4 * snr * y


# --- CRC -------------------------------------------------------------------------------------
def _bits_of(data: bytes):
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(np.int8)


def _value(p):
    return int("".join(map(str, p)), 2)


def test_crc_catalogue_check_values():
    m = _bits_of(b"123456789")
    assert _value(crc_parity(m, "16")) == 0x31C3        # CRC-16/XMODEM (same generator, zero init)
    assert _value(crc_parity(m, "24A")) == 0xCDE703     # CRC-24/LTE-A
    assert _value(crc_parity(m, "24B")) == 0x23EF52     # CRC-24/LTE-B


def _crc_reference(a, poly):
    exps = CRC_POLYNOMIALS[poly]
    L = exps[0]
    g = np.zeros(L + 1, np.int8)
    g[[L - e for e in exps]] = 1
    r = np.concatenate([a, np.zeros(L, np.int8)])
    for i in range(len(a)):
        if r[i]:
            r[i:i + L + 1] ^= g
    return r[-L:]


@pytest.mark.parametrize("poly", list(CRC_POLYNOMIALS))
def test_crc_matches_long_division(poly):
    rng = np.random.default_rng(1)
    for A in (1, 7, 24, 333, 4095, 4096, 4097, 9001):
        a = rng.integers(0, 2, (2, A)).astype(np.int8)
        p = crc_parity(a, poly)
        for k in range(2):
            assert np.array_equal(p[k], _crc_reference(a[k], poly))
        b = crc_attach(a, poly)
        assert crc_check(b, poly).all()
        b[1, A // 2] ^= 1
        assert not crc_check(b, poly)[1]


# --- LDPC ------------------------------------------------------------------------------------
def test_base_graph_tables():
    t = coding_tables()
    assert len(t["bg1"]) == 316 and len(t["bg2"]) == 197
    assert max(e[0] for e in t["bg1"]) == 45 and max(e[1] for e in t["bg1"]) == 67
    assert max(e[0] for e in t["bg2"]) == 41 and max(e[1] for e in t["bg2"]) == 51
    zs = sorted(lifting_sizes())
    assert len(zs) == 51 and zs[0] == 2 and zs[-1] == 384


@pytest.mark.parametrize("bg", [1, 2])
def test_ldpc_encoder_all_lifting_sizes(bg):
    rng = np.random.default_rng(bg)
    for Z in sorted(lifting_sizes()):
        g = _graph(bg, Z)
        c = rng.integers(0, 2, (2, g.K)).astype(np.int8)
        x = g.encode(c)
        assert not g.syndrome(x).any(), Z
        assert np.array_equal(x[:, :g.K], c)
        d = ldpc_encode(c, bg, Z)
        assert d.shape == (2, (66 if bg == 1 else 50) * Z)
        assert np.array_equal(d, x[:, 2 * Z:])
        if Z <= 12:
            H = parity_check_matrix(bg, Z).astype(np.int64)
            assert not ((H @ x.T.astype(np.int64)) % 2).any()


def test_ldpc_segmentation_rules():
    s = ldpc_segmentation(8448, 1)
    assert (s["C"], s["L"], s["Z"], s["K"], s["n_filler"]) == (1, 0, 384, 8448, 0)
    s = ldpc_segmentation(8448 + 24 * 7, 1)      # just above K_cb: two blocks with CRC24B
    assert s["C"] == 2 and s["L"] == 24 and s["Kp"] == (8448 + 168 + 48) // 2
    s = ldpc_segmentation(200, 2)                  # K_b = 8 for 192 < B <= 560
    assert s["Kb"] == 8 and s["Z"] == 26 and s["K"] == 260
    s = ldpc_segmentation(100, 2)                  # K_b = 6
    assert s["Kb"] == 6 and s["Z"] == 18


def test_tbs_values_segment_cleanly():
    count = 0
    for table in ("qam64", "qam256", "qam64LowSE", "qam1024"):
        for i, qm, r, _ in mcs_table(table):
            for n_prb in (1, 3, 24, 51, 106, 273):
                for nl in (1, 2, 4):
                    A = transport_block_size(qm, mcs(i, table)[1], n_prb, n_symb=12, n_dmrs_prb=12, n_layers=nl)
                    lay = sch_layout(A, r, 12 * 12 * n_prb * qm * nl - 0, qm, nl)
                    assert lay.C >= 1
                    count += 1
    assert count > 500


def test_ldpc_k0_and_rate_matching():
    Z = 64
    for bg, ks in ((1, (0, 17, 33, 56)), (2, (0, 13, 25, 43))):
        N = (66 if bg == 1 else 50) * Z
        assert [ldpc_k0(rv, bg, N, Z) for rv in range(4)] == [k * Z for k in ks]
    rng = np.random.default_rng(2)
    bg, Z, nf = 2, 64, 40
    K = 10 * Z
    c = rng.integers(0, 2, (3, K)).astype(np.int8)
    c[:, K - nf:] = 0
    d = ldpc_encode(c, bg, Z)
    for rv, E, Qm in ((0, 1200, 2), (2, 4000, 4), (3, 600, 6), (1, 9000, 2)):
        f = ldpc_rate_match(d, E, rv, Qm, bg, Z, nf, ncb=2000)
        assert f.shape == (3, E)
        llr = 1.0 - 2.0 * f                      # +-1 per transmitted bit
        rec = ldpc_rate_recover(llr, rv, Qm, bg, Z, nf, ncb=2000)
        # every recovered LLR has the sign of its coded bit, magnitude = number of copies
        sent = (rec != 0)
        sent[:, K - nf - 2 * Z:K - 2 * Z] = False
        assert np.all(np.sign(rec[sent]) == (1 - 2 * d)[sent])
        assert not np.any(rec[:, 2000:])         # nothing beyond the limited buffer
        assert abs(np.abs(rec[sent]).sum() - 3 * E) < 1e-9


@pytest.mark.parametrize("algorithm", ["bp", "nms", "oms"])
def test_ldpc_decoding(algorithm):
    rng = np.random.default_rng(3)
    s = ldpc_segmentation(1000, 2)
    Z, K, nf = s["Z"], s["K"], s["n_filler"]
    c = rng.integers(0, 2, (40, K)).astype(np.int8)
    c[:, K - nf:] = 0
    d = ldpc_encode(c, 2, Z)
    f = ldpc_rate_match(d, 2000, 0, 2, 2, Z, nf)
    llr = ldpc_rate_recover(_bpsk_llr(f, 0.5, rng), 0, 2, 2, Z, nf)   # Eb/N0 3.5 dB at rate 1/2
    res = ldpc_decode(llr, 2, Z, nf, algorithm=algorithm)
    assert np.array_equal(res.bits, c) and res.converged.all()
    assert res.iterations.max() < 15


@pytest.mark.parametrize("schedule", ["layered", "flooding"])
def test_decoder_matches_per_check_reference(schedule):
    rng = np.random.default_rng(4)
    bg, Z = 2, 4
    g = _graph(bg, Z)
    H = parity_check_matrix(bg, Z)
    d = ldpc_encode(rng.integers(0, 2, (1, g.K)).astype(np.int8), bg, Z)
    llr = _bpsk_llr(d, -2.0, rng)
    for alg in ("bp", "ms"):
        res = ldpc_decode(llr, bg, Z, max_iter=2, algorithm=alg, early_stop=False, schedule=schedule)
        L = np.zeros(g.cols * Z)
        L[2 * Z:] = llr[0]
        msg = {}
        for _ in range(2):
            total = np.r_[np.zeros(2 * Z), llr[0]]                  # flooding: the channel and all new messages
            for i in range(g.rows):
                new = L.copy()
                for ck in range(i * Z, (i + 1) * Z):
                    vs = np.flatnonzero(H[ck])
                    Q = np.array([L[v] - msg.get((ck, v), 0.0) for v in vs])
                    for k, v in enumerate(vs):
                        o = np.delete(Q, k)
                        if alg == "ms":
                            r = np.prod(np.where(o < 0, -1.0, 1.0)) * np.abs(o).min()
                        else:
                            r = 2 * np.arctanh(np.clip(np.prod(np.tanh(o / 2)), -1 + 1e-16, 1 - 1e-16))
                        msg[(ck, v)] = r
                        new[v] = Q[k] + r
                        total[v] += r
                if schedule == "layered":
                    L = new
            if schedule == "flooding":
                L = total
        np.testing.assert_allclose(res.llr[0], L[:g.K], rtol=1e-4, atol=1e-3)


def test_ldpc_bler_close_to_normal_approximation():
    """BG2, k = 640, n = 1056 (DL-SCH, rv 0): within 1.3 dB of the normal approximation and not
    better than it."""
    rng = np.random.default_rng(5)
    A, R, G = 640, Fraction(602, 1024), 1056
    snr = np.linspace(-3, 2, 101)
    na = bler_normal_approx(A, G, snr)
    s_half = snr[np.argmin(np.abs(na - 0.5))]
    s_low = snr[np.argmin(np.abs(na - 1e-3))]
    tb = rng.integers(0, 2, (120, A)).astype(np.int8)
    f = sch_encode(tb, R, G, 2)
    worse = sch_decode(_bpsk_llr(f, s_half - 0.2, rng), A, R, 2)
    good = sch_decode(_bpsk_llr(f, s_low + 1.3, rng), A, R, 2)
    assert 1 - worse.tb_ok.mean() > 0.5
    assert 1 - good.tb_ok.mean() < 0.05


# --- polar -----------------------------------------------------------------------------------
def test_polar_construction():
    code = polar_code(56, 864, n_max=9, i_il=True)     # DCI with 32 payload bits at AL 8
    assert code.N == 512 and code.rate_matching == "repetition"
    assert (~code.frozen).sum() == 56
    seq = np.array(coding_tables()["polar_sequence"])
    rel = {q: r for r, q in enumerate(seq[seq < 512])}
    # the information set is the K most reliable indices
    assert min(rel[q] for q in code.info) > max(rel[q] for q in np.flatnonzero(code.frozen))
    # UCI with PC bits: 3 PC bits, one at a minimum row-weight index when E - K + 3 > 192
    code = polar_code(20, 300, n_max=10, n_pc=3, n_pc_wm=1, i_bil=True)
    info_rel = sorted(code.info, key=lambda q: rel_n(q, code.N))
    assert set(info_rel[:2]) <= set(code.pc)
    tilde = info_rel[3:]
    wm = (set(code.pc) - set(info_rel[:2])).pop()
    w = [int(q).bit_count() for q in tilde]
    cands = [q for q in tilde if int(q).bit_count() == min(w)]
    assert wm == max(cands, key=lambda q: rel_n(q, code.N))
    # length rules: E <= 9/8 2^(ceil(log2 E) - 1) and K/E < 9/16 halve N
    assert polar_code(30, 140, n_max=10).N == 128
    assert polar_code(30, 150, n_max=10).N == 256


def rel_n(q, N):
    seq = np.array(coding_tables()["polar_sequence"])
    return int(np.flatnonzero(seq[seq < N] == q)[0])


def test_polar_shortening_and_puncturing():
    rng = np.random.default_rng(6)
    short = polar_code(200, 300, n_max=10, i_bil=True)
    assert short.rate_matching == "shortening"
    d = polar_encode(rng.integers(0, 2, (20, 200)).astype(np.int8), short)
    assert not d[:, short.known].any()                 # shortened coded bits are always 0
    punct = polar_code(40, 400, n_max=9, i_il=True)
    assert punct.rate_matching == "puncturing" and punct.N == 512
    assert len(set(punct.output.tolist())) == 400


class _BitByBit(_SCL):
    def node(self, a, lo, size):
        if size > 1:
            h = size // 2
            a1, a2 = a[..., :h], a[..., h:]
            bl, pl = self.node(self.f(a1, a2), lo, h)
            if pl is not None:
                a1, a2 = self.take(a1, pl), self.take(a2, pl)
            br, pr = self.node(self.g(a1, a2, bl), lo + h, h)
            if pr is not None:
                bl = self.take(bl, pr)
            perm = pl if pr is None else (pr if pl is None else np.take_along_axis(pl, pr, axis=1))
            return np.concatenate([bl ^ br, br], axis=-1), perm
        return super().node(a, lo, size)


@pytest.mark.parametrize("exact", [False, True])
def test_scl_frozen_subtree_shortcut_is_exact(exact):
    rng = np.random.default_rng(7)
    for code in (polar_code(40, 100, n_max=9, i_il=True), polar_code(20, 100, n_max=10, n_pc=3, n_pc_wm=1)):
        f = polar_rate_match(polar_encode(rng.integers(0, 2, (60, code.K)).astype(np.int8), code), code)
        lr = polar_rate_recover(_bpsk_llr(f, 1.0, rng), code)
        x1, pm1 = _SCL(code, 8, exact).run(lr)
        x2, pm2 = _BitByBit(code, 8, exact).run(lr)
        o1, o2 = np.argsort(pm1, 1, kind="stable"), np.argsort(pm2, 1, kind="stable")
        assert np.array_equal(np.take_along_axis(x1, o1[:, :, None], 1), np.take_along_axis(x2, o2[:, :, None], 1))
        fin = np.isfinite(pm1)
        np.testing.assert_allclose(np.sort(pm1, 1)[fin], np.sort(pm2, 1)[fin], rtol=1e-9, atol=1e-9)


def test_polar_noiseless_round_trip():
    rng = np.random.default_rng(8)
    for K, E, kw in ((64, 128, {"n_max": 9, "i_il": True}), (100, 300, {"n_max": 9, "i_il": True}),
                     (20, 100, {"n_max": 10, "n_pc": 3, "i_bil": True}), (200, 260, {"n_max": 10, "i_bil": True})):
        code = polar_code(K, E, **kw)
        c = rng.integers(0, 2, (10, K)).astype(np.int8)
        llr = 10.0 * (1 - 2.0 * polar_rate_match(polar_encode(c, code), code))
        cands, _ = polar_decode(polar_rate_recover(llr, code), code, list_size=4)
        assert np.array_equal(cands[:, 0], c)


def _ga_phi(x):
    """Chung's approximation of phi(x) = 1 - E[tanh(u/2)], u ~ N(x, 2x)."""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    a = (x > 0) & (x < 10)
    out[a] = np.exp(-0.4527 * x[a] ** 0.86 + 0.0218)
    b = x >= 10
    out[b] = np.sqrt(np.pi / x[b]) * np.exp(-x[b] / 4) * (1 - 10 / (7 * x[b]))
    return out


def _ga_sc_bler(code, snr_db):
    """SC block error rate by density evolution with the Gaussian approximation (independent of
    the decoder): LLR means through the f / g recursion, then 1 - prod(1 - Q(sqrt(m / 2)))."""
    grid = np.logspace(-6, 3.5, 20000)
    pg = _ga_phi(grid)
    m = 4 * 10 ** (snr_db / 10) * np.bincount(code.output, minlength=code.N).astype(float)
    m[code.known] = 1e4                                   # shortened: known bits

    def rec(m):
        if m.size == 1:
            return m
        a, b = m[:m.size // 2], m[m.size // 2:]
        y = np.clip(1 - (1 - _ga_phi(a)) * (1 - _ga_phi(b)), pg[-1], 1.0)
        return np.concatenate([rec(np.interp(-y, -pg, grid)), rec(a + b)])

    mu = rec(m)[code.info]
    pe = np.array([0.5 * math.erfc(math.sqrt(v / 2) / math.sqrt(2)) for v in mu])
    return 1 - np.prod(1 - pe)


@pytest.mark.parametrize("K,E,mode", [(64, 432, "puncturing"), (84, 108, "shortening"), (51, 134, "repetition")])
def test_sc_decoding_matches_density_evolution(K, E, mode):
    """List size 1 is SC decoding; its BLER follows the Gaussian-approximation analysis."""
    rng = np.random.default_rng(23)
    code = polar_code(K, E, n_max=9)
    assert code.rate_matching == mode
    lo, hi = -12.0, 8.0                                  # bisection for GA BLER = 0.3
    for _ in range(14):
        s = 0.5 * (lo + hi)
        lo, hi = (s, hi) if _ga_sc_bler(code, s) > 0.3 else (lo, s)
    c = rng.integers(0, 2, (800, K)).astype(np.int8)
    f = polar_rate_match(polar_encode(c, code), code)
    cands, _ = polar_decode(polar_rate_recover(_bpsk_llr(f, s, rng), code), code, list_size=1)
    sim = np.mean(np.any(cands[:, 0] != c, axis=1))
    assert abs(sim - 0.3) < 0.12, (sim, s)


# --- DCI and UCI -----------------------------------------------------------------------------
def test_dci_round_trip_and_rnti():
    rng = np.random.default_rng(9)
    for A, E in ((5, 108), (39, 108), (60, 432)):
        a = rng.integers(0, 2, (50, A)).astype(np.int8)
        f = dci_encode(a, E, rnti=0x4601)
        bits, ok = dci_decode(_bpsk_llr(f, 3.0, rng), A, rnti=0x4601)
        assert ok.all() and np.array_equal(bits, a)
        _, ok_other = dci_decode(_bpsk_llr(f, 30.0, rng), A, rnti=0x4602)
        assert not ok_other.any()
    # the 24 leading ones: an all-zero payload does not have an all-zero CRC
    f = dci_encode(np.zeros(20, np.int8), 108, rnti=0)
    assert f.any()


def test_dci_bler_close_to_normal_approximation():
    rng = np.random.default_rng(10)
    A, E = 40, 216                      # K = 64 with CRC, CA-SCL with 8 paths
    snr = np.linspace(-12, 4, 321)
    na = bler_normal_approx(A, E, snr)
    s_low = snr[np.argmin(np.abs(na - 1e-3))]
    s_half = snr[np.argmin(np.abs(na - 0.5))]
    a = rng.integers(0, 2, (200, A)).astype(np.int8)
    f = dci_encode(a, E, rnti=17)
    bits, ok = dci_decode(_bpsk_llr(f, s_low + 1.5, rng), A, rnti=17)
    assert np.mean(~ok | np.any(bits != a, 1)) < 0.05
    bits, ok = dci_decode(_bpsk_llr(f, s_half - 0.3, rng), A, rnti=17)
    assert np.mean(~ok | np.any(bits != a, 1)) > 0.4


def test_small_block_patterns_match_tables():
    p, cb = small_block_pattern(1, 1)
    assert p.tolist() == [0]
    p, _ = small_block_pattern(1, 6)
    assert p.tolist() == [0, Y, X, X, X, X]
    p, cb = small_block_pattern(2, 2)
    assert p.tolist() == [0, 1, 2, 0, 1, 2]
    assert np.array_equal(cb[:, 2], cb[:, 0] ^ cb[:, 1])
    p, _ = small_block_pattern(2, 4)
    assert p.tolist() == [0, 1, X, X, 2, 0, X, X, 1, 2, X, X]
    for A in range(3, 12):
        _, cb = small_block_pattern(A, 2)
        assert len({bytes(r) for r in cb}) == 2 ** A
    _, cb = small_block_pattern(6, 2)            # first six basis sequences: first-order RM(1, 5)
    assert cb[1:].sum(axis=1).min() == 16


def test_uci_round_trips():
    rng = np.random.default_rng(11)
    for A, E, Qm in ((1, 8, 2), (2, 12, 4), (2, 6, 1), (7, 40, 2), (11, 64, 2), (12, 64, 2), (19, 100, 2),
                     (20, 161, 2), (400, 1201, 2), (1013, 3000, 2)):
        a = rng.integers(0, 2, (20, A)).astype(np.int8)
        f = uci_encode(a, E, Qm)
        assert f.shape == (20, E) and set(np.unique(f)) <= {0, 1}
        bits, ok = uci_decode(_bpsk_llr(f, 15.0, rng), A, Qm)
        assert ok.all() and np.array_equal(bits, a), (A, E)
    lay = uci_layout(400, 1201)
    assert lay["C"] == 2 and lay["E_r"] == 600 and lay["crc"] == "11"
    f = uci_encode(rng.integers(0, 2, (3, 400)).astype(np.int8), 1201)
    assert not f[:, -1].any()                      # the odd bit left over is 0 (6.3.1.5)
    lay = uci_layout(18, 300)
    assert lay["code"].n_pc == 3 and lay["code"].n_pc_wm == 1


# --- MCS, TBS and the shared channel ---------------------------------------------------------
def test_mcs_and_tbs():
    assert mcs(0, "qam64") == (2, Fraction(120, 1024))
    assert mcs(20, "qam256") == (8, Fraction(1365, 2048))         # 682.5 / 1024
    assert mcs(26, "qam1024") == (10, Fraction(948, 1024))
    assert mcs(0, "qam64", transform_precoding=True, q=1) == (1, Fraction(240, 1024))
    with pytest.raises(ValueError):
        mcs(29, "qam64")
    # largest TBS of NR: 4 layers, 273 PRBs, 256QAM at 948/1024
    assert transport_block_size(8, Fraction(948, 1024), n_re=156 * 273, n_layers=4) == 1277992
    assert tbs_lbrm(273, 4, 8) == 1277992
    assert transport_block_size(2, Fraction(120, 1024), 1) == 24
    # N_info <= 3824: the result is in Table 5.1.3.2-1
    tbs = transport_block_size(4, Fraction(378, 1024), 10)
    assert tbs in mcs_tables()["tbs"] and tbs % 8 == 0


def test_sch_chain_with_lbrm_and_harq():
    rng = np.random.default_rng(12)
    qm, R = mcs(15, "qam64")
    A = transport_block_size(qm, R, 100, n_layers=2)
    G = 100 * 132 * qm * 2
    lay = sch_layout(A, R, G, qm, 2, tbs_lbrm(273))
    assert lay.C == 8 and lay.bg == 1 and lay.G == G
    tb = rng.integers(0, 2, (2, A)).astype(np.int8)
    f = sch_encode(tb, R, G, qm, 2, tbs_lbrm=tbs_lbrm(273))
    res = sch_decode(_bpsk_llr(f, 3.0, rng), A, R, qm, 2, tbs_lbrm=tbs_lbrm(273))
    assert res.tb_ok.all() and np.array_equal(res.bits, tb)
    # HARQ: rv 0 alone fails at -3 dB, rv 0 + rv 2 decodes; rv 2 alone is never counted as a pass
    A, R, G = 640, Fraction(602, 1024), 1056
    tb = rng.integers(0, 2, (60, A)).astype(np.int8)
    r0 = sch_decode(_bpsk_llr(sch_encode(tb, R, G, 2, rv=0), -3.0, rng), A, R, 2, rv=0)
    r2 = sch_decode(_bpsk_llr(sch_encode(tb, R, G, 2, rv=2), -3.0, rng), A, R, 2, rv=2, buffer=r0.buffer)
    alone = sch_decode(_bpsk_llr(sch_encode(tb, R, G, 2, rv=2), 10.0, rng), A, R, 2, rv=2)
    assert r0.tb_ok.mean() < 0.2 and r2.tb_ok.mean() > 0.9
    assert np.array_equal(r2.bits[r2.tb_ok], tb[r2.tb_ok])
    assert not alone.tb_ok.any()


def test_sch_erasure_rule_and_high_snr():
    # an all-zero block sent as rv 2 alone decodes to zeros that pass the CRC, but bits no
    # channel information reaches are guesses: the block fails
    rng = np.random.default_rng(3)
    A, R, G = 640, Fraction(602, 1024), 1056
    zero = sch_decode(_bpsk_llr(sch_encode(np.zeros((4, A), np.int8), R, G, 2, rv=2), 10.0, rng), A, R, 2, rv=2)
    assert not zero.tb_ok.any() and not zero.bits.any()
    # at very high SNR, saturated check messages can cancel to an exact zero on a punctured
    # bit of a decoded block; it is still observed (6 of these 280 code blocks once failed)
    qm, R = mcs(28, "qam64")
    A, G = 57376, 59202
    tb = np.random.default_rng(5).integers(0, 2, (40, A)).astype(np.int8)
    res = sch_decode((1 - 2.0 * sch_encode(tb, R, G, qm)) * 1000, A, R, qm)
    assert res.tb_ok.all() and np.array_equal(res.bits, tb)


def test_capacity_and_normal_approximation():
    assert abs(float(bi_awgn_capacity(0.0)) - 0.7215) < 1e-3
    assert abs(float(bi_awgn_capacity(-3.0)) - 0.4867) < 1e-3
    p = bler_normal_approx(500, 1000, np.array([-4.0, -2.0, -1.0, 0.0]))
    assert np.all(np.diff(p) < 0) and p[0] > 0.9 and p[-1] < 1e-3


def test_run_coded_awgn():
    car = Carrier(bandwidth_mhz=5, scs_khz=15)
    r = run_coded(car, 4, "qam64", snr_db=[-8.0, 6.0], n_blocks=2, rng=1)
    assert r.bler[0] == 1.0 and r.bler[1] == 0.0 and r.ber[1] == 0.0
    assert r.qm == 2 and r.code_blocks >= 1
    assert abs(r.throughput_mbps[1] - r.tbs / 1e-3 / 1e6) < 1e-9


def test_ldpc_decode_splits_large_batches_exactly(monkeypatch):
    import propagon.link.ldpc as ldpc_mod
    rng = np.random.default_rng(24)
    s = ldpc_segmentation(500, 2)
    Z, K, nf = s["Z"], s["K"], s["n_filler"]
    c = rng.integers(0, 2, (12, K)).astype(np.int8)
    c[:, K - nf:] = 0
    f = ldpc_rate_match(ldpc_encode(c, 2, Z), 1000, 0, 2, 2, Z, nf)
    llr = ldpc_rate_recover(_bpsk_llr(f, -1.0, rng), 0, 2, 2, Z, nf).reshape(3, 4, -1)
    whole = ldpc_decode(llr, 2, Z, nf)
    monkeypatch.setattr(ldpc_mod, "MAX_BATCH_MESSAGES", 1)        # one block per batch
    split = ldpc_decode(llr, 2, Z, nf)
    assert split.bits.shape == (3, 4, K) and split.iterations.shape == (3, 4)
    for a, b in zip(whole, split, strict=True):
        assert np.array_equal(a, b)


def test_run_coded_target_errors_and_batches():
    car = Carrier(bandwidth_mhz=5, scs_khz=15)
    r = run_coded(car, 2, "qam64", snr_db=[-12.0, 10.0], n_blocks=6, rng=2, target_errors=2, batch=2)
    assert r.blocks.tolist() == [2, 6] and r.bler.tolist() == [1.0, 0.0]
    one = run_coded(car, 2, "qam64", snr_db=[10.0], n_blocks=5, rng=3, batch=1)
    assert one.blocks.tolist() == [5] and one.bler[0] == 0.0
    assert r.as_dict()["blocks"] == [2, 6]


def test_run_coded_common_random_numbers():
    # slot n has its own streams: batch size, target_errors and the other SNR points change nothing
    car = Carrier(bandwidth_mhz=5, scs_khz=15)
    snr = [-2.0, 0.0, 2.0, 4.0]
    a = run_coded(car, 9, "qam64", snr_db=snr, n_blocks=6, rng=4, batch=1)
    b = run_coded(car, 9, "qam64", snr_db=snr, n_blocks=6, rng=4, batch=4)
    assert np.array_equal(a.bler, b.bler) and np.array_equal(a.raw_ber, b.raw_ber)
    one = run_coded(car, 9, "qam64", snr_db=[snr[2]], n_blocks=6, rng=4)
    assert one.raw_ber[0] == a.raw_ber[2] and one.bler[0] == a.bler[2]
    t = run_coded(car, 9, "qam64", snr_db=snr, n_blocks=6, rng=4, target_errors=1)
    assert t.blocks.tolist() == [1, 1, 2, 6] and t.bler.tolist() == a.bler.tolist()
    assert t.raw_ber[-1] == a.raw_ber[-1]                   # the SNR that never stopped: same slots
    # the same noise draw scaled to each SNR: hard decisions in AWGN only improve with SNR
    assert np.all(np.diff(a.raw_ber) <= 0)


def test_normal_approximation_at_very_low_snr():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = bler_normal_approx(40, 432, np.array([-60.0, -30.0]))
    assert np.all(p == 1.0)
