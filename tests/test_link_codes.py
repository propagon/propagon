"""Link 3.2 codes: convolutional, turbo, linear/OSD, BP for any H, polar BP, EXIT, interleavers."""
import numpy as np
import pytest

from propagon.link import bp, conv
from propagon.link import exitchart as ex
from propagon.link import interleaving as il
from propagon.link import linear as ln
from propagon.link import polar as pl
from propagon.link import turbo as tb
from propagon.link.crc import crc_attach


def _llr(c, ebno_db, rate, rng):
    sig2 = 1.0 / (2.0 * rate * 10 ** (ebno_db / 10.0))
    return 2.0 * ((1.0 - 2.0 * c) + rng.normal(0.0, np.sqrt(sig2), c.shape)) / sig2


# ---------------------------------------------------------------------------- interleavers
def test_interleavers_invert():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 100))
    for I in (il.random_interleaver(100, 3), il.row_column_interleaver(100, 7), il.qpp_interleaver(104)):
        assert sorted(I.perm.tolist()) == list(range(100 if I.n == 100 else 104))
    for I in (il.random_interleaver(100, 3), il.row_column_interleaver(100, 7)):
        assert np.array_equal(I.deinterleave(I.interleave(x)), x)
    P = il.random_permutations(100, 3, 1)
    assert np.array_equal(il.deinterleave_batch(il.interleave_batch(x, P), P), x)


def test_qpp_table_all_sizes_are_permutations():
    sizes = il.lte_turbo_block_sizes()
    assert sizes.size == 188 and sizes[0] == 40 and sizes[-1] == 6144
    for K in sizes:
        assert np.unique(il.qpp_interleaver(K).perm).size == K
    assert il.qpp_parameters(6144) == (263, 480)
    with pytest.raises(ValueError):
        il.qpp_parameters(41)


# ---------------------------------------------------------------------------- convolutional
CODES = [(conv.conv_code(0.5, 3), "none"), (conv.conv_code(0.5, 7), "zero"), (conv.conv_code(1 / 3, 5), "zero"),
         (conv.lte_conv_code(), "tail-biting"), (conv.conv_code(rsc=True, constraint_length=4), "zero")]


@pytest.mark.parametrize("code,term", CODES)
def test_conv_noiseless_roundtrip(code, term):
    rng = np.random.default_rng(1)
    u = rng.integers(0, 2, (6, 64))
    c = conv.conv_encode(u, code, term)
    tail = code.K - 1 if term == "zero" else 0
    assert c.shape == (6, code.n * (64 + tail))
    L = 6.0 * (1.0 - 2.0 * c)
    assert np.array_equal(conv.viterbi_decode(L, code, term), u)
    assert np.array_equal(conv.bcjr_decode(L, code, term, hard_out=True), u)
    assert np.array_equal(conv.viterbi_decode(L, code, term, soft=False), u)


def test_conv_known_codeword_and_linearity():
    code = conv.conv_code(gen=("7", "5"))
    # (7,5): u = 1 0 1 1 -> 11 10 00 01 (textbook example)
    assert conv.conv_encode([1, 0, 1, 1], code).tolist() == [1, 1, 1, 0, 0, 0, 0, 1]
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 2, (2, 40))
    for c in (conv.lte_conv_code(), conv.conv_code(0.5, 7)):
        ea, eb = conv.conv_encode(a, c, "tail-biting"), conv.conv_encode(b, c, "tail-biting")
        assert np.array_equal(ea ^ eb, conv.conv_encode(a ^ b, c, "tail-biting"))


def test_tail_biting_starts_and_ends_in_same_state():
    code = conv.lte_conv_code()
    u = np.random.default_rng(3).integers(0, 2, 40)
    c = conv.conv_encode(u, code, "tail-biting").reshape(-1, 3)
    # brute force: run the trellis from the state the last 6 bits leave
    s = int("".join(str(b) for b in u[-1:-7:-1]), 2)
    out = []
    for b in u:
        out.append(code.output[s, b])
        s = code.next_state[s, b]
    assert np.array_equal(np.array(out), c)


def test_bcjr_maxlog_equals_viterbi_and_map_is_close():
    rng = np.random.default_rng(4)
    code = conv.conv_code(0.5, 5)
    u = rng.integers(0, 2, (100, 200))
    L = _llr(conv.conv_encode(u, code, "zero"), 2.0, 0.5, rng)
    v = conv.viterbi_decode(L, code, "zero")
    m = conv.bcjr_decode(L, code, "zero", algorithm="maxlog", hard_out=True)
    assert (v != m).mean() < 1e-3
    exact = conv.bcjr_decode(L, code, "zero")
    assert abs(((exact < 0) != u).mean() - (v != u).mean()) < 1e-3


def test_bcjr_prior_is_used():
    code = conv.conv_code(rsc=True, constraint_length=4)
    L = np.zeros((1, 60))
    out = conv.bcjr_decode(L, code, prior=np.full((1, 30), 3.0))
    assert np.allclose(out, 3.0, atol=1e-9)


# ---------------------------------------------------------------------------- turbo
def test_turbo_known_structure_and_roundtrip():
    rng = np.random.default_rng(5)
    for code in (tb.turbo_code(40), tb.turbo_code(1056), tb.turbo_code(500, interleaver="random", constraint_length=3),
                 tb.turbo_code(512, rate=0.5)):
        u = rng.integers(0, 2, (4, code.k))
        c = tb.turbo_encode(u, code)
        assert c.shape == (4, code.n)
        body = c[:, :3 * code.k].reshape(4, code.k, 3) if not code.rate_half else None
        if body is not None:
            assert np.array_equal(body[:, :, 0], u)
        assert np.array_equal(tb.turbo_decode(6.0 * (1 - 2.0 * c), code, 2), u)


def test_turbo_waterfall_and_maxlog():
    rng = np.random.default_rng(6)
    code = tb.turbo_code(1024)
    u = rng.integers(0, 2, (24, 1024))
    L = _llr(tb.turbo_encode(u, code), 1.0, code.rate, rng)
    assert (tb.turbo_decode(L, code, 6) != u).mean() < 1e-4
    assert (tb.turbo_decode(L, code, 6, algorithm="maxlog", ext_scale=0.7) != u).mean() < 1e-3
    L0 = _llr(tb.turbo_encode(u, code), -1.0, code.rate, rng)
    assert (tb.turbo_decode(L0, code, 6) != u).mean() > 0.05


def test_turbo_crc_early_stop():
    rng = np.random.default_rng(7)
    code = tb.turbo_code(1024)
    u = crc_attach(rng.integers(0, 2, (8, 1000)), "24A")
    L = _llr(tb.turbo_encode(u, code), 2.0, code.rate, rng)
    out, it = tb.turbo_decode(L, code, 8, crc="24A", return_iterations=True)
    assert np.array_equal(out, u) and it.max() < 8


def test_lte_rate_matching_roundtrip():
    rng = np.random.default_rng(8)
    code = tb.turbo_code(1024)
    u = rng.integers(0, 2, (3, 1024))
    c = tb.turbo_encode(u, code)
    d = tb.turbo_streams(c, code)
    assert np.array_equal(tb.turbo_codeword(d), c)
    D = code.k + 4
    for E, rv in ((2000, 0), (3 * D, 0), (5000, 2), (4000, 1)):
        e = tb.turbo_rate_match(d, E, rv)
        assert e.shape == (3, E)
        back = tb.turbo_rate_recover(6.0 * (1 - 2.0 * e), D, rv)
        cw = tb.turbo_codeword(back)
        if E >= 3 * D:          # everything sent at least once
            assert np.array_equal((cw < 0).astype(int), c)
        assert np.array_equal(tb.turbo_decode(cw, code, 4), u)
    # rv 0 starts at column 2 of the first row of the systematic sub-block (k0 = 2 R)
    full = tb.turbo_rate_match(d, 3 * D, 0)
    assert full.shape == (3, 3 * D)


# ---------------------------------------------------------------------------- linear codes
def test_code_families_have_their_distance():
    for code in (ln.hamming_code(3), ln.hamming_code(4, True), ln.golay_code(), ln.golay_code(True),
                 ln.rm_code(1, 4), ln.spc_code(6), ln.repetition_code(5)):
        U = ((np.arange(1, 1 << code.k)[:, None] >> np.arange(code.k)) & 1)
        assert ln.linear_encode(U, code).sum(1).min() == code.d_min, code.name
        assert ln.verify_gm_pcm(code.G, code.H)
    b = ln.bch_code(6, 3)
    assert (b.n, b.k) == (63, 45) and ln.verify_gm_pcm(b.G, b.H)
    assert (ln.bch_code(7, 4).n, ln.bch_code(7, 4).k) == (127, 99)
    assert ln.bch_code(5, 2, extended=True).n == 32


def test_alist_roundtrip_and_regular_ldpc():
    H = ln.regular_ldpc(96, 3, 6, seed=1)
    assert (H.sum(0) == 3).all() and (H.sum(1) == 6).all()
    assert np.array_equal(ln.load_alist(ln.write_alist(H)), H)


def test_gm_pcm_conversions():
    code = ln.bch_code(5, 2)
    G = ln.pcm_to_gm(code.H)
    assert ln.verify_gm_pcm(G, code.H)
    Hs, perm = ln.make_systematic(code.H, is_pcm=True)
    m = Hs.shape[0]
    assert np.array_equal(Hs[:, -m:], np.eye(m, dtype=np.int8))


def test_osd_reaches_ml():
    rng = np.random.default_rng(9)
    code = ln.golay_code(True)
    u = rng.integers(0, 2, (200, 12))
    L = _llr(ln.linear_encode(u, code), 2.0, 0.5, rng)
    ml = ln.ml_decode(L, code, True)
    assert np.array_equal(ln.osd_decode(L, code, 12, True), ml)
    assert (ln.osd_decode(L, code, 3, True) != ml).any(1).mean() <= 0.01
    assert np.array_equal(ln.osd_decode(6.0 * (1 - 2.0 * ln.linear_encode(u, code)), code, 0), u)


# ---------------------------------------------------------------------------- BP
def test_bp_rules_agree_and_converge():
    rng = np.random.default_rng(10)
    H = ln.regular_ldpc(504, 3, 6, seed=2)
    code = ln.linear_code(H=H)
    c = ln.linear_encode(rng.integers(0, 2, (20, code.k)), code)
    L = _llr(c, 3.0, code.rate, rng)
    a = bp.bp_decode(L, H, 30, rule="bp")
    b = bp.bp_decode(L, H, 30, rule="bp-phi")
    assert np.allclose(a.llr, b.llr, atol=1e-6) and a.converged.all()
    assert np.array_equal(a.bits, c)
    for rule in ("ms", "nms", "oms"):
        assert (bp.bp_decode(L, H, 30, rule=rule).bits != c).mean() < 1e-3


def test_bp_unit_weights_change_nothing_and_exit_tracking():
    rng = np.random.default_rng(11)
    H = ln.bch_code(5, 2).H
    L = _llr(np.zeros((10, 31)), 4.0, 21 / 31, rng)
    a = bp.bp_decode(L, H, 5, early_stop=False)
    w = bp.bp_decode(L, H, 5, weights=np.ones(int(H.sum())), early_stop=False)
    assert np.allclose(a.llr, w.llr)
    t = bp.bp_decode(L, H, 5, track_exit=True)
    assert t.exit_vn.shape == (5,) and t.exit_cn.shape == (5,)
    assert np.all(np.diff(t.exit_vn) > -0.05)


def test_bp_on_nr_ldpc_matrix():
    from propagon.link import ldpc
    rng = np.random.default_rng(12)
    Z = 8
    Hn = ldpc.parity_check_matrix(2, Z)
    K = 10 * Z
    u = rng.integers(0, 2, (4, K))
    d = ldpc.ldpc_encode(u, 2, Z)
    word = np.concatenate([u[:, :2 * Z], d], 1)[:, :Hn.shape[1]]   # punctured 2Z bits back in front
    assert not ((word @ Hn.T) % 2).any()
    L = 6.0 * (1 - 2.0 * word)
    L[:, :2 * Z] = 0.0
    r = bp.bp_decode(L, Hn, 20)
    assert r.converged.all() and np.array_equal(r.bits, word)


# ---------------------------------------------------------------------------- polar BP
def test_polar_bp_matches_sc_quality_and_roundtrip():
    rng = np.random.default_rng(13)
    code = pl.polar_code(100, 256)
    c = rng.integers(0, 2, (100, 100)).astype(np.int8)
    f = pl.polar_rate_match(pl.polar_encode(c, code), code)
    assert np.array_equal(pl.polar_bp_decode(pl.polar_rate_recover(6.0 * (1 - 2.0 * f), code), code), c)
    L = pl.polar_rate_recover(_llr(f, 3.0, code.rate, rng), code)
    bpe = (pl.polar_bp_decode(L, code, 40) != c).any(1).mean()
    sc = (pl.polar_decode(L, code, 1)[0][:, 0] != c).any(1).mean()
    assert bpe <= sc + 0.05


def test_frozen_sets():
    assert (~pl.polar_frozen(64, 128)).sum() == 64
    assert (~pl.rm_frozen(1, 5)).sum() == 6 and (~pl.rm_frozen(2, 6)).sum() == 22
    fr = pl.rm_frozen(1, 4)
    rng = np.random.default_rng(14)
    u = np.zeros((5, 16), np.int8)
    u[:, ~fr] = rng.integers(0, 2, (5, 5))
    x = pl._transform(u)
    assert np.array_equal(pl.polar_bp_decode(6.0 * (1 - 2.0 * x), fr), u[:, ~fr])


# ---------------------------------------------------------------------------- EXIT
def test_j_function_and_priors():
    i = np.array([0.05, 0.3, 0.7, 0.95])
    assert np.allclose(ex.j_fun(ex.j_inv(i)), i, atol=1e-9)
    L = ex.gaussian_prior(np.zeros(200000), 0.5, 1)
    assert abs(ex.llr_to_mi(L) - 0.5) < 0.01


def test_ldpc_exit_threshold_of_36_code():
    H = ln.regular_ldpc(1008, 3, 6, seed=1)
    for ebno, opens in ((0.9, False), (1.3, True)):
        ia, ev, ec = ex.ldpc_exit_curves(H, ebno, n_points=501)
        # the tunnel is open when the VN curve stays above the flipped CN curve
        gap = ev - np.interp(ia, ec, ia)
        assert (gap[1:-1].min() > 0) == opens


def test_bcjr_exit_curve_rises():
    ia, ie = ex.bcjr_exit_curve(conv.conv_code(rsc=True, constraint_length=4), 0.5, k=1000, rng=0)
    assert np.all(np.diff(ie) > -0.02) and ie[-1] > 0.95
