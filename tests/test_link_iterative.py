"""Link 3.3: EP, MMSE-PIC, ML with priors, IDD, pilot interpolation, superimposed pilots."""
import numpy as np
import pytest

from propagon.link import detect, iterative as IT, pilots as P
from propagon.link.modulation import modulate


def _mimo(n=600, R=8, U=4, scheme="16qam", n0=0.1, seed=1):
    rng = np.random.default_rng(seed)
    pts, lab = IT.points(scheme)
    idx = rng.integers(0, len(pts), (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    return y, H, n0, lab[idx], rng


def test_prior_conversions_round_trip():
    rng = np.random.default_rng(0)
    L = rng.normal(0, 3, (50, 4))
    lg = IT.symbol_logits(L, "16qam")
    assert np.allclose(IT.logits_to_llr(lg, "16qam", "exact"), L, atol=1e-9)
    m, v = IT.soft_symbols(np.zeros((1, 16)), "16qam")
    assert abs(m[0]) < 1e-12 and abs(v[0] - 1) < 1e-12


def test_mmse_pic_without_prior_is_lmmse():
    y, H, n0, bits, _ = _mimo()
    assert np.allclose(IT.mmse_pic_detect(y, H, n0, "16qam"), detect(y, H, n0, "16qam", "mmse"), atol=1e-8)


def test_mmse_pic_uses_prior():
    y, H, n0, bits, rng = _mimo(n0=0.2)
    ber = lambda L: np.mean((L < 0) != bits)
    pr = (1 - 2 * bits) * 2.0
    assert ber(IT.mmse_pic_detect(y, H, n0, "16qam", pr)) < ber(IT.mmse_pic_detect(y, H, n0, "16qam"))


def test_ml_detect_matches_detect_and_brute_force_prior():
    y, H, n0, bits, rng = _mimo(n=40, R=3, U=2, scheme="qpsk")
    assert np.allclose(IT.ml_detect(y, H, n0, "qpsk"), detect(y, H, n0, "qpsk", "ml"), atol=1e-10)
    pr = rng.normal(0, 2, bits.shape)
    got = IT.ml_detect(y, H, n0, "qpsk", pr, method="exact") + pr
    pts, lab = IT.points("qpsk")
    for i in range(3):
        num = np.zeros((2, 2))
        den = np.zeros((2, 2))
        for a in range(4):
            for b in range(4):
                x = np.array([pts[a], pts[b]])
                lp = -np.sum(np.abs(y[i] - H[i] @ x) ** 2) / n0
                for u, s in ((0, a), (1, b)):
                    lp += np.sum(np.where(lab[s] == 0, -np.logaddexp(0, -pr[i, u]), -np.logaddexp(0, pr[i, u])))
                for u, s in ((0, a), (1, b)):
                    for k in range(2):
                        (num if lab[s][k] == 0 else den)[u, k] += np.exp(lp)
        assert np.allclose(got[i], np.log(num / den), atol=1e-8)


def test_ep_beats_lmmse():
    y, H, n0, bits, _ = _mimo(n=3000, R=4, U=4, n0=0.05)
    ber = lambda L: np.mean((L < 0) != bits)
    assert ber(IT.ep_detect(y, H, n0, "16qam")) < 0.7 * ber(detect(y, H, n0, "16qam", "mmse"))


def test_ep_rejects_non_grid():
    with pytest.raises(ValueError):
        IT.ep_detect(np.ones((2, 2)), np.ones((2, 2, 1)), 0.1, "bpsk")


def test_ldpc_block_round_trip_and_state():
    code = IT.ldpc_block(200, 432, 2)
    rng = np.random.default_rng(3)
    b = rng.integers(0, 2, (5, 200))
    c = code.encode(b)
    assert c.shape == (5, 432)
    llr = (1 - 2.0 * c) * 4 + rng.normal(0, 2, c.shape)
    _, info, _ = code.decode(llr, 10)
    assert np.all((info < 0) == b)
    # the layered decoder state carries over exactly
    o6, i6, _ = code.decode(llr, 6)
    _, _, st = code.decode(llr, 3)
    o33, i33, _ = code.decode(llr, 3, state=st)
    assert np.allclose(i6, i33, atol=1e-6) and np.allclose(o6, o33, atol=1e-6)


def test_idd_improves_on_lmmse():
    code = IT.ldpc_block(576, 1152, 4)
    U, R = 4, 8
    rng = np.random.default_rng(7)
    bits, x = IT.transmit_blocks(code, "16qam", 24, U, rng)
    H = IT.rayleigh_mimo(24, 288, R, U, rng)
    n0 = 1 / (10 ** (-2.0 / 10) * 4 * 0.5)
    y = np.einsum("bnru,bnu->bnr", H, x) + np.sqrt(n0 / 2) * (rng.standard_normal((24, 288, R)) + 1j * rng.standard_normal((24, 288, R)))
    e1 = np.any(IT.idd_receive(y, H, n0, "16qam", code, n_idd=1)[0] != bits, -1).sum()
    e3 = np.any(IT.idd_receive(y, H, n0, "16qam", code, n_idd=3)[0] != bits, -1).sum()
    assert e1 >= 5 and e3 <= e1 // 3


def test_interpolators():
    pp = P.PilotPattern.block(24, 14, 1, 2, (2, 11), rng=0)
    k = np.arange(24)[:, None]
    s = np.arange(14)[None, :]
    H = (0.3 + 0.02j * k) * (1 + 0.01 * s)                       # bilinear in k and s
    y = (H * pp.pilot_grid()[0])[None, None]
    hl, el = P.ls_estimate(y, pp, 0.0)
    lin = P.interpolate(hl, pp, "linear", edges="extrapolate")[0, :, :, 0, 0]
    assert np.allclose(lin, H.T)
    held = P.interpolate(hl, pp, "linear")[0, :, :, 0, 0]
    assert np.allclose(held[2:12, 0:23], H.T[2:12, 0:23]) and np.allclose(held[0], held[2])
    near = P.interpolate(hl, pp, "nearest")[0, :, :, 0, 0]
    assert np.allclose(near[2, 1], H[0, 2]) and np.allclose(near[6, 5], H[4, 2])
    avg = P.interpolate(hl, pp, "linear", time_avg=True, edges="extrapolate")[0, :, :, 0, 0]
    assert np.allclose(avg[0], 0.5 * (H.T[2] + H.T[11]))


def test_lmmse_interpolation_beats_linear():
    from propagon.link.neural import tdl_grid
    rng = np.random.default_rng(5)
    K, S, R = 48, 14, 2
    pp = P.PilotPattern.block(K, S, 1, 2, (2, 11), rng=0)
    Ts = 1 / 30e3 * 1.07
    Hs = np.stack([tdl_grid("C", 300e-9, 30 / 3.6, 3.5e9, np.arange(S) * Ts, np.arange(K) * 30e3, R, rng=rng) for _ in range(16)])
    Hg = np.transpose(Hs, (0, 3, 2, 1))
    n0 = 0.1
    y = Hg * pp.pilot_grid()[0] + np.sqrt(n0 / 2) * (rng.standard_normal(Hg.shape) + 1j * rng.standard_normal(Hg.shape))
    hl, el = P.ls_estimate(y, pp, n0)
    Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    Rt = P.time_covariance(30 / 3.6 * 3.5e9 / 3e8, Ts, S)
    assert np.allclose(Rf, Rf.conj().T) and np.allclose(np.diag(Rf), 1) and np.allclose(np.diag(Rt), 1)
    e = lambda h: np.sum(np.abs(h[..., 0] - Hs) ** 2) / np.sum(np.abs(Hs) ** 2)
    h_lm, ev = P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt, return_error=True)
    assert e(h_lm) < 0.25 * e(P.interpolate(hl, pp, "linear", el))
    assert abs(np.mean(ev) / e(h_lm) - 1) < 0.3                  # predicted error is about right
    # antennas correlated as the spatial covariance says: the spatial pass helps
    Rs = P.spatial_covariance(R, spread_deg=5.0)
    w, V = np.linalg.eigh(Rs)
    Hc = np.einsum("...r,sr->...s", Hs, V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.conj().T)
    yc = np.transpose(Hc, (0, 3, 2, 1)) * pp.pilot_grid()[0] + (y - Hg * pp.pilot_grid()[0])
    hc, ec = P.ls_estimate(yc, pp, n0)
    ec_ = lambda h: np.sum(np.abs(h[..., 0] - Hc) ** 2) / np.sum(np.abs(Hc) ** 2)
    assert ec_(P.interpolate(hc, pp, "lmmse", ec, freq_cov=Rf, time_cov=Rt, space_cov=Rs)) < \
        ec_(P.interpolate(hc, pp, "lmmse", ec, freq_cov=Rf, time_cov=Rt))


def test_superimposed_pilots():
    rng = np.random.default_rng(2)
    K, S = 24, 14
    xp = P.qpsk_pilots(K, S, rng=1)
    bits = rng.integers(0, 2, (3, K, S, 2))
    xd = modulate(bits.reshape(-1), "qpsk").reshape(3, K, S)
    x = P.superimpose(xd, xp, 0.2)
    assert abs(np.mean(np.abs(x) ** 2) - 1) < 0.1
    h = (0.8 - 0.4j) * np.ones((3, 2, K, S))
    Rf = P.exponential_covariance(100e-9, 30e3, K)
    Rt = P.time_covariance(10, 35.7e-6, S)
    llr, hh = P.superimposed_receive(h * x[:, None] + 1e-3 * rng.standard_normal(h.shape), xp, 0.2, 1e-4, "qpsk", Rf, Rt, n_iter=2)
    assert np.all((llr < 0) == bits)
    assert np.mean(np.abs(hh - h) ** 2) < 1e-2


def test_kbest_no_floor_when_paths_agree():
    """K-best gave LLR 0 to bits that every surviving path agreed on (random hard decisions)."""
    rng = np.random.default_rng(0)
    n, R, U = 2000, 8, 4
    pts, lab = IT.points("16qam")
    idx = rng.integers(0, 16, (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    n0 = 10 ** (-1.6)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    llr = detect(y, H, n0, "16qam", "kbest", k=16)
    assert np.all(llr != 0)
    assert np.mean((llr < 0) != lab[idx]) < 1e-4
