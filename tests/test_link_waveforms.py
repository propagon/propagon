"""Tests of Propagon Link's 6G waveforms (Link 3.0 module 1, Link 2.1.0)."""
import numpy as np
import pytest

from propagon.cdl import TDL
from propagon.link import waveforms as W


def _qpsk(rng, n):
    return np.exp(2j * np.pi * (rng.integers(0, 4, n) + 0.5) / 4)


@pytest.mark.parametrize("kind", W.KINDS)
def test_frames_are_orthonormal_and_invertible(kind):
    w = W.waveform(kind, 16, 8, 15e3, 3)
    V = w.transform(np.eye(w.n))                                    # rows V e_i
    assert np.allclose(V @ V.conj().T, np.eye(w.n), atol=1e-12)
    x = _qpsk(np.random.default_rng(0), w.n)
    assert np.allclose(w.demodulate(w.modulate(x)), x, atol=1e-12)
    assert w.modulate(x).shape == (w.n_samples,)


def test_special_cases_of_the_transforms():
    rng = np.random.default_rng(1)
    # AFDM with c1 = c2 = 0 is one OFDM symbol of N subcarriers
    x = _qpsk(rng, 64)
    a = W.AFDM(64, 1, 15e3, 5, c1=0.0, c2=0.0)
    assert np.allclose(a.modulate(x), W.OFDM(64, 1, 15e3, 5).modulate(x))
    # OTFS with one Doppler bin, and full-band DFT-s-OFDM, are single-carrier blocks with a CP
    x = _qpsk(rng, 32)
    o = W.OTFS(32, 1, 15e3, 4).modulate(x)
    assert np.allclose(o, W.DFTsOFDM(32, 1, 15e3, 4).modulate(x))
    assert np.allclose(o[4:], x)
    # CP-OTFS = ISFFT, then OFDM
    M, N = 8, 4
    X = _qpsk(rng, M * N).reshape(N, M)                             # [Doppler k, delay m]
    k, m = np.arange(N), np.arange(M)
    n, f = np.arange(N), np.arange(M)
    Xtf = np.einsum("km,nk,fm->nf", X, np.exp(2j * np.pi * np.outer(n, k) / N),
                    np.exp(-2j * np.pi * np.outer(f, m) / M)) / np.sqrt(M * N)
    assert np.allclose(W.OTFS(M, N, 15e3, 2, rcp=False).modulate(X.ravel()), W.OFDM(M, N, 15e3, 2).modulate(Xtf.ravel()))
    # OCDM is AFDM with c1 = c2 = 1/(2N); the chirp-periodic prefix is a CP when 2Nc1 is an
    # integer and N even, and carries the chirp phase otherwise
    oc = W.AFDM.ocdm(8, 8, 15e3, 4)
    assert oc.c1 == oc.c2 == 1 / 128
    assert np.allclose(W.AFDM(8, 8, 15e3, 4, alpha_max=2).layout()[3], 1)
    odd = W.AFDM(9, 7, 15e3, 4, alpha_max=1)
    assert not np.allclose(odd.layout()[3], 1)


@pytest.mark.parametrize("kind", W.KINDS)
def test_effective_channel_matches_the_time_domain(kind):
    rng = np.random.default_rng(2)
    w = W.waveform(kind, 16, 8, 30e3, 4)
    fs = w.sample_rate
    paths = W.DDPaths(rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3)),
                      np.array([0.0, 1.3, 5.7]) / fs, [400.0, -900.0, 1500.0])  # one beyond the CP
    tdl = TDL.from_3gpp("C", 300e-9).channel(fc=4e9, speed=120.0, times=np.arange(w.n_samples) / fs, n_rx=2,
                                             rng=3)
    for ch in (paths, tdl):
        taps, g = W.frame_taps(w, ch)
        H = W.effective_channel(w, (taps, g))
        x = _qpsk(rng, w.n)
        y = w.demodulate(W.apply_taps(w.modulate(x), taps, g))
        assert np.allclose(y, np.einsum("rij,j->ri", H, x), atol=1e-10)


def test_afdm_paths_land_where_the_paper_puts_them():
    # Bemani et al. eq. (30): one non-zero per row at q = p + loc, loc = alpha + 2 N c1 l; the
    # paper's Doppler is exp(-2j pi f n), so a physical Doppler alpha appears as -alpha
    w = W.AFDM(8, 8, 15e3, 4, alpha_max=2)
    N, fs = w.n_core, w.sample_rate
    for l_, a in [(0, 2), (1, -1), (3, 1), (2, 2)]:
        H = W.effective_channel(w, W.DDPaths([1.0], [l_ / fs], [a * fs / N]))[0]
        p, q = np.nonzero(np.abs(H) > 1e-9)
        assert p.size == N
        assert np.all((q - p) % N == (-a + 2 * N * w.c1 * l_) % N)
    # paths at different delays never share a column: the DAFT domain separates them
    ch = W.DDPaths([1.0, 1.0, 1.0], np.array([0, 1, 2]) / fs, np.array([-2, 0, 2]) * fs / N)
    H = W.effective_channel(w, ch)[0]
    assert np.all(np.count_nonzero(np.abs(H) > 1e-9, axis=1) == 3)


def test_detectors_report_their_post_detection_sinr():
    rng = np.random.default_rng(4)
    n0, trials = 0.05, 300
    for kind, det in [("otfs", "lmmse"), ("afdm", "lmmse"), ("ofdm", "one-tap"), ("dfts-ofdm", "fde"),
                      ("zt-dfts-ofdm", "fde")]:
        w = W.waveform(kind, 16, 8, 15e3, 4)
        fs = w.sample_rate
        ch = W.DDPaths(rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3)),
                       np.array([0.0, 1.3, 3.7]) / fs, [300.0, -800.0, 1200.0])
        taps, g = W.frame_taps(w, ch)
        K = W.core_channel(w, taps, g)
        H = W.effective_from_core(w, K)
        x = _qpsk(rng, (trials, w.n))
        r = np.stack([W.apply_taps(s, taps, g) for s in w.modulate(x)])
        r += np.sqrt(n0 / 2) * (rng.standard_normal(r.shape) + 1j * rng.standard_normal(r.shape))
        xs, sinr = W._detect(w, det, H, K, w.demodulate(r), r[..., w.layout()[0]], np.full(trials, n0),
                             np.arange(w.n))
        mse = np.mean(np.abs(xs - x) ** 2, axis=0)
        ratio = mse.mean() / np.mean(1 / sinr[0])
        assert 0.9 < ratio < 1.1, (kind, ratio)


def test_pilot_guards_keep_data_and_pilot_apart():
    # integer delays up to max_delay and Dopplers within the waveform's design: nothing leaks
    rng = np.random.default_rng(5)
    for w in (W.AFDM(16, 8, 15e3, 4, alpha_max=1), W.OTFS(16, 8, 15e3, 4)):
        fs, N = w.sample_rate, w.n
        step = fs / N if w.kind == "afdm" else 1 / (w.n_sym * w.n_sub / fs)
        lay = W.pilot_layout(w, 2, 1.0 * step, extra_delay=0)
        ch = W.DDPaths(rng.standard_normal(3) + 1j * rng.standard_normal(3), np.array([0, 1, 2]) / fs,
                       np.array([-1, 0, 1]) * step)
        H = W.effective_channel(w, ch)[0]
        assert np.abs(H[np.ix_(lay.obs, lay.data)]).max() < 1e-9          # data -> estimator
        p = np.flatnonzero(lay.pilot)
        assert np.abs(H[np.ix_(lay.data, p)]).max() < 1e-9                # pilot -> data
        assert lay.pilot[p[0]] ** 2 == pytest.approx(lay.n - lay.data.size)   # energy kept
    w = W.OFDM(16, 8, 15e3, 2)
    assert W.pilot_layout(w, 2, 0.0).pilot.nonzero()[0].size == 8           # every 4 sc, 2 symbols
    assert W.pilot_layout(w, 2, 2000.0).pilot.nonzero()[0].size == 16       # denser in time
    d = W.pilot_layout(W.DFTsOFDM(16, 8, 15e3, 2), 2, 2000.0)
    assert d.overhead == 0.5
    assert W.pilot_layout(W.DFTsOFDM(16, 8, 15e3, 2), 2, 8000.0).overhead == 0.5   # half at most: data remains


def test_path_estimation_recovers_on_grid_paths():
    rng = np.random.default_rng(6)
    for w in (W.OTFS(32, 8, 15e3, 4), W.AFDM(32, 8, 15e3, 4, alpha_max=1, xi=1), W.OFDM(32, 8, 15e3, 4)):
        fs, T = w.sample_rate, w.duration
        lay = W.pilot_layout(w, 2, 1853.0)
        ch = W.DDPaths(np.array([1, 0.7j, 0.5]), np.array([0, 1, 2]) / fs, np.array([1, -2, 3]) / (4 * T))
        taps, g = W.frame_taps(w, ch)
        H = W.effective_channel(w, (taps, g))
        x = lay.pilot.copy()
        x[lay.data] = _qpsk(rng, lay.data.size)
        n0 = 1e-3
        r = W.apply_taps(w.modulate(x), taps, g)
        r += np.sqrt(n0 / 2) * (rng.standard_normal(r.shape) + 1j * rng.standard_normal(r.shape))
        est = W.estimate_paths(w, w.demodulate(r), lay, n0, 2, 1853.0)
        Hh = W.effective_channel(w, est)
        nmse = 10 * np.log10(np.sum(np.abs(Hh - H) ** 2) / np.sum(np.abs(H) ** 2))
        assert nmse < -22, (w.name, nmse)


def test_papr_and_oversampling():
    rng = np.random.default_rng(7)
    w = W.OFDM(32, 4, 15e3, 2)
    s = w.modulate(_qpsk(rng, w.n))
    assert np.allclose(W.oversample(s, 4)[::4], s)
    lv, ofdm = W.papr_ccdf(W.OFDM(32, 8, 15e3, 4), n_frames=200, rng=1)
    _, dfts = W.papr_ccdf(W.DFTsOFDM(32, 8, 15e3, 4), n_frames=200, rng=1)
    i = np.searchsorted(lv, 8.0)
    assert dfts[i] < 0.05 < ofdm[i]


def test_run_waveforms_compares_on_equal_terms():
    fs = 16 * 15e3
    wfs = [W.OFDM(16, 16, 15e3, 4), W.OTFS(16, 16, 15e3, 4), W.AFDM(16, 16, 15e3, 4, alpha_max=2)]
    # the AFDM paper's channel (3 paths, l_max = 2, alpha_max = 2, Jakes): spreading waveforms
    # reach full diversity, OFDM does not (uncoded, LMMSE)
    ch = W.jakes_channel(3, 2 * fs / 256, delays=np.array([0, 1, 2]) / fs)
    res = W.run_waveforms(wfs, ch, [20.0], coded=False, n_frames=60, detector="lmmse", rng=1)
    assert res["OTFS"].ber[0] < 0.3 * res["OFDM"].ber[0]
    assert res["AFDM"].ber[0] < 0.3 * res["OFDM"].ber[0]
    # coded, with and without pilots, on a 500 km/h TDL channel
    src = W.tdl_channel("C", 300e-9, 4e9, 500 / 3.6)
    wfs = [W.OFDM(32, 8, 15e3, 4), W.AFDM(32, 8, 15e3, 4, alpha_max=1, xi=1)]
    for est in ("perfect", "pilots"):
        res = W.run_waveforms(wfs, src, [0.0, 25.0], mcs=(2, 0.5), n_frames=6, estimation=est, rng=2)
        for r in res.values():
            assert r.bler[0] > 0.5 and r.bler[1] < 0.5
            assert r.frames.tolist() == [6, 6]
            assert r.throughput[1] <= r.peak_throughput
            assert (r.pilot_overhead > 0) == (est == "pilots")
