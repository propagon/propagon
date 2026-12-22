"""Tests of Link 3.5: filtered waveforms, NOMA, SCMA, rate splitting and wide carriers."""
import numpy as np
import pytest

from propagon.link import Carrier, noma, ofdm_demodulate, ofdm_modulate, run_coded, scma
from propagon.link import multicarrier as M
from propagon.link import ratesplitting as R
from propagon.link import waveforms as W
from propagon.link import widecarrier as C

NAMES = ("cp-ofdm", "wola", "ufmc", "f-ofdm", "fbmc-phydyas", "fbmc-hermite", "gfdm")


def _qpsk(rng, shape):
    return np.exp(2j * np.pi * (rng.integers(0, 4, shape) + 0.5) / 4)


# ----------------------------------------------------------------------------- waveforms
@pytest.mark.parametrize("kind,sir", [("cp-ofdm", 200), ("wola", 200), ("ufmc", 200), ("f-ofdm", 27),
                                      ("fbmc-phydyas", 65), ("fbmc-hermite", 95), ("gfdm", 200)])
def test_ideal_channel_and_power(kind, sir):
    w = M.multicarrier(kind, 24, 14, 15e3, 128)
    x = _qpsk(np.random.default_rng(0), (2, 14, 24))
    s = w.modulate(x)
    assert s.shape == (2, w.n_samples)
    err = np.mean(np.abs(w.demodulate(s) - x) ** 2)
    assert err < 10 ** (-sir / 10)
    L = M.link_matrices(w)
    assert L.sir_db > sir
    # the same transmit power per subcarrier for all, at the symbol spacing
    T = w.matrix()
    e = np.sum(np.abs(T) ** 2) / (2 if w.real else 1)
    assert e == pytest.approx(w.n_sym * w.spacing * w.n_sc / w.nfft)
    # the matrix is the modulator
    v = np.concatenate([x[0].real.ravel(), x[0].imag.ravel()]) if w.real else x[0].ravel()
    assert np.allclose(T @ v, s[0])


def test_cp_ofdm_and_wola_reduce_to_link_ofdm():
    x = _qpsk(np.random.default_rng(1), (6, 16))
    a = M.CPOFDM(16, 6, 15e3, 16, 3, first=-8)
    ref = W.OFDM(16, 6, 15e3, 3).modulate(np.fft.ifftshift(x, axes=1).reshape(-1))
    assert np.allclose(a.modulate(x), ref)
    assert np.allclose(M.WOLA(16, 6, 15e3, 32, 6, w_tx=0, w_rx=0).modulate(x), M.CPOFDM(16, 6, 15e3, 32, 6).modulate(x))


def test_chebyshev_window_side_lobes():
    for n in (9, 10, 37):
        w = M.chebyshev_window(n, 40)
        assert np.allclose(w, w[::-1]) and w.max() == pytest.approx(1)
        H = np.abs(np.fft.fft(w, 8192))
        H = 20 * np.log10(np.maximum(H / H[0], 1e-9))
        k = np.flatnonzero(np.diff(H[:4096]) > 0)[0]                 # first null
        assert H[k:4097].max() == pytest.approx(-40, abs=0.1)


def test_spectra_are_ordered():
    leak = {k: M.leakage(M.multicarrier(k, 24, 14, 15e3, 128), guard=2) for k in NAMES}
    assert leak["fbmc-phydyas"] < -80 < leak["fbmc-hermite"] < leak["f-ofdm"] < leak["ufmc"] < leak["wola"] < leak["cp-ofdm"]
    assert M.guard_band(M.FBMC(24, 14, 15e3, 128), -45) <= 15e3
    assert M.guard_band(M.CPOFDM(24, 14, 15e3, 128), -45) == np.inf


@pytest.mark.parametrize("kind", ["cp-ofdm", "f-ofdm", "fbmc-phydyas"])
def test_neighbour_interference_matches_simulation(kind):
    rng = np.random.default_rng(2)
    v = M.multicarrier(kind, 12, 14, 15e3, 64, first=-13)
    a = M.multicarrier(kind, 6, 14, 30e3, 32, first=1)
    P = M.neighbour_interference(v, a, 37)
    sim = np.mean([np.mean(np.abs(v.demodulate(M._stream(a, 37, v.n_samples, "qpsk", rng))) ** 2) for _ in range(30)])
    assert 10 * np.log10(sim / P.mean()) == pytest.approx(0, abs=0.6)
    with pytest.raises(ValueError):
        M.neighbour_interference(v, M.CPOFDM(12, 14, 30e3, 64))


def test_doppler_interference_closed_form():
    w = M.CPOFDM(24, 4, 15e3, 32)
    s = i = 0.0
    R_ = w.analysis()
    for k in range(60):
        G = R_ @ M.apply_channel(w, W.DDPaths.jakes(20, 1500.0, rng=k), w.matrix())
        m = np.zeros((4, 24), bool)
        m[:, 8:16] = True
        d = np.abs(np.diag(G)) ** 2
        s += d[m.ravel()].sum()
        i += (np.sum(np.abs(G) ** 2, axis=1) - d)[m.ravel()].sum()
    assert 10 * np.log10(s / i) == pytest.approx(M.doppler_sir(15e3, 1500.0), abs=0.6)


def test_gfdm_noise_enhancement():
    assert M.GFDM(rolloff=0.0).noise_enhancement() == pytest.approx(1)
    a, b = M.GFDM(rolloff=0.3).noise_enhancement(), M.GFDM(rolloff=0.9).noise_enhancement()
    assert 1 < a < b
    w = M.GFDM(12, 14, 15e3, 32, rolloff=0.9)
    assert M.link_matrices(w).noise.mean() * M.link_matrices(w).waveform._scale ** 2 == pytest.approx(w.noise_enhancement())
    assert M.link_matrices(M.GFDM(12, 14, 15e3, 32, rolloff=0.9, detector="mf")).sir_db < 25


def test_coded_link_and_neighbour():
    wfs = [M.multicarrier(k, 12, 14, 15e3, 64, first=-14) for k in ("cp-ofdm", "fbmc-phydyas")]

    def neighbour(w, rng):
        kind = "cp-ofdm" if w.kind == "cp-ofdm" else "fbmc-phydyas"
        return [(M.multicarrier(kind, 12, 14, 15e3, 64, first=0), int(rng.integers(64)), 20.0)]
    r = M.run_multicarrier(wfs, None, [18.0], mcs=(4, 0.6), n_frames=6, neighbour=neighbour, rng=3)
    assert r["FBMC (PHYDYAS)"].bler[0] == 0 and r["CP-OFDM"].bler[0] > 0.5
    r = M.run_multicarrier(wfs, None, [0.0, 12.0], mcs=(4, 0.5), n_frames=4, rng=3)
    for v in r.values():
        assert v.bler[0] == 1 and v.bler[1] == 0
        assert v.throughput[1] == pytest.approx(v.peak_throughput)
    assert r["FBMC (PHYDYAS)"].peak_throughput > r["CP-OFDM"].peak_throughput


# ---------------------------------------------------------------------------------- NOMA
def test_downlink_noma_rates_and_error_rates():
    a = np.linspace(0, 1, 101)
    n, f = noma.noma_rates(20, 0, a)
    on, of = noma.oma_rates(20, 0, a)
    # superposition contains time-frequency sharing: at every far rate the near user gets at least as much
    assert np.all(np.interp(of, f, n) >= on - 1e-3)
    with pytest.raises(ValueError):
        noma.noma_rates(0, 10, 0.5)
    rng = np.random.default_rng(0)
    m, F, N = 400000, np.sqrt(0.4), np.sqrt(0.1)
    d1, d2 = 1 - 2 * rng.integers(0, 2, (2, m))
    near, far = noma.superposition_ber(9.0, 6.0, 0.8)
    s = np.sqrt(10 ** -0.6 / 2)
    assert np.mean(np.sign(F * d2 + N * d1 + s * rng.standard_normal(m)) != d2) == pytest.approx(far, rel=0.03)
    y = F * d2 + N * d1 + np.sqrt(10 ** -0.9 / 2) * rng.standard_normal(m)
    assert np.mean(np.sign(y - F * np.sign(y)) != d1) == pytest.approx(near, rel=0.03)


def test_downlink_noma_link():
    r = noma.run_downlink_noma(16, 5, 0.8, n_blocks=8, rng=0)
    assert r.bler_near == r.bler_far == 0 and r.throughput == pytest.approx(r.rate_near + r.rate_far)
    assert noma.run_downlink_noma(16, 5, 0.4, n_blocks=4, rng=0).bler_far == 1


def test_spreading_sequences_meet_the_welch_bound():
    for kind, sf, n in (("wbe", 4, 8), ("wbe", 4, 12), ("wbe", 6, 12), ("chirp", 4, 24), ("chirp", 5, 13)):
        S = noma.spreading_sequences(kind, sf, n)
        assert S.shape == (n, sf) and np.allclose(np.linalg.norm(S, axis=1), 1)
        assert noma.total_squared_correlation(S) == pytest.approx(n * n / sf, rel=1e-4)
    assert len({tuple(np.round(s, 6)) for s in noma.spreading_sequences("musa", 4, 64)}) == 64


def test_company_results():
    cases = noma.noma_cases()
    assert sorted(cases) == [1, 2, 3, 4, 5] and cases[1].tbs == 80 and cases[5].n_users == (4, 6)
    r = noma.company_results(2, 6)
    assert r["low"] < r["median"] < r["high"] and len(r["curves"]) == 34
    assert r["median"] == pytest.approx(-4.86, abs=0.02)


def test_uplink_noma_receivers():
    kw = dict(n_users=8, tbs=160, snr_db=[-2.0], sf=4, n_slots=8, rng=5)
    ic = noma.run_uplink_noma(receiver="mmse-ic", **kw)
    one = noma.run_uplink_noma(receiver="single", **kw)
    mm = noma.run_uplink_noma(receiver="mmse", **kw)
    assert one.bler[0] <= ic.bler[0] + 0.05 and ic.bler[0] < mm.bler[0]
    assert ic.spectral_efficiency == pytest.approx(8 * 160 / 1008)


# ---------------------------------------------------------------------------------- SCMA
def test_scma_codebooks_and_detector():
    assert scma.scma_codebook("huang-b").min_distance() == pytest.approx(1.17, abs=0.005)
    cb = scma.scma_codebook("huang-c")
    assert cb.min_distance() == pytest.approx(1.30, abs=0.005) and cb.load == 1.5
    assert np.all(cb.graph.sum(axis=1) == 3) and np.all(cb.graph.sum(axis=0) == 2)
    rng = np.random.default_rng(1)
    b = rng.integers(0, 2, (300, 6, 2))
    y = cb.encode(b).sum(axis=1)
    assert np.array_equal(scma.mpa_detect(y, cb, 0.01) < 0, b == 1)
    y = y + np.sqrt(0.05) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    a, m = scma.mpa_detect(y, cb, 0.1), scma.ml_detect_scma(y, cb, 0.1)
    assert np.mean((a < 0) == (m < 0)) > 0.99


def test_scma_error_rate_against_the_union_bound():
    r = scma.run_scma("huang-c", [8.0], n_words=60000, rng=2)
    assert r.ber[0] == pytest.approx(scma.scma_codebook("huang-c").ber_bound([8.0])[0], rel=0.25)
    c = scma.run_scma("huang-c", [2.0, 7.0], code_rate=0.5, n_blocks=10, rng=2)
    assert c.bler[0] > 0.8 and c.bler[1] < 0.1


# ------------------------------------------------------------------------- rate splitting
def test_rate_splitting_gradient_and_ordering():
    rng = np.random.default_rng(0)

    def cn(*s):
        return rng.standard_normal(s) + 1j * rng.standard_normal(s)
    H, P, d, u = cn(3, 3, 4), cn(4, 4), cn(4, 4), np.array([1.0, 2.0, 0.5])
    _, G = R._objective(H, P, u, 2.0, 4.0)
    num = (R._objective(H, P + 1e-6 * d, u, 2.0, 4.0)[0] - R._objective(H, P - 1e-6 * d, u, 2.0, 4.0)[0]) / 2e-6
    assert num == pytest.approx(2 * np.vdot(G, d).real, rel=1e-6)
    H = cn(3, 2) / np.sqrt(2)                                          # overloaded: 3 users, 2 antennas
    rs, sd = R.optimize_precoders(H, 100.0, "rsma"), R.optimize_precoders(H, 100.0, "sdma")
    assert sd.sum_rate <= rs.sum_rate + 1e-6 and rs.sum_rate <= R.dpc_sum_rate(H, 100.0) + 1e-6
    assert np.sum(np.abs(rs.precoders) ** 2) == pytest.approx(100.0)


def test_rate_splitting_against_the_published_region():
    # Mao et al., Fig. 7 (a): 4 antennas, equal gains, angle pi/9, 20 dB. Read from the figure: the RSMA
    # corner (4.0, 7.7), the dirty-paper corner (4.8, 7.8), both to about 0.1
    H = np.exp(-1j * np.outer([0, np.pi / 9], np.arange(4)))
    r = R.optimize_precoders(H, 100.0, "rsma")
    assert np.allclose(np.sort(r.user_rates), [4.0, 7.7], atol=0.12)
    assert R.dpc_sum_rate(H, 100.0) == pytest.approx(12.6, abs=0.15)
    assert R.optimize_precoders(H, 100.0, "oma").sum_rate == pytest.approx(np.log2(401))
    assert R.optimize_precoders(H, 100.0, "noma").sum_rate >= np.log2(401) - 0.01


def test_degrees_of_freedom_with_channel_errors():
    # error power P^-alpha: rate splitting keeps 1 + alpha degrees of freedom, SDMA max(1, 2 alpha)
    rng = np.random.default_rng(3)
    al, rate = 0.5, []
    for p in (1e5, 1e7):
        v = []
        for _ in range(100):
            He = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2)
            E = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) * np.sqrt(p ** -al / 2)
            Rc, Rp = R.stream_rates(He + E, R.simple_rate_splitting(He, p, al))
            v.append(Rc.min() + Rp.sum())
        rate.append(np.mean(v))
    assert (rate[1] - rate[0]) / np.log2(100) == pytest.approx(1 + al, abs=0.12)


def test_precoded_downlink_link():
    H = np.exp(-1j * np.outer([0, np.pi / 9], np.arange(4)))
    P = R.optimize_precoders(H, 100.0, "rsma").precoders
    r = R.run_precoded_downlink(H, P, n_blocks=3, rng=0)
    assert r.throughput == pytest.approx(r.spectral_efficiency) and r.throughput > 8


# --------------------------------------------------------------------------- wide carriers
def test_wide_carrier_is_a_carrier():
    for scs in (15, 30, 120, 960):
        a, b = C.WideCarrier(60, scs), Carrier(60, scs)
        assert np.array_equal(a.cp_lengths(3), b.cp_lengths(3)) and a.nfft == b.nfft
        assert a.slot_duration == pytest.approx(1e-3 / 2 ** b.mu, rel=1e-3 if scs > 480 else 1e-9)
    w = C.WideCarrier(bandwidth_mhz=400, scs_khz=30)
    assert w.n_rb == 1055 and w.nfft == 16384
    for c in (C.WideCarrier(20, 1920), C.WideCarrier(20, 7.5), C.WideCarrier(20, 100, cp_fraction=0.25)):
        g = _qpsk(np.random.default_rng(0), (c.n_sc, 14))
        assert np.allclose(ofdm_demodulate(ofdm_modulate(g, c), c), g)
    assert run_coded(C.WideCarrier(300, 1920), mcs_index=4, snr_db=[8.0], n_blocks=1, rng=0).bler[0] == 0
    with pytest.raises(ValueError):
        C.WideCarrier(20, 30, nfft=200)


def test_numerology_tradeoff():
    from propagon.link import PhaseNoise
    pn = PhaseNoise.from_3gpp("38.803-ex2", 140e9, "ue")
    r = C.numerology_tradeoff([120e3 * 2 ** k for k in range(8)], 2e9, 400.0, [0, 20e-9, 60e-9], [1, 0.3, 0.05], pn)
    best = int(np.argmax([v.efficiency for v in r]))
    assert 0 < best < 7                                                 # phase noise below, delay spread above
    assert all(a.phase_noise_sir_db < b.phase_noise_sir_db for a, b in zip(r, r[1:]))
    assert C.delay_sir([0, 1e-6], [1, 1], 1e-6, 1e-5) > 100


@pytest.mark.parametrize("kind", ["cp-ofdm", "ufmc", "gfdm", "fbmc-phydyas"])
def test_papr_is_that_of_a_gaussian_signal(kind):
    """Sums of many subcarriers have exponential power, exp(-g), whatever the filter."""
    lv, ccdf = M.multicarrier_papr(M.multicarrier(kind, 24, 14, 15e3, 128), n_frames=60, rng=1)
    p = np.interp([3.0, 6.0], lv, ccdf)
    assert np.allclose(p, np.exp(-10 ** np.array([0.3, 0.6])), rtol=0.2)
