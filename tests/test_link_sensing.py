"""Propagon Link sensing waveforms (Link 3.0 module 2): radar on communication frames."""
import math

import numpy as np
import pytest

from propagon.link import sensing as S
from propagon.link import waveforms as W

FC = 28e9


def _frame(w, scheme="qpsk", seed=0):
    return w.modulate(S.random_symbols(scheme, w.n, np.random.default_rng(seed)))


def test_conventions_and_radar_equation():
    t = S.RadarTarget(150.0, -20.0, 30.0, 3.0, 0.5)
    assert t.delay == pytest.approx(2 * 150.0 / S.C)
    assert t.doppler(FC) == pytest.approx(2 * 20.0 * FC / S.C)        # approaching: positive Doppler
    p = S.radar_paths([t], FC, n_rx=4)
    r = np.arange(4)
    assert np.allclose(p.gain[:, 0], 10 ** (3 / 20) * np.exp(1j * (0.5 + np.pi * r * 0.5)))
    # radar equation by hand: 30 dBm, 20 dB of antenna gain, 10 dBsm at 100 m, 28 GHz, 100 MHz, NF 7
    lam = S.C / FC
    pr = 1.0 * 100 * lam ** 2 * 10 / ((4 * np.pi) ** 3 * 100.0 ** 4)
    noise = S.BOLTZMANN * S.T0 * 100e6 * 10 ** 0.7
    assert S.radar_snr_db(100.0, 10.0, FC, 100e6, 30.0, 20.0, 7.0) == pytest.approx(10 * np.log10(pr / noise))
    assert S.thermal_noise_dbm(1.0, 0.0) == pytest.approx(-173.98, abs=0.01)
    w = W.OFDM(64, 16, 120e3)
    res = S.sensing_resolution(w, FC)
    assert res["range_resolution"] == pytest.approx(S.C / (2 * 64 * 120e3))
    assert res["prefix_range"] == pytest.approx(w.n_cp * res["range_resolution"])
    assert res["velocity_resolution"] == pytest.approx(S.C / (2 * FC * w.duration))


def test_echo_matches_the_link_channel_model():
    w = W.OFDM(32, 8, 120e3)
    fs = w.sample_rate
    rng = np.random.default_rng(0)
    s = _frame(w)
    g = rng.standard_normal((3, 12)) + 1j * rng.standard_normal((3, 12))
    d = rng.uniform(0, 20, 12) / fs
    d[:3] = np.round(d[:3] * fs) / fs
    nu = np.r_[np.zeros(6), rng.uniform(-3e3, 3e3, 6)]
    nu[7] = nu[6]                                     # shared Doppler: one filter
    paths = W.DDPaths(g, d, nu)
    n = w.n_samples + 40
    y = S.radar_echo(w, s, paths, 0.0, n_out=n)
    taps, gd = paths.taps(np.arange(n) / fs, fs, 16)
    assert np.allclose(y, W.apply_taps(np.r_[s, np.zeros(40)], taps, gd), atol=1e-12)
    # the delay derivative used by the estimator and the bound
    e = 1e-6
    num = (S._delayed(s, 3.3 + e, 300) - S._delayed(s, 3.3 - e, 300)) / (2 * e)
    assert np.allclose(num, S._delayed(s, 3.3, 300, deriv=1), atol=1e-7)


def test_ranging_sidelobe_closed_forms():
    """Liu et al.: OFDM (mu4 - 1) N, single carrier N; OTFS, AFDM and OCDM as derived."""
    ofdm, sc = W.OFDM(32, 8, 120e3), W.DFTsOFDM(32, 8, 120e3)
    otfs, afdm, ocdm, cpotfs = (W.waveform(k, 32, 8, 120e3) for k in ("otfs", "afdm", "ocdm", "cp-otfs"))
    n = 256
    for scheme in ("qpsk", "16qam", "64qam", "256qam", "gaussian"):
        mu4 = S.symbol_kurtosis(scheme)
        assert S.ranging_sidelobes_theory(ofdm, scheme)[1:] * n == pytest.approx(np.full(31, mu4 - 1), abs=1e-9)
        for w in (sc, cpotfs):
            assert S.ranging_sidelobes_theory(w, scheme)[1:] * n == pytest.approx(np.ones(31), abs=1e-9)
        for w in (afdm, ocdm):                       # 2 N c1 odd, N a power of two
            assert S.ranging_sidelobes_theory(w, scheme)[1:] * n == pytest.approx(np.ones(n - 1), abs=1e-9)
        o = S.ranging_sidelobes_theory(otfs, scheme)[1:] * n
        k = np.arange(1, n)
        assert o == pytest.approx(np.where(k % 32 == 0, mu4 - 1, 1.0), abs=1e-9)
    assert S.symbol_kurtosis("16qam") == pytest.approx(1.32)            # Liu et al., Table II
    assert S.symbol_kurtosis("64qam") == pytest.approx(1.381, abs=5e-4)
    assert S.symbol_kurtosis("qpsk", activity=0.25) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        S.symbol_kurtosis("bpsk")


def test_ranging_sidelobes_monte_carlo_matches_theory():
    for w in (W.OFDM(16, 4, 120e3), W.DFTsOFDM(16, 4, 120e3, n_alloc=12), W.AFDM(16, 4, 120e3)):
        for scheme, act in (("16qam", 1.0), ("qpsk", 0.25)):
            th = S.ranging_sidelobes_theory(w, scheme, act)
            mc = S.ranging_sidelobes(w, scheme, 4000, act, rng=1)
            assert np.mean(mc[1:]) == pytest.approx(np.mean(th[1:]), rel=0.03)
            assert np.allclose(mc[1:], th[1:], rtol=0.15, atol=0.02 * th[1:].max())


def test_liu_proposition_2_and_theorems():
    """EISL = N (N - 1) + (mu4 - 2) N (||F U||_4^4 - 1); OFDM lowest at every lag for QAM/PSK,
    single carrier lowest for super-Gaussian symbols."""
    N = 128
    single = [W.OFDM(N, 1, 120e3), W.DFTsOFDM(N, 1, 120e3), W.OTFS(16, 8, 120e3), W.AFDM(16, 8, 120e3),
              W.AFDM.ocdm(16, 8, 120e3), W.AFDM(16, 8, 120e3, alpha_max=3, xi=1)]
    for scheme, act in (("16qam", 1.0), ("qpsk", 1.0), ("qpsk", 0.3)):
        mu4 = S.symbol_kurtosis(scheme, act)
        lev = []
        for w in single:
            th = S.ranging_sidelobes_theory(w, scheme, act) * N ** 2
            U = w.transform(np.eye(N)).T                                     # columns of V
            f4 = np.sum(np.abs(np.fft.fft(U, axis=0, norm="ortho")) ** 4)
            assert np.sum(th[1:]) == pytest.approx(N * (N - 1) + (mu4 - 2) * N * (f4 - 1), rel=1e-9, abs=1e-6)
            lev.append(th[1:])
        lev = np.array(lev)
        if mu4 < 2:
            assert np.all(lev[0] <= lev.min(axis=0) + 1e-9)                    # OFDM (Theorems 1, 2)
        else:
            assert np.all(lev[1] <= lev.min(axis=0) + 1e-9)                    # SC (Corollary 3)


def test_cfar_threshold_and_false_alarm_rate():
    assert S.cfar_factor(1e-4, 100) == pytest.approx(1e-4 ** -0.01 - 1)
    rng = np.random.default_rng(0)
    for n_rx, N in ((2, 40), (4, 24)):
        T = S.cfar_factor(1e-2, N, n_rx)
        x = rng.gamma(n_rx, size=400000)
        tot = rng.gamma(N * n_rx, size=400000)
        assert np.mean(x > T * tot) == pytest.approx(1e-2, rel=0.05)
    w = W.OFDM(64, 32, 120e3)
    cnt = cells = 0
    for f in range(30):
        g = np.random.default_rng(f)
        s = _frame(w, "16qam", f)
        y = (g.standard_normal((2, w.n_samples + 64)) + 1j * g.standard_normal((2, w.n_samples + 64))) / np.sqrt(2)
        rd = S.range_doppler(w, s, y, "matched", 1.0)
        mask, _ = S.cfar(rd.power, 1e-3, (2, 2), (4, 8), rd.n_rx)
        cnt += mask.sum()
        cells += mask.size
        assert np.mean(10 ** (rd.snr_db / 10)) == pytest.approx(1.0, rel=0.15)   # noise floor at 0 dB
    assert 0.6e-3 < cnt / cells < 1.6e-3


def test_crb_closed_forms():
    w = W.OFDM(64, 16, 120e3)
    fs = w.sample_rate
    s = _frame(w, "qpsk", 5)
    snr_tot = 0.1 * np.sum(np.abs(s) ** 2)
    # half a sample of delay: flat-spectrum closed form 6 / ((2 pi)^2 df^2 (N^2 - 1) SNR)
    t = S.RadarTarget(S.C / (2 * fs) * 2.5, 0.0, 0.0, -10.0, 0.0)
    crb = S.sensing_crb(w, s, [t], FC, 1.0, 1)[0]
    var_tau = 6 / ((2 * np.pi) ** 2 * w.scs ** 2 * (64 ** 2 - 1) * snr_tot)
    assert crb[0] == pytest.approx(S.C / 2 * math.sqrt(var_tau), rel=0.02)
    # Doppler: 1 / (8 pi^2 T_rms^2 SNR) with the echo's energy and r.m.s. duration (a half-sample
    # shift of a fully loaded band keeps 95 % of the energy: the delay kernel's band edge)
    e = S._delayed(s, 2.5, s.size + 40)
    tn = np.arange(e.size) / fs
    p = np.abs(e) ** 2
    trms2 = np.sum((tn - np.sum(tn * p) / p.sum()) ** 2 * p) / p.sum()
    assert crb[1] == pytest.approx(S.C / (2 * FC) / math.sqrt(8 * np.pi ** 2 * trms2 * 0.1 * p.sum()), rel=0.005)
    assert 0.94 < p.sum() / np.sum(np.abs(s) ** 2) < 0.96
    assert np.isnan(crb[2])
    # angle: var(u) = 1 / (2 SNR pi^2 R (R^2 - 1) / 12) for a half-wavelength ULA of R elements
    t = S.RadarTarget(S.C / (2 * fs) * 2.5, 0.0, 20.0, -10.0, 0.0)
    crb = S.sensing_crb(w, s, [t], FC, 1.0, 8)[0]
    var_u = 1 / (2 * 0.1 * p.sum() * np.pi ** 2 * 8 * 63 / 12)
    assert crb[2] == pytest.approx(math.degrees(math.sqrt(var_u)) / math.cos(math.radians(20)), rel=0.005)


def test_detection_and_ml_estimation_reach_the_bound():
    w = W.OFDM(64, 16, 120e3)
    errs, crbs = [], []
    for trial in range(80):
        rng = np.random.default_rng(trial)
        s = _frame(w, "16qam", 1000 + trial)
        t = S.RadarTarget(40.0 + rng.uniform(0, 5), 12.0 + rng.uniform(-5, 5), rng.uniform(-30, 30), -5.0,
                          rng.uniform(0, 2 * np.pi))
        y = S.radar_echo(w, s, S.radar_paths([t], FC, 4), 1.0, rng=rng)
        rd = S.range_doppler(w, s, y, "matched", 1.0, fc=FC)
        cells = S.detect_targets(rd, 1e-5)
        assert len(cells) >= 1
        e = S.estimate_targets(w, s, y, rd, cells[:1], FC, 1.0)[0]
        errs.append([e.range - t.range, e.velocity - t.velocity, e.angle - t.angle])
        crbs.append(S.sensing_crb(w, s, [t], FC, 1.0, 4)[0])
        assert e.snr_db == pytest.approx(-5.0, abs=1.5)
    ratio = np.sqrt(np.mean(np.square(errs), axis=0) / np.mean(np.square(crbs), axis=0))
    assert np.all((ratio > 0.75) & (ratio < 1.3)), ratio


def test_processing_options():
    w = W.OFDM(64, 32, 120e3)
    s = _frame(w, "16qam", 3)
    near = S.RadarTarget(30.0, 15.0, 0.0, -10.0, 0.0)            # inside the prefix (78 m)
    y = S.radar_echo(w, s, S.radar_paths([near], FC), 1.0, rng=4)
    for proc in S.PROCESSING:
        rd = S.range_doppler(w, s, y, proc, 1.0, fc=FC, oversample=2, n_doppler=64)
        k, l_ = np.unravel_index(np.argmax(rd.power), rd.power.shape)
        assert abs(rd.range[l_] - 30.0) < S.C / (2 * w.sample_rate)
        assert abs(rd.velocity[k] - 15.0) < S.sensing_resolution(w, FC)["velocity_resolution"]
    # reciprocal filtering of 16QAM costs E|x|^2 E[1/|x|^2] = 1.889 (2.76 dB) of SNR
    on_grid = S.RadarTarget(3 * S.C / (2 * w.sample_rate), 0.0, 0.0, 0.0, 0.0)
    loss = []
    for f in range(10):
        s = _frame(w, "16qam", 50 + f)
        y = S.radar_echo(w, s, S.radar_paths([on_grid], FC), 0.0)
        snr = [S.range_doppler(w, s, y, p, 1.0).snr_db[16, 3] for p in ("cyclic", "reciprocal")]
        loss.append(snr[0] - snr[1])
    assert np.mean(loss) == pytest.approx(10 * np.log10(1.889), abs=0.15)
    with pytest.raises(ValueError):
        S.range_doppler(W.AFDM(16, 4, 120e3), _frame(W.AFDM(16, 4, 120e3)), np.zeros((1, 80)), "cyclic")


def test_static_clutter_removal():
    w = W.OFDM(64, 32, 120e3)
    s = _frame(w, "16qam", 7)
    tg = [S.RadarTarget(25.0, 0.0, 0.0, 10.0, 0.0), S.RadarTarget(33.3, 0.0, 0.0, 5.0, 2.0),
          S.RadarTarget(45.0, 20.0, 0.0, -10.0, 1.0)]
    y = S.radar_echo(w, s, S.radar_paths(tg, FC), 1.0, rng=8)
    # a zero-Doppler notch on the map works with the reciprocal filter (static echoes repeat exactly)
    rd = S.range_doppler(w, s, y, "reciprocal", 1.0, fc=FC, mti=True)
    l0 = np.argmin(np.abs(rd.range - 25.0))
    k0 = np.argmin(np.abs(rd.velocity))
    assert rd.snr_db[k0, l0] < 10.0                                   # 10 dB per sample + 33 dB gain gone
    # remove_static cancels static echoes and their data sidelobes for the matched filter too
    yc, h = S.remove_static(w, s, y)
    assert h.shape == (1, 64 + 33)
    clean = S.radar_echo(w, s, S.radar_paths(tg[2:], FC), 0.0)
    resid = yc - clean
    assert np.mean(np.abs(resid) ** 2) == pytest.approx(1.0, rel=0.03)  # only noise is left
    rd = S.range_doppler(w, s, yc, "matched", 1.0, fc=FC)
    est = S.estimate_targets(w, s, yc, rd, S.detect_targets(rd, 1e-5), FC, 1.0)
    assert len(est) == 1 and abs(est[0].range - 45.0) < 1.5 and abs(est[0].velocity - 20.0) < 3


def test_isac_channel_target_is_detected():
    from propagon.antenna import AntennaArray
    from propagon.isac import ISACSimulation, SensingNode, SensingTarget

    w = W.OFDM(256, 16, 120e3)
    sim = ISACSimulation("UMi", FC, seed=1)
    trp = SensingNode([0, 0, 10.0], "trp", array=AntennaArray.omni("V"))
    car = SensingTarget([20.0, 5.0, 0], "vehicle", velocity=(-15.0, 0, 0))
    ch = sim.run(trp, None, [car], background=False)
    paths, comp = S.isac_paths(ch, tx_power_dbm=40.0, noise_dbm=S.thermal_noise_dbm(w.sample_rate, 7.0))
    assert np.all(comp == 0) and paths.n_paths == ch.n_paths
    s = _frame(w, "qpsk", 2)
    y = S.radar_echo(w, s, paths, 1.0, rng=3)
    rd = S.range_doppler(w, s, y, "matched", 1.0, fc=FC, max_range=200.0)
    est = S.estimate_targets(w, s, y, rd, S.detect_targets(rd, 1e-6), FC, 1.0)
    i = np.argmax(np.abs(paths.gain[0]))
    assert any(abs(e.range - S.C * ch.delays[i] / 2) < 1.0 and abs(e.doppler - ch.doppler[i]) < 300 for e in est)


def test_run_sensing():
    wfs = [W.OFDM(64, 16, 120e3), W.AFDM(64, 16, 120e3)]
    tg = [S.RadarTarget(60.0, 15.0, 0.0, -5.0), S.RadarTarget(150.0, -25.0, 0.0, -12.0)]
    res = S.run_sensing(wfs, tg, [-30.0, 0.0], FC, "16qam", 1, "matched", 6, rng=1)
    for r in res.values():
        assert r.pd.shape == (2, 2) and r.rmse.shape == (2, 2, 3)
        assert np.all(r.pd[1] == 1.0) and np.all(r.pd[0] == 0.0)
        assert np.all(r.rmse[1, :, 0] < 3 * r.crb[1, :, 0])
        assert r.bits == r.waveform.n * 4
    res = S.run_sensing(wfs, tg[:1], [0.0], FC, "qpsk", 1, "cyclic", 2, rng=1)
    assert res["AFDM"].processing == "skipped" and res["OFDM"].pd[0, 0] == 1.0


def test_likelihood_ratio_validation_removes_sidelobe_detections():
    # one target detected twice (its peak and a cell beside it): both refine onto the same echo,
    # the joint fit splits the amplitude, and the test keeps only one of them
    w = W.OFDM(64, 16, 120e3)
    s = _frame(w, "qpsk", 3)
    t = S.RadarTarget(50.0, 10.0, 0.0, 0.0, 0.3)
    y = S.radar_echo(w, s, S.radar_paths([t], FC), 1.0, rng=4)
    rd = S.range_doppler(w, s, y, "matched", 1.0, fc=FC)
    k, l_ = S.detect_targets(rd, 1e-5)[0]
    cells = [(k, l_), (k, l_ + 1)]
    assert len(S.estimate_targets(w, s, y, rd, cells, FC, 1.0)) == 2
    est = S.estimate_targets(w, s, y, rd, cells, FC, 1.0, p_fa=1e-5)
    assert len(est) == 1 and est[0].range == pytest.approx(50.0, abs=1.0)
    assert est[0].snr_db == pytest.approx(0.0, abs=0.5)
    # weak targets beside a strong one stay; the data sidelobes' detections do not (20 frames)
    tg = [S.RadarTarget(42.0, -15.0, 20.0, -8.0), S.RadarTarget(70.0, 8.0, -10.0, -14.0),
          S.RadarTarget(160.0, 30.0, 35.0, -16.0)]
    res = S.run_sensing([W.OFDM(256, 32, 120e3), W.AFDM(256, 32, 120e3)], tg, None, FC, "qpsk", 4, "matched", 20,
                        rng=5)
    for r in res.values():
        assert np.all(r.pd[0] == 1.0) and r.false_alarms[0] <= 0.15
