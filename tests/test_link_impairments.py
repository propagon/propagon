"""Link 1.4 (Link 2.0 module 4): hardware impairments."""
import math

import numpy as np
import pytest

import propagon.link as L
from propagon.link import impairments as I


def _welch(phi, fs, nseg=4096):
    w = np.hanning(nseg)
    phi = np.atleast_2d(phi)
    n = phi.shape[1] - phi.shape[1] % nseg
    segs = phi[:, :n].reshape(phi.shape[0], -1, nseg) * w
    P = np.mean(np.abs(np.fft.fft(segs, axis=-1)) ** 2, axis=(0, 1)) / (fs * np.sum(w ** 2))
    return np.fft.fftfreq(nseg, 1 / fs), P


def _ofdm(car, n_slots=1, scheme="16QAM", rng=0, window=0):
    rng = np.random.default_rng(rng)
    g = L.resource_grid(car, n_slots)[0]
    q = L.bits_per_symbol(scheme)
    g[:] = L.modulate(rng.integers(0, 2, g.size * q), scheme).reshape(g.shape)
    return g, L.ofdm_modulate(g, car, window=window)


# --- extracted tables -------------------------------------------------------------------------
def test_tables_extracted():
    t = L.tables.impairment_tables()
    ex1 = t["phase_noise"]["tr38803"]["ex1"]
    assert sorted(ex1) == ["29.55", "45", "70"]
    ex2 = t["phase_noise"]["tr38803"]["ex2"]
    assert ex2["ue"]["loop_bw_hz"] == 187e3 and ex2["bs"]["loop_bw_hz"] == 112e3
    assert set(I.pa_models()) == {"2.1GHz-GaAs", "2.1GHz-GaN", "28GHz-CMOS", "28GHz-GaN"}
    for m in I.pa_models().values():
        a = I._cv(m["memoryless"]["a"])
        assert abs(abs(a[0]) - 1) < 0.01
    r = I.requirements()
    assert r["ts38104"]["evm_percent"]["64qam"] == 8.0 and r["ts38104"]["evm_percent"]["256qam"] == 3.5
    assert r["ts38104"]["aclr_db"]["limit"] == 45.0 and r["ts38104"]["frequency_error_ppm"]["wide_area"] == 0.05
    assert r["ts38101_1"]["frequency_error_ppm"] == 0.1 and r["ts38101_1"]["aclr_db"]["pc3"] == 30.0
    assert [v["db"] for v in r["ts38101_1"]["iq_image"]] == [-28.0, -25.0]
    assert I.evm_limit("64QAM") == 8.0 and I.evm_limit("1024QAM", fc=3.5e9) == 2.5
    assert I.evm_limit("1024QAM", fc=6e9) == 2.8 and I.evm_limit("pi/2-BPSK", "ue") == 30.0
    assert I.evm_limit("256QAM", fc=28e9) == 3.5
    w = I.evm_window(L.Carrier(n_rb=51, scs_khz=30, nfft=1024))
    assert (w["w"], w["cp_table"], w["table"]) == (28, 72, "B.5.2-2")
    assert I.evm_window(L.Carrier(n_rb=51, scs_khz=30, nfft=2048))["w"] == 56


# --- phase noise --------------------------------------------------------------------------------
def test_phase_noise_psd_matches_the_reports():
    ex1 = I.PhaseNoise.from_3gpp("38.803-ex1", 29.55e9)
    assert abs(ex1.psd_db(1e9) - (-140)) < 1.0                       # the model's noise floor
    ex1b = I.PhaseNoise.from_3gpp("38.803-ex1", 35e9)               # nearest set, 20 log10 f scaling
    assert np.allclose(ex1b.psd_db([1e4, 1e6]) - ex1.psd_db([1e4, 1e6]), 20 * math.log10(35 / 29.55))
    assert "70 GHz" in I.PhaseNoise.from_3gpp("38.803-ex1", 60e9).name
    ue = I.PhaseNoise.from_3gpp("38.803-ex2", 30e9, "ue")
    bs = I.PhaseNoise.from_3gpp("38.803-ex2", 30e9, "bs")
    assert abs(ue.psd_db(1e6) + 98.4) < 0.3 and abs(bs.psd_db(1e6) + 112.7) < 0.3
    assert -114 <= bs.psd_db(1e6) <= -93 and -114 <= ue.psd_db(1e6) <= -93
    s2 = I.PhaseNoise.from_3gpp("38.808-set2", 70e9)
    assert abs(s2.psd_db(1e3) + 61.2) < 0.5
    s1u, s1b = I.PhaseNoise.from_3gpp("38.808-set1", 28e9, "ue"), I.PhaseNoise.from_3gpp("38.808-set1", 28e9, "bs")
    assert np.allclose(s1u.psd_db([1e4, 1e7]) - s1b.psd_db([1e4, 1e7]), 5.0)   # UE degradation 5 dB
    w = I.PhaseNoise.wiener(100e3)
    assert abs(w.psd_db(1e6) - 10 * math.log10(100e3 / (2 * math.pi * 1e12))) < 1e-9


def test_phase_noise_generation():
    fs, n = 491.52e6, 1 << 17
    pn = I.PhaseNoise.from_3gpp("38.803-ex2", 30e9, "ue")
    phi = pn.generate(n, fs, rng=1, size=4)
    assert phi.shape == (4, n)
    f, P = _welch(phi, fs)
    for fo in (1e6, 1e7, 1e8):
        sel = (f > fo / 1.2) & (f < fo * 1.2)
        assert abs(10 * np.log10(P[sel].mean()) - np.mean(pn.psd_db(f[sel]))) < 1.0
    beta = 50e3                                     # Wiener: increments of variance 2 pi beta / fs
    d = np.diff(I.PhaseNoise.wiener(beta).generate(200000, 30.72e6, rng=2))
    assert abs(np.var(d) / (2 * math.pi * beta / 30.72e6) - 1) < 0.02


def test_phase_noise_evm_theory_matches_ofdm():
    pn = I.PhaseNoise.from_3gpp("38.808-set2", 70e9)
    car = L.Carrier(n_rb=66, scs_khz=120, nfft=1024)
    th = I.phase_noise_evm(pn, 120e3, car.sample_rate)
    rng = np.random.default_rng(3)
    e_no, e_cpe = [], []
    idx = [s for s in range(14) if s != 2]
    for _ in range(12):
        g, x = _ofdm(car, rng=rng)
        Y = L.ofdm_demodulate(x * np.exp(1j * pn.generate(x.size, car.sample_rate, rng=rng)), car, 1)
        Z = Y * np.exp(-1j * np.angle(np.vdot(g[:, 2], Y[:, 2])))
        e_no.append(np.sum(np.abs(Z[:, idx] - g[:, idx]) ** 2) / np.sum(np.abs(g[:, idx]) ** 2))
        Z = Y * np.exp(-1j * np.angle(np.sum(np.conj(g) * Y, axis=0)))
        e_cpe.append(np.sum(np.abs(Z[:, idx] - g[:, idx]) ** 2) / np.sum(np.abs(g[:, idx]) ** 2))
    assert abs(100 * math.sqrt(np.mean(e_cpe)) / th["evm_cpe_corrected"] - 1) < 0.1
    assert abs(100 * math.sqrt(np.mean(e_no)) / th["evm_no_tracking"] - 1) < 0.2
    assert th["evm_no_tracking"] > th["evm_cpe_corrected"]


# --- power amplifier --------------------------------------------------------------------------
def test_pa_models_compression_and_normalisation():
    comp = {"2.1GHz-GaAs": -1.05, "2.1GHz-GaN": -1.71, "28GHz-CMOS": -3.05, "28GHz-GaN": -1.75}   # at |x| = 0.8
    for name, c in comp.items():
        for memory in (False, True):
            pa = I.PowerAmplifier(name, memory=memory)
            g = pa.gain(np.array([1e-4, 0.8]))
            assert abs(20 * np.log10(abs(g[1] / g[0])) - c) < 0.15
            _, out, ph = pa.am_am_pm()
            assert abs(ph[0]) < 1e-9 and np.all(np.diff(out) >= -1e-12)          # saturates, never folds back
            assert I._saturation(name, memory) > 0.9
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=4096)
    _, x = _ofdm(car, scheme="64QAM", window=72)
    e = []
    for ibo in (6, 9, 12):
        y = I.PowerAmplifier("28GHz-CMOS", backoff_db=ibo)(x)
        assert np.mean(np.abs(y) ** 2) == pytest.approx(np.mean(np.abs(x) ** 2), rel=1e-9)
        assert abs(np.angle(np.vdot(x, y))) < 1e-9
        e.append(L.evm(x, y))
    assert e[0] > e[1] > e[2]
    ym = I.PowerAmplifier("2.1GHz-GaN", memory=True, backoff_db=12)(x, car.sample_rate)
    yl = I.PowerAmplifier("2.1GHz-GaN", backoff_db=12)(x)
    assert L.evm(yl, ym) < 5
    with pytest.raises(ValueError):
        I.PowerAmplifier("2.1GHz-GaN", memory=True)(x)
    with pytest.raises(ValueError):
        I.PowerAmplifier("saleh")
    rapp = I.PowerAmplifier("rapp", params={"p": 2})
    assert abs(rapp.gain(np.array([2.0]))[0] * 2 - 1 / (1 + 2 ** -4) ** 0.25) < 1e-12


def test_aclr_and_dpd():
    car = L.Carrier(bandwidth_mhz=20, scs_khz=30, nfft=4096)
    _, x = _ofdm(car, n_slots=2, scheme="64QAM", window=72)
    ideal = I.aclr(x, car)
    assert sorted(ideal["aclr_db"]) == sorted(["-40", "-20", "+20", "+40"]) and ideal["worst_db"] > 60
    assert ideal["limit_db"] == 45.0
    worst = [I.aclr(I.PowerAmplifier("2.1GHz-GaN", backoff_db=b)(x), car)["worst_db"] for b in (6, 9, 12)]
    assert worst[0] < worst[1] < worst[2] < 45
    dpd = I.aclr(I.PowerAmplifier("2.1GHz-GaN", backoff_db=12, dpd=True)(x), car)["worst_db"]
    assert dpd > worst[2] + 10 and dpd > 45
    assert I.aclr(x, car, fc=28e9)["limit_db"] == 28.0 and I.aclr(x, car, side="ue")["limit_db"] == 30.0
    with pytest.raises(ValueError):
        I.aclr(x[::4], L.Carrier(bandwidth_mhz=20, scs_khz=30, nfft=1024))


# --- IQ, LO leakage, converters -----------------------------------------------------------------
def test_iq_imbalance_and_compensation():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(100000) + 1j * rng.standard_normal(100000)) / math.sqrt(2)
    A = np.stack([x, np.conj(x)], 1)
    for amp, ph in ((0.5, 3.0), (1.0, 5.0)):
        y = I.iq_imbalance(x, amp, ph)
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        assert 10 * np.log10(abs(c[0]) ** 2 / abs(c[1]) ** 2) == pytest.approx(I.image_rejection_db(amp, ph), abs=1e-6)
        z, _ = I.iq_compensate(y)
        cz = np.linalg.lstsq(A, z, rcond=None)[0]
        assert 10 * np.log10(abs(cz[0]) ** 2 / abs(cz[1]) ** 2) > 45
    assert I.image_rejection_db(0, 0) == math.inf
    y = I.lo_leakage(x, -25)
    assert 10 * np.log10(abs(np.mean(y - x)) ** 2 / np.mean(np.abs(x) ** 2)) == pytest.approx(-25)


def test_quantizer_matches_max_and_bussgang():
    q1 = I.quantizer_sndr(1)
    assert q1["mse"] == pytest.approx(1 - 2 / math.pi, abs=1e-9)
    assert q1["sndr_db"] == pytest.approx(10 * math.log10((2 / math.pi) / (1 - 2 / math.pi)), abs=1e-6)
    assert I.quantizer_sndr(2)["mse"] == pytest.approx(0.1188, abs=2e-4)       # Max (1960), uniform
    assert I.quantizer_sndr(3)["mse"] == pytest.approx(0.03744, abs=1e-4)
    assert I.optimal_clip(3) / 4 == pytest.approx(0.586, abs=1e-3)               # step size
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(200000) + 1j * rng.standard_normal(200000)) / math.sqrt(2)
    for b in (1, 3, 6):
        q = I.quantize(x, b)
        g = np.vdot(x, q) / np.vdot(x, x)
        sndr = 10 * np.log10(abs(g) ** 2 * np.mean(np.abs(x) ** 2) / np.mean(np.abs(q - g * x) ** 2))
        assert sndr == pytest.approx(I.quantizer_sndr(b)["sndr_db"], abs=0.15)
    assert len(np.unique(I.quantize(x, 2).real)) == 4


# --- frequency, clock and timing ----------------------------------------------------------------
def test_frequency_and_clock_offsets():
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=1024)
    g, x = _ofdm(car, n_slots=2)
    for eps in (0.02, 0.1):
        Y = L.ofdm_demodulate(I.frequency_offset(x, eps * car.scs, car.sample_rate), car, 2)
        Z = Y * np.exp(-1j * np.angle(np.sum(np.conj(g) * Y, axis=0)))[None]
        assert L.evm(g, Z) == pytest.approx(100 * math.sqrt(1 - np.sinc(eps) ** 2), rel=0.03)
        assert I.cfo_estimate(I.frequency_offset(x, eps * car.scs, car.sample_rate), car, 2) == pytest.approx(
            [eps * car.scs] * 2, rel=1e-6)
    y, fo = I.correct_cfo(I.frequency_offset(x, 1500.0, car.sample_rate), car, 2)
    assert np.allclose(fo, 1500.0) and L.evm(g, L.ofdm_demodulate(y, car, 2)) < 1e-6
    ppm = 200.0                                        # clock: phase slope across subcarriers
    Y = L.ofdm_demodulate(I.resample(x, ppm=ppm), car, 2)
    st, cps = car.symbol_starts(2), car.cp_lengths(2)
    k = np.arange(car.n_sc)
    for s in (5, 20):
        slope = np.polyfit(k, np.unwrap(np.angle(Y[:, s] * np.conj(g[:, s]))), 1)[0]
        centre = st[s] + round(0.75 * cps[s]) + car.nfft / 2
        assert slope == pytest.approx(2 * math.pi * centre * ppm * 1e-6 / car.nfft, rel=0.05)
    assert np.allclose(I.resample(x, delay=0.0), x)
    assert np.allclose(I.resample(x, delay=-3.0)[3:-40], x[6:-37], atol=1e-2 * np.abs(x).max())


# --- EVM measurement and phase tracking ---------------------------------------------------------
def _pdsch_slots(car, ch, n_slots, scheme="64QAM", rng=5):
    rng = np.random.default_rng(rng)
    grids = []
    for s in range(n_slots):
        sg = L.slot_grid(car, ch, slot=s)
        q = L.bits_per_symbol(scheme)
        grids.append(sg.map(L.modulate(rng.integers(0, 2, sg.n_data_re * q), scheme)[None])[0])
    return L.slot_grid(car, ch), np.concatenate(grids, axis=1)


def test_measure_evm_annex_b():
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=1024)
    sg, ideal = _pdsch_slots(car, L.SharedChannel(), 4)
    x = L.ofdm_modulate(ideal, car)
    assert L.measure_evm(x, car, sg, ideal).evm < 1e-6
    rng = np.random.default_rng(2)
    n0 = np.mean(np.abs(x) ** 2) * 10 ** -3 * car.nfft / car.n_sc               # 30 dB per RE
    r = L.measure_evm(x + math.sqrt(n0 / 2) * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)),
                      car, sg, ideal)
    assert r.evm == pytest.approx(100 * 10 ** -1.5, rel=0.05)
    r = L.measure_evm(I.frequency_offset(x, 350.0, car.sample_rate), car, sg, ideal)
    assert r.evm < 1e-6 and np.allclose(r.frequency_offset_hz, 350.0)
    assert L.measure_evm(L.ofdm_modulate(ideal, car, window=16), car, sg, ideal).evm < 0.05
    r = L.measure_evm(L.ofdm_modulate(ideal, car, window=36), car, sg, ideal)   # ramp reaches the window
    assert r.evm_low > 1 and r.evm_high < 0.05 and r.evm == r.evm_low
    pa = I.PowerAmplifier("28GHz-CMOS", backoff_db=10)
    xw = L.ofdm_modulate(ideal, car, window=16)
    assert 4 < L.measure_evm(pa(xw), car, sg, ideal).evm < L.evm(xw, pa(xw))       # in-band only


def test_ptrs_phase_recovers_common_phase():
    car = L.Carrier(n_rb=24, scs_khz=120)
    ch = L.SharedChannel(ptrs=L.PTRSConfig(time_density=1, frequency_density=2))
    sg, grid = _pdsch_slots(car, ch, 1)
    phase = np.linspace(0, 0.8, 14) ** 2
    y = (grid * np.exp(1j * phase)[None])[None]
    H = np.ones((14, car.n_sc, 1, 1), complex)
    est = L.ptrs_phase(y, H, sg)
    meas = sorted(set(sg.dmrs_symbols) | set(sg.ptrs_symbols))
    assert np.allclose(est[meas], phase[meas], atol=1e-9)
    assert np.allclose(L.correct_phase(y, est)[0][:, meas], grid[:, meas])
    with pytest.raises(ValueError):
        L.ptrs_phase(y, H, L.slot_grid(car, L.SharedChannel()))


# --- the chain and the coded link ----------------------------------------------------------------
def test_impairments_chain():
    imp = L.Impairments(fc=28e9, tx_phase_noise="38.803-ex2", rx_phase_noise="38.803-ex2")
    assert "BS" in imp._tx_pn.name and "UE" in imp._rx_pn.name
    up = L.Impairments(fc=28e9, tx_phase_noise="38.803-ex2", rx_phase_noise="38.803-ex2", uplink=True)
    assert "UE" in up._tx_pn.name and "BS" in up._rx_pn.name
    assert L.Impairments(fc=28e9, frequency_error_ppm=0.1, cfo_hz=100).carrier_offset_hz == pytest.approx(2900)
    x = np.random.default_rng(0).standard_normal((2, 1000)) + 0j
    assert np.allclose(L.Impairments().transmit(x, 1e6), x) and np.allclose(L.Impairments().receive(x, 1e6), x)
    y = L.Impairments(tx_phase_noise="38.803-ex2", lo="common").transmit(x, 122.88e6, rng=1)
    assert np.allclose(np.angle(y[0] / x[0]), np.angle(y[1] / x[1]))
    y = L.Impairments(tx_phase_noise="38.803-ex2", lo="independent").transmit(x, 122.88e6, rng=1)
    assert not np.allclose(np.angle(y[0] / x[0]), np.angle(y[1] / x[1]))
    with pytest.raises(ValueError):
        L.Impairments(lo="shared")


def test_run_coded_with_impairments():
    car = L.Carrier(n_rb=24, scs_khz=120)
    ch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0), ptrs=L.PTRSConfig(time_density=1))
    kw = {"mcs_index": 27, "table": "qam64", "snr_db": (26, 32), "n_blocks": 10, "pdsch": ch, "estimator": "ls",
          "rng": 1}
    base = L.run_coded(car, domain="time", **kw)
    same = L.run_coded(car, impairments=L.Impairments(), **kw)
    assert np.array_equal(base.bler, same.bler) and np.allclose(base.raw_ber, same.raw_ber)
    imp = L.Impairments(fc=70e9, tx_phase_noise="38.808-set2", rx_phase_noise="38.808-set2")
    pn = {**kw, "mcs_index": 20, "snr_db": (20, 26, 32)}
    off = L.run_coded(car, impairments=imp, **pn)
    on = L.run_coded(car, impairments=imp, phase_tracking="ptrs", **pn)
    assert np.all(on.raw_ber < 0.85 * off.raw_ber) and on.bler.sum() < off.bler.sum()
    cfo = L.Impairments(fc=28e9, frequency_error_ppm=0.1)
    assert L.run_coded(car, impairments=cfo, **kw).bler[-1] == 1
    assert L.run_coded(car, impairments=cfo, phase_tracking="cfo", **kw).bler[-1] == 0
    with pytest.raises(ValueError):
        L.run_coded(car, phase_tracking="ptrs", **{**kw, "pdsch": L.SharedChannel()})
    with pytest.raises(ValueError):
        L.run_coded(car, phase_tracking="pll", **kw)
