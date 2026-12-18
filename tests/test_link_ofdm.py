"""Propagon Link module 1: NR modulation and OFDM (TS 38.211 Clauses 4, 5.1, 5.3.1)."""
import numpy as np
import pytest

from propagon import cdl
from propagon import link as L


def test_bandwidth_tables_38104():
    assert L.n_rb(100, 30) == 273
    assert L.n_rb(20, 15) == 106
    assert L.n_rb(5, 30) == 11
    assert L.n_rb(400, 120) == 264
    assert L.n_rb(100, 120, fr="FR2-2") == 66
    assert L.n_rb(2000, 960) == 148
    with pytest.raises(ValueError):
        L.n_rb(100, 15)


@pytest.mark.parametrize("mu", range(7))
def test_cp_lengths_fill_subframe(mu):
    c = L.Carrier(n_rb=11, scs_khz=15 * 2 ** mu, nfft=1024)
    # 1 ms per subframe exactly, two long-CP symbols per subframe (l = 0 and 7 * 2^mu)
    assert c.slot_samples(c.slots_per_subframe) == round(1e-3 * c.sample_rate)
    cps = c.cp_lengths(c.slots_per_subframe)
    long = np.flatnonzero(cps > cps.min())
    assert list(long) == [0, 7 * 2 ** mu]
    assert cps.min() * 2048 == 144 * c.nfft
    # half subframes are 0.5 ms each
    half = c.symbols_per_subframe // 2
    assert np.sum(cps[:half] + c.nfft) == round(0.5e-3 * c.sample_rate)


def test_extended_cp():
    c = L.Carrier(n_rb=24, scs_khz=60, cp="extended", nfft=512)
    assert c.symbols_per_slot == 12
    assert set(c.cp_lengths(4).tolist()) == {128}
    assert c.slot_samples(4) == round(1e-3 * c.sample_rate)
    with pytest.raises(ValueError):
        L.Carrier(n_rb=24, scs_khz=30, cp="extended")


def test_default_fft_size():
    assert L.Carrier(n_rb=273, scs_khz=30).nfft == 4096
    assert L.Carrier(n_rb=106, scs_khz=15).nfft == 2048
    assert L.Carrier(bandwidth_mhz=100, scs_khz=30).sample_rate == 122.88e6


def test_modulation_matches_38211_formulas():
    rng = np.random.default_rng(0)
    # 64QAM, Clause 5.1.5, written out
    b = rng.integers(0, 2, 6 * 50)
    B = b.reshape(-1, 6)
    s = 1 - 2 * B
    ref = (s[:, 0] * (4 - s[:, 2] * (2 - s[:, 4])) + 1j * s[:, 1] * (4 - s[:, 3] * (2 - s[:, 5]))) / np.sqrt(42)
    assert np.allclose(L.modulate(b, "64qam"), ref)
    # 1024QAM, Clause 5.1.7
    b = rng.integers(0, 2, 10 * 50)
    s = 1 - 2 * b.reshape(-1, 10)
    re = s[:, 0] * (16 - s[:, 2] * (8 - s[:, 4] * (4 - s[:, 6] * (2 - s[:, 8]))))
    im = s[:, 1] * (16 - s[:, 3] * (8 - s[:, 5] * (4 - s[:, 7] * (2 - s[:, 9]))))
    assert np.allclose(L.modulate(b, "1024qam"), (re + 1j * im) / np.sqrt(682))
    # pi/2-BPSK, Clause 5.1.1: odd symbols rotated by 90 degrees
    d = L.modulate([0, 0, 1, 1], "pi/2-bpsk") * np.sqrt(2)
    assert np.allclose(d, [1 + 1j, 1j * (1 + 1j), -1 - 1j, -1j * (1 + 1j)])
    assert np.allclose(L.modulate([0, 1], "qpsk") * np.sqrt(2), [1 - 1j])


@pytest.mark.parametrize("scheme", list(L.BITS))
def test_unit_energy_and_gray(scheme):
    p, lab = L.constellation(scheme)
    assert np.isclose(np.mean(np.abs(p) ** 2), 1.0)
    if L.BITS[scheme] >= 4:
        # Gray: nearest neighbours differ in exactly one bit
        d = np.abs(p[:, None] - p[None])
        dmin = d[d > 1e-9].min()
        nb = np.isclose(d, dmin)
        ham = (lab[:, None, :] != lab[None, :, :]).sum(-1)
        assert np.all(ham[nb] == 1)


@pytest.mark.parametrize("scheme", list(L.BITS))
def test_demapper_noiseless_and_exact_vs_maxlog(scheme):
    rng = np.random.default_rng(1)
    b = L.random_bits(L.BITS[scheme] * 400, rng)
    x = L.modulate(b, scheme)
    assert np.array_equal(L.hard_decision(x, scheme), b)
    snr = 3.0 * L.BITS[scheme] + 6
    y = L.awgn(x, snr, rng=rng)
    le = L.demodulate(y, scheme, 10 ** (-snr / 10), "exact")
    lm = L.demodulate(y, scheme, 10 ** (-snr / 10), "maxlog")
    assert np.mean(np.sign(le) == np.sign(lm)) > 0.995
    big = np.abs(lm) > 5                                  # max-log is tight for reliable bits
    assert np.allclose(le[big], lm[big], rtol=0.1, atol=0.5)


def test_exact_llr_is_calibrated():
    # E[1 / (1 + e^|LLR|)] equals the bit error rate for well-calibrated LLRs
    rng = np.random.default_rng(2)
    b = L.random_bits(4 * 40000, rng)
    snr = 8.0
    y = L.awgn(L.modulate(b, "16qam"), snr, rng=rng)
    llr = L.demodulate(y, "16qam", 10 ** (-snr / 10))
    pe = np.mean(1 / (1 + np.exp(np.abs(llr))))
    assert abs(pe - np.mean((llr < 0) != b)) < 0.004


def test_theory_curves():
    assert np.isclose(L.ber_awgn("qpsk", 10.0), 0.5 * __import__("math").erfc(np.sqrt(10 / 2)))
    # Gray QAM BER is about SER / log2 M at high SNR
    for s, snr in (("16qam", 18.0), ("64qam", 24.0), ("256qam", 30.0)):
        ratio = L.ber_awgn(s, snr) * L.BITS[s] / L.ser_awgn(s, snr)
        assert 0.95 < ratio < 1.05
    # Rayleigh BPSK closed form
    g = 10 ** (np.array([0, 10, 20]) / 10)
    ref = 0.5 * (1 - np.sqrt(g / (1 + g)))
    assert np.allclose(L.ber_rayleigh("bpsk", [0, 10, 20]), ref, rtol=2e-3)


@pytest.mark.parametrize("scheme", ["qpsk", "16qam", "256qam"])
def test_awgn_ber_matches_theory_through_ofdm(scheme):
    c = L.Carrier(n_rb=52, scs_khz=30)
    snr = {"qpsk": 7.0, "16qam": 14.0, "256qam": 26.0}[scheme]
    r = L.run_uncoded(c, scheme, [snr], n_slots=2, domain="time", rng=3)
    th = r.reference["awgn"][0]
    n = r.bits[0]
    assert abs(r.ber[0] - th) < 4 * np.sqrt(th / n) + 2e-4


def test_ofdm_round_trip_and_window():
    c = L.Carrier(n_rb=24, scs_khz=30)
    rng = np.random.default_rng(4)
    g = L.modulate(L.random_bits(c.n_sc * 28 * 4, rng), "16qam").reshape(1, c.n_sc, 28, order="F")
    for w in (0, 8):
        x = L.ofdm_modulate(g, c, window=w)
        assert x.shape == (1, c.slot_samples(2))
        assert np.allclose(L.ofdm_demodulate(x, c, 2), g, atol=1e-10)
        assert np.isclose(np.mean(np.abs(x) ** 2), c.n_sc / c.nfft, rtol=0.05)
    # WOLA lowers out-of-band emission
    x0 = L.ofdm_modulate(g, c, window=0)[0]
    x1 = L.ofdm_modulate(g, c, window=16)[0]
    f, p0 = L.psd(x0, c.sample_rate, 512)
    _, p1 = L.psd(x1, c.sample_rate, 512)
    oob = np.abs(f) > 0.6 * c.occupied_bandwidth
    assert np.mean(p1[oob]) < np.mean(p0[oob]) - 6
    with pytest.raises(ValueError):
        L.ofdm_modulate(g, c, window=10_000)


def test_timing_inside_cp_is_one_tap():
    c = L.Carrier(n_rb=24, scs_khz=30)
    rng = np.random.default_rng(5)
    g = L.modulate(L.random_bits(c.n_sc * 14 * 2, rng), "qpsk").reshape(1, c.n_sc, 14, order="F")
    x = L.ofdm_modulate(g, c)
    for off in (-20, 0, 5):
        y = L.ofdm_demodulate(x, c, 1, timing_offset=off)
        assert np.allclose(y, g, atol=1e-10)


def test_time_and_frequency_channels_agree_when_static():
    c = L.Carrier(n_rb=24, scs_khz=30)
    tdl = cdl.TDL.from_3gpp("A", delay_spread=30e-9)
    ch = tdl.channel(fc=3.5e9, speed=0.0, times=L.channel_times(c, 2), rng=6)
    H = L.frequency_channel(ch, c, 2)
    rng = np.random.default_rng(6)
    g = L.modulate(L.random_bits(c.n_sc * 28 * 2, rng), "qpsk").reshape(1, c.n_sc, 28, order="F")
    y = L.ofdm_demodulate(L.apply_channel_time(L.ofdm_modulate(g, c), ch, c.sample_rate), c, 2)
    yf = L.apply_channel_freq(g, H)
    err = np.mean(np.abs(y - yf) ** 2) / np.mean(np.abs(yf) ** 2)
    assert 10 * np.log10(err) < -60


def test_doppler_ici_matches_theory():
    # pure frequency offset: ICI power (pi eps)^2 / 3; classical Doppler spectrum: (pi fd/scs)^2 / 6
    c = L.Carrier(n_rb=273, scs_khz=30)
    rng = np.random.default_rng(7)
    g = L.modulate(L.random_bits(c.n_sc * 14 * 2, rng), "qpsk").reshape(1, c.n_sc, 14, order="F")
    x = L.ofdm_modulate(g, c)
    tdl = cdl.TDL.from_3gpp("C", delay_spread=100e-9)
    t = L.channel_times(c, 1, per_sample=4)
    cfo = tdl.channel(fc=3.5e9, times=t, rng=0)
    cfo.coeff = np.exp(2j * np.pi * 1167.0 * t)[:, None, None, None]
    cfo.delays = np.zeros((t.size, 1))
    for ch, theory in [(cfo, (np.pi * 1167.0 / c.scs) ** 2 / 3)] + [
            (tdl.channel(fc=3.5e9, speed=100.0, times=t, rng=s), (np.pi * 100 * 3.5e9 / 299792458 / c.scs) ** 2 / 6)
            for s in range(3)]:
        yf = L.apply_channel_freq(g, L.frequency_channel(ch, c, 1))
        y = L.ofdm_demodulate(L.apply_channel_time(x, ch, c.sample_rate), c, 1)
        sir = np.mean(np.abs(y - yf) ** 2) / np.mean(np.abs(yf) ** 2)
        assert abs(10 * np.log10(sir / theory)) < 2.0


def test_simulation_channel_with_mrc():
    import propagon as pg
    c = L.Carrier(n_rb=24, scs_khz=30)
    dt = 1e-3 / 2 / 14
    v = 10.0
    sim = pg.Simulation("UMa", fc=3.5e9, seed=7)
    bs = pg.Transmitter(position=[0, 0, 25], array=pg.AntennaArray(rows=2, cols=1, polarization="V",
                        element="3gpp"), orientation=(0, 10, 0))
    tr = pg.Track.linear(start=[120, 40, 1.5], heading=90, distance=v * dt * 27, speed=v, spacing=v * dt)
    ch = sim.run(bs, pg.Receiver(tr, array=pg.AntennaArray(1, 2, "V", "omni")))
    r1 = L.run_uncoded(c, "16qam", [15], channel=ch, n_slots=2, rng=8)
    assert r1.ber[0] < 0.5 * r1.reference["rayleigh_flat"][0]   # two-antenna combining beats SISO fading
    rt = L.run_uncoded(c, "16qam", [15], channel=ch, n_slots=2, domain="time", rng=8)
    assert abs(rt.ber[0] - r1.ber[0]) < 0.01


def test_equalizers_mimo():
    rng = np.random.default_rng(9)
    S, K, R, U = 2, 12, 4, 2
    H = (rng.standard_normal((S, K, R, U)) + 1j * rng.standard_normal((S, K, R, U))) / np.sqrt(2)
    x = L.modulate(L.random_bits(2 * S * K * U, rng), "qpsk").reshape(U, K, S)
    y = np.einsum("skru,uks->rks", H, x)
    for m in ("zf", "mmse"):
        xh, var = L.equalize(y, H, 1e-9, m)
        assert np.allclose(xh, x, atol=1e-4)
        assert np.all(var < 1e-6)


def test_papr_ccdf():
    c = L.Carrier(n_rb=52, scs_khz=30)
    g = L.modulate(L.random_bits(c.n_sc * 28 * 2, 1), "qpsk").reshape(1, c.n_sc, 28, order="F")
    lv, cc = L.papr_ccdf(L.ofdm_modulate(g, c)[0], c)
    assert cc[0] == 1.0 and cc[-1] == 0.0
    assert 7 < lv[np.argmax(cc < 0.5)] < 11            # median OFDM PAPR ~ 8-10 dB
