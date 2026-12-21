"""Link 3.4: pulses, windows, resampling, spectra, discrete channels, the optical fibre and
constellations (NumPy)."""
import numpy as np
import pytest

from propagon.link import discrete as D, modulation as M, optical as O, pulse as P
from propagon.link.constellations import Constellation, awgn_bmd_rate, awgn_information


def test_rc_is_nyquist_and_rrc_cascade():
    rc = P.Filter.rc(16, 8, 0.25, normalize=False)
    t = rc.sampling_times
    on = np.isclose(t, np.round(t)) & (np.abs(t) > 0)
    assert np.allclose(rc.taps[on], 0, atol=1e-12) and np.isclose(rc.taps[t == 0][0], 1)
    rrc = P.Filter.rrc(32, 8, 0.25)
    assert rrc.isi() < 1e-4                                    # RRC * matched RRC is (nearly) Nyquist
    g = P.convolve(rrc.coefficients, rrc.coefficients[::-1], "same")
    ref = P.Filter.rc(32, 8, 0.25).coefficients
    assert np.max(np.abs(g / g.max() - ref / ref.max())) < 0.01


def test_rrc_singular_points_and_sinc():
    for beta in (0.25, 0.5, 1.0):
        t = np.array([1 / (4 * beta) - 1e-7, 1 / (4 * beta), 1 / (4 * beta) + 1e-7])
        v = P.rrc_pulse(t, beta)
        assert abs(v[1] - v[0]) < 1e-5 and abs(v[1] - v[2]) < 1e-5
        t = np.array([1 / (2 * beta) - 1e-7, 1 / (2 * beta), 1 / (2 * beta) + 1e-7])
        v = P.rc_pulse(t, beta)
        assert abs(v[1] - v[0]) < 1e-5
    assert np.allclose(P.rrc_pulse(np.linspace(-3, 3, 13), 0.0), np.sinc(np.linspace(-3, 3, 13)))


def test_convolve_resample_windows():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(100) + 1j * rng.standard_normal(100)
    h = rng.standard_normal(9)
    assert np.allclose(P.convolve(x, h), np.convolve(x, h))
    assert np.allclose(P.convolve(x, h, "same"), np.convolve(x, h, "same"))
    assert np.allclose(P.convolve(x, h, "valid"), np.convolve(x, h, "valid"))
    u = P.upsample(x, 4)
    assert u.shape == (400,) and np.allclose(P.downsample(u, 4, 0, 100), x)
    assert np.allclose(P.window("hann", 8)[0], 0) and np.isclose(P.window("hamming", 8)[0], 25 / 46 - 21 / 46)
    stop = []
    for w in (None, "hann"):                                    # a window lowers the far sidelobes of a short RRC
        f, H = P.Filter.rrc(4, 8, 0.22, window=w).response(4096)
        stop.append(np.sum(np.abs(H[np.abs(f) > 1]) ** 2) / np.sum(np.abs(H) ** 2))
    assert stop[1] < stop[0] / 100


def test_psd_and_aclr():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 256)) + 1j * rng.standard_normal((50, 256))
    f, p = P.empirical_psd(x)
    assert f.shape == (256,) and abs(p.mean() - 2) < 0.1        # white, E|x|^2 = 2
    rrc = P.Filter.rrc(32, 4, 0.1)
    s = rng.choice([-1, 1], (64, 512)) + 1j * rng.choice([-1, 1], (64, 512))
    tx = rrc(P.upsample(s, 4), "same")
    assert abs(10 * np.log10(P.empirical_aclr(tx, 4)) - 10 * np.log10(rrc.aclr())) < 1.5


def test_discrete_channels():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, 200_000)
    assert abs(np.mean(D.bsc(x, 0.1, rng) != x) - 0.1) < 0.003
    y = D.z_channel(x, 0.3, rng)
    assert np.all(y[x == 0] == 0) and abs(np.mean(y[x == 1] == 0) - 0.3) < 0.005
    y = D.bec(x, 0.2, rng)
    assert abs(np.mean(y == -1) - 0.2) < 0.003 and np.all(y[y != -1] == x[y != -1])
    xb = 2 * x - 1
    yb = D.bsc(xb, 0.1, rng, bipolar=True)
    assert set(np.unique(yb)) <= {-1, 1}
    l = D.bsc(x, 0.1, rng, llr=True)
    assert np.allclose(np.abs(l), np.log(9))
    l = D.bec(x, 0.2, rng, llr=True)
    assert set(np.unique(l)) <= {-100.0, 0.0, 100.0}
    assert np.isclose(D.bsc_capacity(0.11), 0.5, atol=0.001)
    c, q1 = D.bmc_capacity(0.0, 0.5)
    assert np.isclose(c, D.z_capacity(0.5)) and q1 < 0.5        # Z channel: send fewer ones
    assert np.isclose(D.bmc_information(0.1, 0.1), D.bsc_capacity(0.1))


def test_optical_invertible_and_lossless_energy():
    rng = np.random.default_rng(3)
    t, _ = O.time_frequency(2048, 1.0)
    x = np.sqrt(5e-3) * np.exp(-t ** 2 / 400) * (1 + 0.3 * rng.standard_normal(2048)) + 0j
    fib = O.SSFM(length=80, n_ssfm=200)
    y = fib(x)
    g = np.exp(0.046 * 80)
    assert np.max(np.abs(O.dbp(y * np.sqrt(g), fib, 1, steps_per_span=200) - x)) / np.abs(x).max() < 1e-10
    lossless = O.SSFM(length=80, n_ssfm=50, attenuation=False)
    assert np.isclose(np.sum(np.abs(lossless(x)) ** 2), np.sum(np.abs(x) ** 2))
    lin = O.SSFM(length=80, n_ssfm=3, nonlinearity=False, attenuation=False)
    assert np.allclose(O.cd_compensate(lin(x), -21.67, 80), x)
    x2 = np.stack([x, 0.5 * x])
    y2 = O.SSFM(length=80, n_ssfm=20, manakov=True)(x2)
    assert y2.shape == x2.shape
    assert np.isclose(O.beta2_from_dispersion(17.0), -21.68, atol=0.01)
    assert np.isclose(O.alpha_from_db(0.2), 0.0461, atol=1e-4)


def test_edfa_noise_power():
    rng = np.random.default_rng(4)
    a = O.EDFA(g=100.0, f=10 ** 0.5, dt=1e-12)
    n = a(np.zeros((400, 500)), rng)
    assert abs(n.var() / a.noise_power - 1) < 0.02
    amp = O.EDFA(g=np.exp(0.046 * 50), f=1.0)
    y = O.link(np.ones((200, 64)) * 1e-2, [O.SSFM(length=50, n_ssfm=5, nonlinearity=False)], [amp], n_spans=3, rng=rng)
    # each amplifier makes up its span's loss and adds its noise
    assert abs(np.mean(np.abs(y) ** 2) / (1e-4 + 3 * amp.noise_power) - 1) < 0.02


def test_constellation_matches_modulation_and_labels():
    rng = np.random.default_rng(5)
    for sch, q in (("qpsk", 2), ("16qam", 4), ("64qam", 6)):
        c = Constellation.from_scheme(sch)
        b = rng.integers(0, 2, (10, 60 * q))
        assert np.allclose(c.map(b), M.modulate(b.reshape(-1), sch).reshape(10, -1))
        y = c.map(b) + 0.2 * (rng.standard_normal((10, 60)) + 1j * rng.standard_normal((10, 60)))
        assert np.allclose(c.demap(y, 0.08), M.demodulate(y.reshape(-1), sch, 0.08).reshape(10, -1), atol=1e-9)
        assert np.allclose(c.demap(y, 0.08, "maxlog"), M.demodulate(y.reshape(-1), sch, 0.08, "maxlog").reshape(10, -1), atol=1e-9)
    p = Constellation.pam(2).points
    assert np.allclose(p * np.sqrt(5), [1, 3, -1, -3])         # first bit = sign, 38.211 axis order
    for c in (Constellation.psk(3), Constellation.apsk(), Constellation.pam(3)):
        assert np.isclose(np.mean(np.abs(c.points) ** 2), 1)
        d = np.abs(c.points[:, None] - c.points[None])
        assert np.all(d[~np.eye(c.M, dtype=bool)] > 1e-6)


def test_priors_and_shaping():
    rng = np.random.default_rng(6)
    c = Constellation.qam(4)
    b = rng.integers(0, 2, (1, 400))
    y = c.map(b) + 0.3 * (rng.standard_normal((1, 100)) + 1j * rng.standard_normal((1, 100)))
    prior = rng.normal(0, 1, b.shape)
    post = c.demap(y, 0.18, prior=prior)
    assert not np.allclose(post, c.demap(y, 0.18))
    c2 = Constellation(c.raw + 0.3, center=True, normalize=True)
    assert np.allclose(c2.points, c.points)


def test_awgn_information_and_bmd_rate():
    q = Constellation.qam(2)
    assert np.isclose(awgn_information(q, 30.0), 2, atol=1e-6)
    c = Constellation.qam(4)
    i, r = awgn_information(c, 10.0), awgn_bmd_rate(c, 10.0)
    assert r <= i + 1e-9 and i < np.log2(11)
    assert np.isclose(awgn_information(c, [5.0, 10.0])[1], i)
    # shaping: favouring the inner points raises the rate of 64-QAM at 12 dB above the uniform one
    c6 = Constellation.qam(6)
    e = np.abs(c6.points) ** 2
    pr = np.exp(-0.5 * e)
    pr /= pr.sum()
    shaped = Constellation(c6.points / np.sqrt(np.sum(pr * e)))
    assert awgn_bmd_rate(shaped, 12.0, probs=pr) > awgn_bmd_rate(c6, 12.0) + 0.05
