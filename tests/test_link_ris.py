"""Propagon Link 3.0 module 4: RIS-assisted links."""
import numpy as np
import pytest

from propagon.link import channel as _ch
from propagon.link import ris as R
from propagon.link.numerology import Carrier
from propagon.ris import RIS, ris_power_far_field

CAR = Carrier(n_rb=24, scs_khz=120)
TX = np.array([30.0, -20.0, 10.0])
RX = np.array([5.0, 4.0, 1.5])


def surface(n=32):
    return RIS(position=[0, 0, 3.0], rows=n, cols=n, fc=28e9)


def test_narrowband_matches_cascade():
    s = surface(16)
    rc = R.ris_channel(s, TX, RX, CAR, direct="los", direct_loss_db=10.0, scale=1.0)
    v = np.exp(2j * np.pi * np.random.default_rng(0).random(s.n_cells))
    s2 = surface(16)
    s2.phase = np.angle(v)
    g, _L = s2.cascade(TX[None], RX[None], s2.fc)
    d = np.linalg.norm(RX - TX)
    lam = 299_792_458.0 / s.fc
    hd = lam / (4 * np.pi * d) * 10 ** (-0.5) * np.exp(-2j * np.pi * d / lam)
    # at the carrier (f = 0) the response is the narrowband cascade plus the direct path, up to the
    # common delay reference (a phase that is the same for both terms)
    f0 = np.array([0.0])
    H = rc.direct_response(0, f0)[0, 0] + (rc.cascaded(0, f0) @ v)[0, 0]
    assert abs(H) == pytest.approx(abs(hd + g.sum()), rel=1e-9)
    assert rc.delays.min() >= 0 and rc.direct_delay[0] == 0.0             # the direct path arrives first


def test_far_field_gain_and_n_squared():
    gains = []
    for n in (16, 32):
        s = surface(n)
        rc = R.ris_channel(s, [80.0, 0, 3.0], [40.0, 0.5, 3.0], CAR, direct=None, scale=1.0)
        v = R.configure(rc)
        gains.append(rc.gain_db(v))
        if n == 16:   # normal incidence and reflection: Tang et al.'s closed form
            ff = 10 * np.log10(ris_power_far_field(s, 80.0, 40.0))
            assert gains[-1] == pytest.approx(ff, abs=0.2)
    assert gains[1] - gains[0] == pytest.approx(20 * np.log10(4), abs=0.3)  # 4x cells: 16x power


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_quantisation_loss(bits):
    rc = R.ris_channel(surface(32), TX, RX, CAR, direct=None, scale=1.0)
    v = R.configure(rc)
    lv = np.exp(2j * np.pi * np.arange(2 ** bits) / 2 ** bits)
    vq = R.configure(rc, bits=bits)
    assert np.all(np.min(np.abs(vq[:, None] - lv[None]), axis=1) < 1e-12)  # on the levels
    loss = rc.gain_db(v) - rc.gain_db(vq)
    assert loss == pytest.approx(float(R.quantisation_loss_db(bits)), abs=0.15)
    assert rc.gain_db(vq) >= rc.gain_db(R.quantise(v, bits)) - 1e-9      # optimising beats rounding


def test_configure_with_direct_path():
    rc = R.ris_channel(surface(16), TX, RX, CAR, direct="los", direct_loss_db=0.0, n_rx=2)
    v = R.configure(rc)
    assert rc.gain_db(v) == pytest.approx(0.0, abs=1e-9)                  # scale: the best configuration
    rnd = np.exp(2j * np.pi * np.random.default_rng(1).random(rc.n_cells))
    assert rc.gain_db(v) > rc.gain_db(rnd) and rc.gain_db(v) > rc.gain_db(np.zeros(rc.n_cells))
    vs = R.configure(rc, sweeps=0, parallel=0)
    assert rc.gain_db(v) >= rc.gain_db(vs) - 1e-12


def test_channel_export():
    rc = R.ris_channel(surface(16), TX, RX, CAR, direct="los", direct_loss_db=6.0, n_rx=2)
    v = R.configure(rc, bits=2)
    H = _ch.frequency_channel(rc.channel(v, 0), CAR, 1)                    # (14, K, R, 1)
    assert np.allclose(H[0, :, :, 0], rc.response(v, 0), atol=1e-12 * np.abs(H).max())


def test_training_patterns():
    for kind in ("dft", "hadamard"):
        P = R.training_patterns(20, kind)
        Psi = np.hstack([np.ones((P.shape[0], 1)), P])
        T = P.shape[0]
        assert np.allclose(Psi.conj().T @ Psi, T * np.eye(21))             # orthogonal columns
        assert np.allclose(np.abs(P), 1)
    assert R.training_patterns(20, "hadamard").shape[0] == 32
    assert np.all(np.isin(R.training_patterns(20, "hadamard").real, [-1, 1]))
    oo = R.training_patterns(5, "onoff")
    assert oo.shape == (6, 5) and np.all(oo[0] == 0) and np.allclose(oo[1:], np.eye(5))


def test_estimation_variance():
    """Jensen & De Carvalho: DFT training gives n0 / T per unknown, on/off n0 (direct) and 2 n0."""
    rc = R.ris_channel(surface(8), TX, RX, CAR, direct="los", direct_loss_db=10.0)
    group = (2, 2)
    G = int(R.cell_groups(rc.ris, group).max()) + 1
    snr = 0.0
    errs = {}
    for kind in ("dft", "onoff"):
        e_d, e_c = [], []
        for seed in range(4):
            est = R.estimate_cascaded(rc, snr, kind=kind, group=group, rng=seed, denoise=False)
            C = rc.cascaded(0)
            gi = est.groups
            Cg = np.zeros(C.shape[:2] + (G,), complex)
            np.add.at(Cg.transpose(2, 0, 1), gi, C.transpose(2, 0, 1))
            e_d.append(np.mean(np.abs(est.direct - rc.direct_response(0)) ** 2))
            e_c.append(np.mean(np.abs(est.cascaded - Cg) ** 2))
        errs[kind] = (np.mean(e_d), np.mean(e_c))
    n0 = 10 ** (-snr / 10)
    T = G + 1
    assert errs["dft"][0] == pytest.approx(n0 / T, rel=0.1)
    assert errs["dft"][1] == pytest.approx(n0 / T, rel=0.1)
    assert errs["onoff"][0] == pytest.approx(n0, rel=0.1)
    assert errs["onoff"][1] == pytest.approx(2 * n0, rel=0.1)


def test_least_squares_closed_forms():
    """DFT, Hadamard and on/off training solved in closed form equal the general least squares."""
    rng = np.random.default_rng(3)
    for kind, n in (("dft", 7), ("hadamard", 6), ("onoff", 5), ("dft", 20)):
        P = R.training_patterns(n, kind)
        Psi = np.hstack([np.ones((P.shape[0], 1)), P])
        Y = rng.standard_normal((P.shape[0], 9)) + 1j * rng.standard_normal((P.shape[0], 9))
        ref = np.linalg.lstsq(Psi, Y, rcond=None)[0]
        assert np.allclose(R._least_squares(Psi, Y, kind), ref, atol=1e-10)


def test_estimate_then_configure():
    rc = R.ris_channel(surface(16), TX, RX, CAR, direct="los", direct_loss_db=30.0)
    hi = R.estimate_cascaded(rc, 30.0, kind="dft", group=(1, 1), rng=1)
    assert hi.nmse_db < -15 and hi.n_symbols == rc.n_cells + 1
    assert rc.gain_db(hi.configure()) > -0.3
    lo = R.estimate_cascaded(rc, -10.0, kind="dft", group=(1, 1), rng=1)
    grouped = R.estimate_cascaded(rc, -10.0, kind="dft", group=(4, 4), rng=1)
    assert grouped.n_symbols == 17 and rc.gain_db(grouped.configure()) > rc.gain_db(lo.configure())
    den = R.estimate_cascaded(rc, 0.0, kind="dft", group=(4, 4), rng=2)
    raw = R.estimate_cascaded(rc, 0.0, kind="dft", group=(4, 4), rng=2, denoise=False)
    assert den.nmse_db < raw.nmse_db - 5                                   # delay-domain projection


def test_sweep():
    s = surface(16)
    rc = R.ris_channel(s, TX, RX, CAR, direct="los", direct_loss_db=30.0)
    cb = R.steering_codebook(s, TX, 16, 8)
    assert cb.shape == (128, s.n_cells)
    j, _meas, true = R.sweep(rc, cb, 40.0, rng=0)
    assert j == int(np.argmax(true)) and true[j] > 0.1
    assert R.steering_codebook(s, TX, 4, 2, bits=1).real.round(12).tolist()[0][0] in (-1.0, 1.0)


def test_loop():
    s = surface(16)
    t = np.arange(0, 0.4, 0.02)
    rx = np.stack([np.full_like(t, 5.0), 2.0 + 1.5 * t, np.full_like(t, 1.5)], 1)
    rc = R.ris_channel(s, TX, rx, CAR, times=t, direct="los", direct_loss_db=30.0)
    ideal = R.run_loop(rc, 10.0, period=1, method="ideal")
    assert np.allclose(ideal.snr_db, ideal.ideal_db) and ideal.overhead == 0
    fixed = R.run_loop(rc, 10.0, method="fixed")
    assert fixed.summary()["mean_loss_db"] > 1.0 and fixed.updates.sum() == 1
    est = R.run_loop(rc, 10.0, period=5, method="estimate", group=(4, 4), rng=1)
    assert est.updates.sum() == 4 and est.overhead == pytest.approx(17 / (5 * 14))
    assert est.net_rate.mean() < est.rate.mean() and est.summary()["mean_loss_db"] < fixed.summary()["mean_loss_db"]
