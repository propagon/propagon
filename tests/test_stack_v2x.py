"""The radio between devices: emission limits, fading, receivers and decoding
against formulas and against the coding chain of propagon.link."""
import math

import numpy as np
import pytest

from propagon.link.control import dci_decode, dci_encode
from propagon.link.modulation import demodulate, modulate
from propagon.link.sch import mcs, sch_decode, sch_encode, transport_block_size
from propagon.stack.pc5 import ResourcePool
from propagon.stack.v2x import (Air, DeviceChannel, HighwayChannel, SidelinkRadio, block_error, control_error,
                                effective_sinr, emission_levels)
from propagon.system import MIESMAbstraction
from propagon.system.sidelink import los_probability_highway, v2v_pathloss

ONE = SidelinkRadio(antennas=(1, 1), emissions=None)


def db(x):
    return 10 * np.log10(x)


# ------------------------------------------------------------------- emissions
def test_emissions_by_hand():
    """23 dBm in blocks 0 to 9 of 50, QPSK: Table 6.4.2.3-1 of TS 38.101-1."""
    x = db(emission_levels(50, 0, 10, 13.0, 30, 17.5))
    assert np.allclose(x[:10], 0)
    start = 20 * math.log10(0.175) - 3                                # one block away
    assert x[10] == pytest.approx(start) and x[20] == pytest.approx(start - 5)
    assert x[39] == pytest.approx(-30)                                # never less than that (NOTE 1)
    both = db(10 ** ((-25 - 10 * math.log10(5)) / 10) + 10 ** -2.8)
    assert np.allclose(x[40:], both)                                  # the image, 28 dB down
    line = 10 ** (start / 10 - 0.5 * 14 / 10) + 10 ** -2.8 * 10 / 2   # the carrier leaks into the two middle blocks
    assert x[24] == pytest.approx(db(line))
    assert db(emission_levels(50, 0, 10, 13.0, 30, 17.5, 10.0))[10] == pytest.approx(start - 10)


def test_leakage_reaches_the_neighbour():
    """A strong sender next to a weak one in frequency drowns it, as far as
    its emissions allow."""
    loss = np.array([[0, 0, 60.0], [0, 0, 110.0], [60, 110, 0]])
    ch = DeviceChannel(np.arange(3.0), loss=loss, k_db=60)
    pool = ResourcePool(subchannels=2)
    sends = [(0, 0, 1, 12.5), (1, 1, 1, 12.5)]
    clean = Air(ch, pool, ONE).slot(0.0, sends)
    real = Air(ch, pool, SidelinkRadio(antennas=(1, 1))).slot(0.0, sends)
    assert clean.sinr[1, 2, 1] == pytest.approx(clean.snr[1, 2, 1], rel=1e-3)
    leak = emission_levels(20, 0, 10, 13.0, 30, 12.5)[10:].mean()
    want = 1 / (10 ** 5 * leak + 1 / real.snr[1, 2, 1])
    assert real.sinr[1, 2, 1] == pytest.approx(want, rel=0.02)


# --------------------------------------------------------------------- channel
def test_fading_over_time_and_frequency():
    """Correlation over 1 ms and over one sub-channel of 3.6 MHz."""
    n, v, spread = 60, 20.0, 60e-9
    ch = DeviceChannel(np.arange(n) * 10.0, velocity=np.tile([v, 0], (n, 1)), loss=np.full((n, n), 80.0),
                       spread_s=spread, step=1e9, seed=1)
    air = Air(ch, ResourcePool(subchannels=2), SidelinkRadio(antennas=(2, 2)), seed=2)
    a = np.stack([air.row(u, 0.0) for u in range(n)])
    b = np.stack([air.row(u, 1e-3) for u in range(n)])
    ok = ~np.eye(n, dtype=bool)
    a, b = a[ok], b[ok]
    power = (np.abs(a) ** 2).mean()
    assert db(power) == pytest.approx(-80 + 6 - 3, abs=0.1)           # antenna gains, half the power per polarization
    x = 2 * math.pi * v * 1e-3 * ch.fc / 299_792_458.0
    j0 = np.cos(x * np.sin((np.arange(400) + 0.5) * math.pi / 800)).mean()
    assert (a.conj() * b).mean().real / power == pytest.approx(j0 ** 2, abs=0.03)
    step = 10 * 360e3
    want = 1 / (1 + 2j * math.pi * step * spread)
    got = (a[:, 1] * a[:, 0].conj()).mean() / power
    assert abs(got - want) < 0.03


def test_line_of_sight():
    """A Rice factor of 60 dB leaves the line of sight: columns half a
    wavelength apart see the sender under its angle."""
    ch = DeviceChannel([0.0, 30.0], [0.0, 40.0], velocity=[[1, 0], [1, 0]], k_db=60, step=1e9)
    h = Air(ch, ResourcePool(subchannels=1), SidelinkRadio(antennas=(2, 1))).row(0, 0.0)[1, 0]
    assert np.angle(h[1] / h[0]) == pytest.approx(math.pi * 0.8, abs=0.01)
    assert db(abs(h[0]) ** 2) == pytest.approx(ch.gain_db[0, 1] + 6, abs=0.05)
    assert ch.gain_db[0, 1] == pytest.approx(-(32.45 + 20 * math.log10(5.9) + 20 * math.log10(50)), abs=0.01)


def test_highway():
    chans = [HighwayChannel(seed=s) for s in range(3)]
    d = np.concatenate([c.distance[~np.eye(c.n, dtype=bool)] for c in chans])
    los = np.concatenate([c.los[~np.eye(c.n, dtype=bool)] for c in chans])
    gain = np.concatenate([c.gain_db[~np.eye(c.n, dtype=bool)] for c in chans])
    for a, b in ((0, 200), (200, 400), (400, 700), (700, 1000)):
        k = (d >= a) & (d < b)
        assert los[k].mean() == pytest.approx(los_probability_highway(d[k]).mean(), abs=0.04)
    more = -gain - v2v_pathloss(d, 5.9e9)
    assert abs(more[los].mean()) < 0.1 and more[los].std() == pytest.approx(3.0, abs=0.1)
    k = ~los & (d > 300) & (d < 500)                                  # 5 dB with 4 dB around it, and the shadowing
    assert more[k].mean() == pytest.approx(5.2, abs=0.2)
    c = chans[0]
    assert d.max() <= math.hypot(c.highway.length / 2, 40)            # the ends of the road are joined
    ok = ~np.eye(c.n, dtype=bool)
    assert np.allclose(c.gain_db[ok], c.gain_db.T[ok]) and np.array_equal(c.los, c.los.T)
    before, was = c.gain_db.copy(), c.distance.copy()
    c.advance(0.3)
    assert c.updates == 4 and np.abs(c.distance - was).max() == pytest.approx(0.6 * c.speed.max(), rel=0.02)
    lane = c.v[:, 0] > 0
    same = ok & (lane == lane[:, None])
    assert np.allclose(before[same], c.gain_db[same], atol=1e-3)      # these cars keep their distance
    assert np.abs(before[ok & ~same] - c.gain_db[ok & ~same]).mean() > 1


# ------------------------------------------------------------------- receivers
@pytest.mark.parametrize("receiver", ["irc", "mrc"])
@pytest.mark.parametrize("senders", [2, 3, 4])
def test_receivers(receiver, senders):
    air = Air(DeviceChannel(np.arange(6) * 50.0, seed=4), ResourcePool(subchannels=2), SidelinkRadio(receiver=receiver),
              seed=3)
    rng = np.random.default_rng(1)
    g = (rng.standard_normal((senders, 6, 2, 4, 2)) @ [1, 1j]) * 10 ** rng.uniform(-1, 2.5, (senders, 1, 1, 1))
    got = air._combine(g, (np.abs(g) ** 2).sum(-1))
    for i, n, s in np.ndindex(senders, 6, 2):
        h, others = g[i, n, s], [g[j, n, s] for j in range(senders) if j != i]
        r = np.eye(4) + sum(np.outer(o, o.conj()) for o in others)
        w = np.linalg.solve(r, h) if receiver == "irc" else h
        want = abs(np.vdot(w, h)) ** 2 / np.vdot(w, r @ w).real
        assert got[i, n, s] == pytest.approx(want, rel=1e-6)


def test_interference_in_closed_form():
    """Rayleigh fading, one interferer as strong as the signal: the SIR
    exceeds T with the probability 1 / (1 + T)."""
    ch = DeviceChannel(np.arange(40) * 1.0, loss=np.full((40, 40), 60.0), velocity=np.tile([30, 0], (40, 1)), step=1e9)
    air = Air(ch, ResourcePool(subchannels=1), ONE, seed=5)
    x = np.concatenate([air.slot(0.1 * i, [(0, 0, 1, 17.5), (1, 0, 1, 17.5)]).sinr[0, 2:, 0] for i in range(300)])
    for t in (0.3, 1.0, 3.0):
        assert (x > t).mean() == pytest.approx(1 / (1 + t), abs=0.015)


def test_who_sends_is_deaf_and_levels_are_absolute():
    ch = DeviceChannel([0.0, 100.0, 200.0], k_db=60)
    pool = ResourcePool(subchannels=2)
    r = Air(ch, pool, ONE).slot(0.0, [(0, 0, 1, 12.5), (1, 1, 1, 12.5)])
    assert (r.sinr[:, :2] == 0).all() and r.sinr[0, 2, 0] > 0 and r.sinr[0, 2, 1] == 0
    element = 23 - 10 * math.log10(120)                               # per resource element
    assert r.rsrp_dbm[0, 2] == pytest.approx(element + 6 + ch.gain_db[0, 2], abs=0.1)
    noise = -174 + 10 * math.log10(3.6e6) + 9
    power = 23 + 6 + ch.gain_db[0, 2]
    assert db(r.rssi_mw[0, 2]) == pytest.approx(db(10 ** (power / 10) + 10 ** (noise / 10)), abs=0.1)


# -------------------------------------------------------------------- decoding
def test_control_error_of_the_polar_code():
    """The model against the polar code of propagon.link at its steepest
    point: 35 bits in 260 coded bits."""
    rng, n, e = np.random.default_rng(1), 400, 260
    x = np.linspace(-8, 0, 801)
    p = control_error(10 ** (x / 10), 35, e)
    snr = float(np.interp(0.3, p[::-1], x[::-1]))
    b = rng.integers(0, 2, (n, 35))
    s2 = 10 ** (-snr / 10) / 2
    y = (1 - 2 * dci_encode(b, e)) / math.sqrt(2) + math.sqrt(s2) * rng.standard_normal((n, e))
    got, ok = dci_decode(y * math.sqrt(2) / s2, 35)[:2]
    lost = ((got != b).any(1) | ~np.asarray(ok)).mean()
    lo, hi = (np.interp(snr + d, x, p) for d in (0.4, -0.4))          # the code is within 0.4 dB of it
    assert lo < lost < hi


def test_one_attempt_is_the_system_abstraction():
    a = MIESMAbstraction()
    for index in (3, 12, 20):
        qm, rate = mcs(index)
        n_re = 1200
        size = transport_block_size(qm, rate, n_re=n_re)
        x = 10 ** (np.linspace(-6, 20, 60) / 10)
        ours = block_error(x[:, None], size, index, "qam64", (qm * n_re,), (0,))
        assert np.allclose(ours, a.bler(x, index, size, n_re), atol=2e-3)
    s = 10 ** (np.random.default_rng(0).uniform(-1, 2, (5, 8)))
    assert np.allclose(effective_sinr(s, 4), [a.effective_sinr(r, 4) for r in s], rtol=1e-6)


def test_several_attempts_against_the_ldpc_code():
    """16QAM at rate 0.48: two attempts with versions 0 and 3 or 0 and 2, at
    the SNR where the model loses half of the blocks."""
    index, rng, n = 13, np.random.default_rng(2), 60
    qm, rate = mcs(index)
    n_re = 660
    size = transport_block_size(qm, rate, n_re=n_re)
    x = np.linspace(-4, 12, 321)
    for versions in ((0, 3), (0, 2)):
        p = block_error(np.repeat(10 ** (x / 10), 2).reshape(-1, 2), size, index, "qam64", (qm * n_re,) * 2, versions)
        half = float(np.interp(-0.5, -p, x))
        b = rng.integers(0, 2, (n, size))
        lost = {}
        for off in (-0.7, 0.7):
            s2, buf = 10 ** (-(half + off) / 10), None
            for rv in versions:
                y = modulate(sch_encode(b, rate, qm * n_re, qm, rv=rv), "16QAM")
                y = y + math.sqrt(s2 / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
                r = sch_decode(demodulate(y, "16QAM", s2).reshape(n, -1), size, rate, qm, rv=rv, buffer=buf)
                buf = r.buffer
            lost[off] = 1 - r.tb_ok.mean()
        assert lost[-0.7] > 0.5 > lost[0.7]


def test_which_versions_decode_alone():
    qm, rate = mcs(13)
    size, coded = transport_block_size(qm, rate, n_re=660), (4 * 660,)
    alone = [float(block_error(np.array([[1e4]]), size, 13, "qam64", coded, (rv,))[0]) for rv in range(4)]
    assert alone == [0.0, 1.0, 1.0, 0.0]
    b = np.random.default_rng(3).integers(0, 2, (2, size))
    for rv in range(4):
        e = sch_encode(b, rate, coded[0], qm, rv=rv)
        assert sch_decode(20.0 * (1 - 2.0 * e), size, rate, qm, rv=rv).tb_ok.all() == (alone[rv] == 0)
    missed = block_error(np.array([[0.0, 1e4], [1e4, 0.0]]), size, 13, "qam64", coded * 2, (0, 2))
    assert missed.tolist() == [1.0, 0.0]                              # who missed version 0 cannot use version 2


# -------------------------------------------------------------------- feedback
def test_feedback_channel():
    ch = DeviceChannel([0.0, 50.0, 100.0], k_db=10, velocity=[[1, 0]] * 3)
    air = Air(ch, ResourcePool(psfch_period=1), SidelinkRadio(), seed=1)
    lim = air.feedback_threshold(0.01)
    quiet = np.array(air.answers(0.0, [], [(0, 5, (0, 6))] * 20000))
    assert quiet.mean() == pytest.approx(4.0, abs=0.05) and (quiet > lim).mean() == pytest.approx(0.01, abs=0.002)
    ack, nack, other = zip(*[(e[0][1], e[0][0], e[1][0]) for e in (
        air.answers(0.1 * i, [(1, 5, 6, 23.0), (2, 5, 1, 23.0)], [(0, 5, (0, 6)), (0, 5, (1,))]) for i in range(200))])
    assert min(ack) > 100 * lim and max(nack) < 30 and min(other) > 100 * lim


def test_wrong_input():
    with pytest.raises(ValueError):
        SidelinkRadio(receiver="best")
    with pytest.raises(ValueError):
        SidelinkRadio(antennas=(2, 3))


def test_something_between_two_devices():
    """An obstacle takes power from one link, both ways, for a while."""
    ch = DeviceChannel([0, 50.0, 100.0], velocity=[[1, 0]] * 3, step=0.1)
    ch.block(0, 1, 0.25, 0.55, 30.0)
    free = ch.gain_db.copy()
    for t, behind in ((0.0, False), (0.25, True), (0.4, True), (0.55, False), (0.9, False)):
        n = ch.updates
        ch.advance(t)
        want = free.copy()
        if behind:
            want[0, 1] -= 30
            want[1, 0] -= 30
        assert np.allclose(ch.gain_db, want, atol=1e-9) and (ch.updates > n) == (t > 0)
