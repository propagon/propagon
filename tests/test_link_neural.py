"""Propagon Link 2.3: the NumPy network toolkit and the neural receiver."""
import math

import numpy as np
import pytest

import propagon.link as L
from propagon import cdl
from propagon.link import channel as C
from propagon.link import neural as N
from propagon.link import nn


@pytest.mark.parametrize("layer", [
    nn.Conv2D(3, 4, (3, 3), (1, 1), rng=1),
    nn.Conv2D(3, 4, (5, 3), (2, 3), rng=1),
    nn.Conv2D(3, 2, (1, 1), rng=1),
    nn.DepthwiseConv2D(3, (3, 5), (3, 1), rng=1),
    nn.SeparableConv2D(3, 5, (3, 3), (2, 1), rng=1),
    nn.LayerNorm(3),
    nn.LayerNorm(3, "grid"),
    nn.ReLU(),
    nn.Residual(nn.Sequential([nn.LayerNorm(3, "grid"), nn.ReLU(), nn.Conv2D(3, 3, (3, 3), (1, 2), rng=2)])),
], ids=lambda la: type(la).__name__)
def test_backward_matches_finite_differences(layer):
    rng = np.random.default_rng(0)
    if isinstance(layer, nn.LayerNorm):
        layer.g.value = rng.standard_normal(3).astype(np.float32)
        layer.b.value = rng.standard_normal(3).astype(np.float32)
    x = rng.standard_normal((2, 9, 7, 3))
    assert nn.grad_check(layer, x, rng=3, eps=1e-5) < 1e-6


def test_convolution_matches_direct_sum_and_storage_round_trip():
    rng = np.random.default_rng(1)
    conv = nn.Conv2D(2, 3, (3, 5), (2, 1), rng=4)
    x = rng.standard_normal((1, 8, 6, 2)).astype(np.float32)
    y = conv(x)
    w = conv.w.value.reshape(3, 5, 2, 3)
    ref = np.zeros((8, 6, 3))
    for f in range(8):
        for t in range(6):
            for i in range(3):
                for j in range(5):
                    ff, tt = f + 2 * (i - 1), t + (j - 2)
                    if 0 <= ff < 8 and 0 <= tt < 6:
                        ref[f, t] += x[0, ff, tt] @ w[i, j]
    assert np.allclose(y[0], ref + conv.b.value, atol=1e-5)
    net = nn.Sequential([conv, nn.ReLU(), nn.Conv2D(3, 2, (1, 1), rng=5)])
    for precision, tol in (("float32", 0.0), ("float16", 2e-3)):
        back = nn.Sequential.from_dict(net.to_dict(precision))
        assert np.abs(back(x) - net(x)).max() <= tol * max(1.0, np.abs(net(x)).max())
    rep = nn.replica(net)
    assert all(p.value is q.value for p, q in zip(rep.params(), net.params()))


def test_adam_fits_a_small_problem_and_bce_gradient():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 6, 5, 2)).astype(np.float32)
    bits = (x[..., :1] + 0.5 * x[..., 1:] < 0).astype(np.int8)          # a linear rule, learnable
    net = nn.Sequential([nn.Conv2D(2, 8, (1, 1), rng=3), nn.ReLU(), nn.Conv2D(8, 1, (1, 1), rng=4)])
    opt = nn.Adam(net.params(), lr=0.02)
    first = None
    for _ in range(300):
        loss, g = nn.bce_with_logits(net.forward(x, train=True), bits)
        first = loss if first is None else first
        net.zero_grad()
        net.backward(g)
        opt.step()
    assert loss < 0.25 * first
    llr = rng.standard_normal(20)
    b = rng.integers(0, 2, 20)
    loss, g = nn.bce_with_logits(llr, b)
    e = 1e-6
    d = np.zeros(20)
    d[7] = e
    assert abs((nn.bce_with_logits(llr + d, b)[0] - loss) / e - g[7]) < 1e-4


def test_bmd_rate():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 4000)
    sign = 1 - 2 * bits
    assert N.bmd_rate(30.0 * sign, bits) > 0.999
    assert abs(N.bmd_rate(np.zeros(4000), bits)) < 1e-12
    # BPSK on AWGN: exact LLRs reach the capacity of the binary-input channel
    snr = 1.0
    y = sign + rng.standard_normal(4000) / math.sqrt(2 * snr)
    llr = 4 * snr * y
    r = N.bmd_rate(llr, bits)
    assert 0.65 < r < 0.80                         # BI-AWGN capacity at Es/N0 = 0 dB is 0.72
    assert N.bmd_rate(5 * llr, bits) < r - 0.2     # over-confident LLRs score lower ...
    assert N.bmd_rate(5 * llr, bits, scale="best") > r - 0.01   # ... unless rescaled


def test_tdl_grid_is_the_library_tdl_on_the_grid():
    c = L.Carrier(n_rb=4, scs_khz=30)
    t, f = C.channel_times(c), c.subcarrier_frequencies()
    for model, ds, v in (("C", 300e-9, 100 / 3.6), ("D", 50e-9, 500 / 3.6)):
        a = N.tdl_grid(model, ds, v, 4e9, t, f, 2, rng=5)
        ch = cdl.TDL.from_3gpp(model, delay_spread=ds).channel(fc=4e9, speed=v, times=t, n_rx=2, rng=5)
        b = C.frequency_channel(ch, c, 1)[..., 0]
        assert np.allclose(a, b, atol=1e-9)


def test_receiver_plumbing_and_training_lowers_the_loss():
    c = L.Carrier(n_rb=2, scs_khz=30)
    rx = N.NeuralReceiver(n_rx=1, scheme="qpsk", channels=8, dilations=((1, 1), (2, 2)), rng=1)
    pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=1))
    b = N.training_batch(rx, c, pdsch, 3, rng=2)
    sg = b["sg"]
    assert b["features"].shape == (3, 24, 14, rx.n_in) and b["bits"].shape == (3, 24, 14, 2)
    assert b["mask"].sum() == sg.n_data_re
    # the features are those of NeuralReceiver.features on the received slot
    b2 = N.training_batch(rx, c, pdsch, 1, rng=4, classical=True)
    f, _ = rx.features(b2["y"][0], sg)
    assert np.allclose(f, b2["features"][0], atol=1e-6)
    hist = N.train_receiver(rx, c, pdsch, steps=100, batch=8, lr=3e-3, warmup=5, log_every=20, rng=3,
                            models=("A",), speed=(0.0, 10.0), snr_db=(8.0, 12.0), workers=2)
    assert hist.loss[-1] < 0.8 * hist.loss[0] and hist.bmd_rate[-1] > 0.2
    out = rx.llr(b2["y"][0], sg)
    assert out.shape == (sg.n_data_re, 1, 2)
    back = N.NeuralReceiver.from_dict(rx.to_dict())
    assert np.allclose(back.llr(b2["y"][0], sg), out)
    # in the coded link (a lightly trained receiver still decodes a low-rate MCS at high SNR)
    def drop(g):
        return cdl.TDL.from_3gpp("A", delay_spread=30e-9).channel(fc=4e9, speed=1.0, times=C.channel_times(c),
                                                                 n_rx=1, rng=g)
    res = L.run_coded(c, 2, "qam64", [25.0], channel_factory=drop, n_blocks=4, pdsch=pdsch, rng=1, receiver=rx)
    assert res.estimator == "neural" and res.bler[0] <= 0.5
    with pytest.raises(ValueError):
        L.run_coded(c, 4, "qam64", [20.0], n_blocks=1, receiver=rx)


@pytest.mark.parametrize("scheme,snr", [("qpsk", 8.0), ("16qam", 15.0), ("64qam", 20.0)])
def test_trained_receivers_follow_a_fast_channel_and_match_lmmse_on_a_slow_one(scheme, snr):
    rx = N.load_receiver(scheme)
    assert rx.n_rx == 2 and rx.stages == 2 and rx.info["validation"]
    one = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0))
    two = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=1))
    fast = N.evaluate_receivers(rx, pdsch=one, n=6, model="A", speed=120 / 3.6, snr_db=snr, rng=1,
                                receivers=("lmmse", "neural"))
    assert fast["neural"]["bmd_rate"] > fast["lmmse"]["bmd_rate"] + 0.05      # TDL-A: never seen in training
    slow = N.evaluate_receivers(rx, pdsch=two, n=6, model="A", speed=30 / 3.6, snr_db=snr, rng=2,
                                receivers=("lmmse", "neural"))
    assert abs(slow["neural"]["bmd_rate"] - slow["lmmse"]["bmd_rate"]) < 0.02
