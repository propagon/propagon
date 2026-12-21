"""Link 3.4 in the PyTorch engine: equal to NumPy and differentiable."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from propagon.link import discrete as D, optical as O, pulse as P  # noqa: E402
from propagon.link.constellations import Constellation, awgn_bmd_rate  # noqa: E402
from propagon.link.engine import discrete as ED, e2e as E, optical as EO, pulse as EP  # noqa: E402


def test_pulse_equal_and_trainable():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 300)) + 1j * rng.standard_normal((4, 300))
    for name in ("rc", "rrc", "sinc"):
        args = (16, 4) if name == "sinc" else (16, 4, 0.3)
        f, g = getattr(P.Filter, name)(*args, window="hann"), getattr(EP.Filter, name)(*args, window="hann")
        for pad in ("full", "same", "valid"):
            assert np.allclose(f(x, pad), g(torch.as_tensor(x), pad).numpy())
        assert np.isclose(f.aclr(), g.aclr().item())
    assert np.allclose(EP.upsample(torch.as_tensor(x), 3).numpy(), P.upsample(x, 3))
    assert np.allclose(EP.downsample(torch.as_tensor(x), 3, 1, 50).numpy(), P.downsample(x, 3, 1, 50))
    assert np.isclose(EP.empirical_aclr(torch.as_tensor(x), 2.0).item(), P.empirical_aclr(x, 2.0))
    # learn taps that cut the far leakage (beyond 0.7 times the symbol rate) of a short RRC and its ISI
    flt = EP.Filter.rrc(4, 8, 0.22, trainable=True)
    opt = torch.optim.Adam(flt.parameters(), lr=2e-3)
    a0, i0 = flt.aclr(-0.7, 0.7).item(), flt.isi().item()
    for _ in range(100):
        loss = torch.log(flt.aclr(-0.7, 0.7)) + 100 * flt.isi()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert flt.aclr(-0.7, 0.7).item() < 0.7 * a0 and flt.isi().item() < 0.5 * i0


def test_discrete_statistics_and_gradients():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 2, (400, 500), generator=g).double()
    y = ED.bsc(x, 0.1, g)
    assert abs((y != x).double().mean().item() - 0.1) < 0.003
    y = ED.z_channel(x, 0.3, g)
    assert torch.all(y[x == 0] == 0)
    l = ED.bmc(x, 0.05, 0.2, g, llr=True)
    l0, l1 = D._llr_pair(0.05, 0.2, 100.0)
    assert set(np.round(np.unique(l.numpy()), 9)) <= {round(float(l0), 9), round(float(l1), 9)}
    e = ED.bec(x, 0.25, g)
    assert abs((e == -1).double().mean().item() - 0.25) < 0.005
    p = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    xs = x.clone().requires_grad_(True)
    out = ED.bsc(xs, p, g, llr=True)
    (out * (1 - 2 * x)).mean().backward()
    assert p.grad is not None and p.grad.item() != 0 and xs.grad is not None


def test_optical_equal_and_differentiable():
    rng = np.random.default_rng(1)
    x = np.sqrt(5e-3) * (rng.standard_normal((2, 512)) + 1j * rng.standard_normal((2, 512)))
    for kw in (dict(n_ssfm=20), dict(n_ssfm=20, half_window_length=30), dict(n_ssfm=10, manakov=True)):
        xi = x.reshape(1, 2, 512) if kw.get("manakov") else x
        assert np.allclose(O.SSFM(**kw)(xi), EO.SSFM(**kw)(torch.as_tensor(xi)).numpy(), atol=1e-14)
    fib = EO.SSFM(n_ssfm=10, trainable=True)
    xt = torch.as_tensor(x).requires_grad_(True)
    fib(xt).abs().pow(2).sum().backward()
    assert fib.gamma.grad is not None and fib.beta_2.grad is not None and xt.grad is not None
    n = EO.EDFA(g=50.0)(torch.zeros(300, 300, dtype=torch.complex128))
    assert abs(n.var().item() / O.EDFA(g=50.0).noise_power - 1) < 0.03
    y = O.SSFM(n_ssfm=3, nonlinearity=False)(x) * np.sqrt(np.exp(0.046 * 80))
    assert np.allclose(EO.cd_compensate(torch.as_tensor(y), -21.67, 80).numpy(), O.cd_compensate(y, -21.67, 80))


def test_learned_dbp_starts_as_dbp_and_trains():
    rng = np.random.default_rng(2)
    t, _ = O.time_frequency(1024, 4.0)
    x = np.sqrt(4e-3) * (rng.standard_normal((4, 1024)) + 1j * rng.standard_normal((4, 1024)))
    x = P.convolve(x, P.Filter.rrc(16, 4, 0.2).coefficients, "same")
    spans, L = 3, 80.0
    fib = O.SSFM(n_ssfm=40, sample_duration=4.0, length=L)
    y = x.copy()
    for _ in range(spans):
        y = fib(y) * np.sqrt(np.exp(0.046 * L))
    net = EO.LearnedDBP(-21.67, 1.27, 0.046, L, spans, steps=2, sample_duration=4.0)
    err = lambda: ((net(torch.as_tensor(y)) - torch.as_tensor(x)).abs() ** 2).mean()
    cd = np.mean(np.abs(O.cd_compensate(y, -21.67, spans * L, 4.0) - x) ** 2)
    e0 = err().item()
    assert e0 < cd                                              # DBP beats dispersion compensation alone
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(20):
        loss = err() / 4e-3
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert err().item() < e0


def test_constellation_demap_equal_and_geometric_training():
    rng = np.random.default_rng(3)
    c = Constellation.qam(4)
    b = rng.integers(0, 2, (8, 400))
    y = c.map(b) + 0.2 * (rng.standard_normal((8, 100)) + 1j * rng.standard_normal((8, 100)))
    pr = rng.normal(0, 1, b.shape)
    for m in ("exact", "maxlog"):
        assert np.allclose(E.demap(torch.as_tensor(y), 0.08, torch.as_tensor(c.points), m).numpy(), c.demap(y, 0.08, m))
        assert np.allclose(E.demap(torch.as_tensor(y), 0.08, torch.as_tensor(c.points), m, prior=pr).numpy(),
                           c.demap(y, 0.08, m, prior=pr))
    tc = E.Constellation("16qam")
    assert np.allclose(tc.points.detach().numpy(), c.points)
    assert np.allclose(E.map_bits(torch.as_tensor(b), tc.points).detach().numpy(), c.map(b))
    torch.manual_seed(0)
    t = E.Constellation(3, center=True)
    r0 = awgn_bmd_rate(t.numpy(), 8.0)
    E.train_geometric(t, 8.0, steps=150, lr=3e-2)
    assert awgn_bmd_rate(t.numpy(), 8.0) > r0 + 0.3
    assert abs(np.mean(np.abs(t.numpy().points) ** 2) - 1) < 1e-9


def test_probabilistic_shaping_and_rl():
    torch.manual_seed(0)
    c = E.Constellation("64qam", probabilistic=True)
    E.train_probabilistic(c, 12.0, steps=120)
    pr = c.probs.detach().numpy()
    assert awgn_bmd_rate(c.numpy(), 12.0, probs=pr) > awgn_bmd_rate(Constellation.qam(6), 12.0) + 0.05
    t = E.Constellation(2)
    d = E.NeuralDemapper(2, hidden=32)
    n0 = 10 ** -0.8
    ch = lambda x, g: x + np.sqrt(n0) * torch.randn(x.shape, dtype=x.dtype, generator=g)
    h = E.train_rl(t, d, ch, n0, steps=150, log_every=149)
    assert h[-1][1] > 1.6                                       # QPSK-like at 8 dB without a channel gradient
