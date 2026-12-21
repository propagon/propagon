"""Link 3.2: the PyTorch codes equal the NumPy codes, are differentiable and trainable."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from propagon.link import bp, conv
from propagon.link import engine as E
from propagon.link import linear as ln
from propagon.link import polar as pl
from propagon.link import turbo as tb

RNG = np.random.default_rng(21)


def _llr(c, sigma=0.9):
    return 2.0 * ((1.0 - 2.0 * c) + RNG.normal(0.0, sigma, c.shape)) / sigma ** 2


@pytest.mark.parametrize("code,term", [(conv.conv_code(0.5, 7), "zero"), (conv.lte_conv_code(), "tail-biting"),
                                       (conv.conv_code(rsc=True, constraint_length=4), "none")])
def test_conv_equals_numpy(code, term):
    u = RNG.integers(0, 2, (8, 60))
    c = conv.conv_encode(u, code, term)
    assert np.array_equal(E.conv_encode(u, code, term).numpy(), c)
    L = _llr(c)
    assert np.array_equal(E.viterbi_decode(L, code, term).numpy(), conv.viterbi_decode(L, code, term))
    for alg in ("map", "maxlog"):
        assert np.allclose(E.bcjr_decode(L, code, term, algorithm=alg).numpy(),
                           conv.bcjr_decode(L, code, term, algorithm=alg), atol=1e-9)


@pytest.mark.parametrize("code", [tb.turbo_code(256), tb.turbo_code(200, rate=0.5, interleaver="random", constraint_length=3)])
def test_turbo_equals_numpy_and_is_differentiable(code):
    u = RNG.integers(0, 2, (6, code.k))
    c = tb.turbo_encode(u, code)
    assert np.array_equal(E.turbo_encode(u, code).numpy(), c)
    L = _llr(c, 1.1)
    ref = tb.turbo_decode(L, code, 3, hard_out=False)
    assert np.allclose(E.turbo_decode(L, code, 3, hard_out=False).numpy(), ref, atol=1e-8)
    dec = E.TurboDecoder(code, 2, trainable=True, ext_scale=0.9)
    Lt = torch.tensor(L, requires_grad=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(-dec(Lt), torch.tensor(u, dtype=torch.float64))
    loss.backward()
    assert torch.isfinite(Lt.grad).all() and dec.ext_scale.grad is not None


@pytest.mark.parametrize("rule", ["bp", "bp-phi", "ms", "nms", "oms"])
def test_bp_equals_numpy(rule):
    code = ln.bch_code(6, 3)
    c = ln.linear_encode(RNG.integers(0, 2, (10, code.k)), code)
    L = _llr(c, 0.7)
    a = bp.bp_decode(L, code.H, 8, rule=rule)
    b = E.bp_decode(L, code.H, 8, rule=rule)
    assert np.allclose(b.llr.numpy(), a.llr, atol=1e-8)
    assert np.array_equal(b.iterations.numpy(), a.iterations)
    W = RNG.uniform(0.5, 1.5, (8, int(code.H.sum())))
    assert np.allclose(E.bp_decode(L, code.H, 8, rule=rule, weights=W).llr.numpy(),
                       bp.bp_decode(L, code.H, 8, rule=rule, weights=W).llr, atol=1e-8)


def test_weighted_bp_trains():
    code = ln.bch_code(5, 2)
    torch.manual_seed(0)
    dec = E.BPDecoder(code.H, 5, trainable=True)
    opt = torch.optim.Adam(dec.parameters(), lr=0.05)
    zeros = torch.zeros(64, code.n, dtype=torch.float64)
    losses = []
    for _ in range(30):
        L = 2.0 * (1.0 + 0.8 * torch.randn(64, code.n, dtype=torch.float64)) / 0.64
        r = dec(L, keep_history=True)
        loss = E.bp_multiloss(r.history, zeros)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    w = dec.weights.detach().numpy()
    L = _llr(np.zeros((4, code.n)), 0.8)
    assert np.allclose(bp.bp_decode(L, code.H, 5, weights=w).llr, E.bp_decode(L, code.H, 5, weights=w).llr.numpy())


def test_polar_bp_equals_numpy_and_gradients():
    fr = pl.polar_frozen(32, 64)
    u = np.zeros((10, 64), np.int8)
    u[:, ~fr] = RNG.integers(0, 2, (10, 32))
    L = _llr(pl._transform(u), 0.8)
    for rule in ("bp", "ms"):
        a = pl.polar_bp_decode(L, fr, 15, rule, hard_out=False)
        b = E.polar_bp_decode(L, fr, 15, rule, hard_out=False).numpy()
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6)
    Lt = torch.tensor(L, requires_grad=True)
    E.polar_bp_decode(Lt, fr, 5, hard_out=False).sum().backward()
    assert torch.isfinite(Lt.grad).all()


def test_linear_engine():
    code = ln.golay_code(True)
    u = RNG.integers(0, 2, (20, 12))
    c = ln.linear_encode(u, code)
    assert np.array_equal(E.linear_encode(torch.tensor(u), code).numpy(), c)
    L = _llr(c, 0.9)
    assert np.array_equal(E.osd_decode(L, code, 2).numpy(), ln.osd_decode(L, code, 2))
