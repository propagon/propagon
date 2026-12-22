"""Link 3.3 on tensors: the engine's iterative receivers and interpolators equal NumPy's."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from propagon.link import iterative as IT, pilots as P            # noqa: E402
from propagon.link.engine import estimation as EE, iterative as E  # noqa: E402


def _mimo(n=200, R=6, U=3, scheme="16qam", n0=0.15, seed=4):
    rng = np.random.default_rng(seed)
    pts, lab = IT.points(scheme)
    idx = rng.integers(0, len(pts), (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    return y, H, n0, lab[idx], rng


def close(a, b, tol):
    return np.abs(np.asarray(a) - b.detach().numpy()).max() <= tol


def test_detectors_equal_numpy():
    y, H, n0, bits, rng = _mimo()
    pr = (1 - 2 * bits) * rng.uniform(0, 3, bits.shape)
    rel = lambda a, b: np.abs(a - b.detach().numpy()).max() / np.abs(a).max()
    assert rel(IT.ep_detect(y, H, n0, "16qam"), E.ep_detect(y, H, n0, "16qam")) < 1e-5
    assert close(IT.mmse_pic_detect(y, H, n0, "16qam", pr, n_iter=3), E.mmse_pic_detect(y, H, n0, "16qam", pr, n_iter=3), 1e-7)
    assert close(IT.ml_detect(y, H[..., :2], n0, "16qam", pr[:, :2], method="exact"),
                 E.ml_detect(y, H[..., :2], n0, "16qam", pr[:, :2], method="exact"), 1e-9)
    lg = rng.normal(0, 2, (10, 16))
    assert close(IT.logits_to_llr(lg, "16qam", "exact"), E.logits_to_llr(torch.tensor(lg), "16qam", "exact"), 1e-10)


def test_idd_equals_numpy_and_gradients():
    code = IT.ldpc_block(288, 576, 4)
    rng = np.random.default_rng(1)
    bits, x = IT.transmit_blocks(code, "16qam", 3, 2, rng)
    H = IT.rayleigh_mimo(3, 144, 4, 2, rng)
    n0 = 0.25
    y = np.einsum("bnru,bnu->bnr", H, x) + np.sqrt(n0 / 2) * (rng.standard_normal((3, 144, 4)) + 1j * rng.standard_normal((3, 144, 4)))
    b1, l1 = IT.idd_receive(y, H, n0, "16qam", code, n_idd=3)
    b2, l2 = E.idd_receive(y, H, n0, "16qam", code, n_idd=3)
    # equal to rounding; LLRs in the hundreds (saturated check messages) round differently
    d = np.abs(l1 - l2.numpy())
    assert np.all(np.where(np.abs(l1) < 30, d <= 1e-6, d <= 0.02 * np.abs(l1))) and np.all(b1 == b2.numpy())
    rx = E.IDDReceiver("16qam", code, n_idd=2, n_bp=2, trainable=True)
    yn = np.einsum("bnru,bnu->bnr", H, x) + np.sqrt(2.0 / 2) * (rng.standard_normal((3, 144, 4)) + 1j * rng.standard_normal((3, 144, 4)))
    _, info = rx(torch.tensor(yn), torch.tensor(H), 2.0)
    torch.nn.functional.binary_cross_entropy_with_logits(-info, torch.tensor(bits, dtype=info.dtype)).backward()
    assert torch.isfinite(rx.prior_scale.grad).all() and rx.prior_scale.grad.abs().sum() > 0


def test_ep_gradient_finite():
    y, H, n0, _, _ = _mimo(n=50)
    yt = torch.tensor(y, requires_grad=True)
    E.ep_detect(yt, torch.tensor(H), n0, "16qam").sum().backward()
    assert torch.isfinite(yt.grad).all()


def test_interpolate_equals_numpy():
    rng = np.random.default_rng(0)
    pp = P.PilotPattern.block(36, 14, 2, 2, (2, 11), rng=0)
    y = rng.standard_normal((2, 3, 36, 14)) + 1j * rng.standard_normal((2, 3, 36, 14))
    hl, el = P.ls_estimate(y, pp, 0.1)
    ht = EE.ls_estimate(y, pp)
    Rf = P.tdl_frequency_covariance("B", 100e-9, 30e3, 36)
    Rt = P.time_covariance(200, 35.7e-6, 14)
    cases = [(dict(method="linear", edges="extrapolate"), dict(frequency="linear", time="linear", edges="extrapolate")),
             (dict(method="nearest"), dict(frequency="nearest", time="nearest")),
             (dict(method="linear", time_avg=True), dict(frequency="linear", time="average")),
             (dict(method="lmmse", freq_cov=Rf, time_cov=Rt), dict(frequency="lmmse", time="lmmse", n0=0.1,
                                                                   freq_cov=Rf, time_cov=Rt))]
    for a, b in cases:
        assert close(P.interpolate(hl, pp, err_var=el, **a), EE.interpolate(ht, pp, **b), 1e-12)


def test_superimposed_training_step():
    from propagon.link.engine.superimposed import SuperimposedSystem, train_superimposed
    torch.manual_seed(0)
    s = SuperimposedSystem(n_rb=2, channels=8)
    a0 = s.pilots.alpha.detach().clone()
    h = train_superimposed(s, steps=3, batch=4, log_every=1)
    assert len(h) == 3 and np.isfinite(h[-1][1])
    assert not torch.allclose(a0, s.pilots.alpha)
