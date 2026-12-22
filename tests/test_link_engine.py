"""Link 3.1: the PyTorch engine equals the NumPy blocks and is differentiable."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import propagon.link as L  # noqa: E402
from propagon.link import engine as E  # noqa: E402
from propagon.link import ldpc as NL  # noqa: E402
from propagon.link.channel import channel_times  # noqa: E402

RNG = np.random.default_rng(7)


def cn(*s):
    return (RNG.standard_normal(s) + 1j * RNG.standard_normal(s)) / np.sqrt(2)


@pytest.mark.parametrize("scheme", list(L.modulation.BITS))
def test_mapping_equals_numpy(scheme):
    q = L.modulation.BITS[scheme]
    b = RNG.integers(0, 2, (3, 40 * q))
    x = np.stack([L.modulate(r, scheme) for r in b])
    assert np.allclose(E.modulate(b, scheme).numpy(), x, atol=1e-15)
    y = x + 0.3 * cn(*x.shape)
    n0 = RNG.uniform(0.05, 0.5, x.shape)
    for method in ("exact", "maxlog"):
        ref = np.stack([L.demodulate(y[i], scheme, n0[i], method) for i in range(3)])
        got = E.demodulate(y, scheme, n0, method).numpy()
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_demapper_gradients():
    y = torch.tensor(cn(12), requires_grad=True)
    n0 = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: E.demodulate(a, "64qam", b, "exact"), (y, n0))


def test_ofdm_equals_numpy_and_is_differentiable():
    c = L.Carrier(n_rb=12, scs_khz=30)
    g = cn(2, c.n_sc, 28)
    for w in (0, 6):
        x = L.ofdm_modulate(g, c, window=w)
        xt = E.ofdm_modulate(np.stack([g, g]), c, window=w)
        assert np.allclose(xt[1].numpy(), x, atol=1e-12)
        for cf, to in ((0.75, 0), (0.25, 3)):
            ref = L.ofdm_demodulate(x, c, cp_fraction=cf, timing_offset=to)
            assert np.allclose(E.ofdm_demodulate(xt, c, cp_fraction=cf, timing_offset=to)[0].numpy(), ref, atol=1e-12)
    gt = torch.tensor(g, requires_grad=True)
    E.ofdm_demodulate(E.ofdm_modulate(gt, c), c).abs().pow(2).sum().backward()
    assert torch.allclose(gt.grad, 2 * gt.detach(), atol=1e-9)        # unitary round trip


def test_equalize_and_detect_equal_numpy():
    y, H = cn(4, 24, 14), cn(14, 24, 4, 2)
    for m in ("zf", "mmse"):
        x, v = L.equalize(y, H, 0.1, m)
        xt, vt = E.equalize(y, H, 0.1, m)
        assert np.allclose(xt.numpy(), x, atol=1e-12) and np.allclose(vt.numpy(), v, atol=1e-12)
    y, H = cn(300, 4), cn(300, 4, 3)
    for s in ("qpsk", "16qam"):
        for m in ("zf", "mmse", "ml", "kbest"):
            ref = L.detect(y, H, 0.2, s, m, k=8)
            assert np.allclose(E.detect(y, H, 0.2, s, m, k=8).numpy(), ref, atol=1e-9), (s, m)


def test_crc_and_scrambling_equal_numpy():
    for A in (12, 700, 9000):
        b = RNG.integers(0, 2, (2, A))
        for p in ("24A", "24B", "24C", "16", "11", "6"):
            assert (E.crc_parity(b, p).numpy() == L.crc_parity(b, p)).all()
    blk = E.crc_attach(RNG.integers(0, 2, (3, 100)), "24A")
    assert E.crc_check(blk, "24A").all()
    bits = RNG.integers(0, 2, 333)
    assert (E.scramble(bits, 4242).numpy() == L.scramble(bits, 4242)).all()
    llr = RNG.standard_normal(333)
    assert np.allclose(E.descramble(llr, 4242).numpy(), L.descramble(llr, 4242))


@pytest.mark.parametrize("bg,Z", [(1, 8), (2, 52), (1, 104)])
def test_ldpc_equals_numpy(bg, Z):
    g = NL._graph(bg, Z)
    c = RNG.integers(0, 2, (4, g.K)).astype(np.int8)
    d = L.ldpc_encode(c, bg, Z)
    dt = E.ldpc_encode(c, bg, Z)
    assert (dt.numpy() == d).all()
    full = np.concatenate([c[:, :2 * Z], d], axis=1)
    assert not E.syndrome(full, bg, Z).any()
    llr = (1 - 2.0 * d) * 2 + RNG.standard_normal(d.shape) * 1.6
    llr[:, -g.N // 3:] = 0
    for alg in ("bp", "nms", "oms", "ms"):
        a = L.ldpc_decode(llr, bg, Z, algorithm=alg)
        b = E.ldpc_decode(llr, bg, Z, algorithm=alg)
        assert np.allclose(b.llr.numpy(), a.llr, rtol=1e-6, atol=1e-4), alg
        assert (b.iterations.numpy() == a.iterations).all() and (b.converged.numpy() == a.converged).all()
        # min-sum adds single-precision messages in another order here, and blocks that do not converge amplify the rounding
        n = 20 if alg == "bp" else 2
        a = L.ldpc_decode(llr, bg, Z, algorithm=alg, schedule="flooding", max_iter=n)
        b = E.ldpc_decode(llr, bg, Z, algorithm=alg, schedule="flooding", max_iter=n)
        assert np.allclose(b.llr.numpy(), a.llr, rtol=1e-6, atol=1e-4), alg
        assert (b.iterations.numpy() == a.iterations).all() and (b.converged.numpy() == a.converged).all()
    f = E.ldpc_decode(llr, bg, Z, schedule="flooding", max_iter=40)
    assert (f.bits.numpy()[f.converged.numpy()] == c[f.converged.numpy()]).all()
    assert (E.ldpc_observable(llr, bg, Z).numpy() == L.ldpc_observable(llr, bg, Z)).all()
    for rv in range(4):
        E_ = (g.N // 2) // 4 * 4
        f1 = L.ldpc_rate_match(d, E_, rv, 4, bg, Z, 3)
        assert (E.ldpc_rate_match(d, E_, rv, 4, bg, Z, 3).numpy() == f1).all()
        r = RNG.standard_normal(f1.shape)
        assert np.allclose(E.ldpc_rate_recover(r, rv, 4, bg, Z, 3).numpy(), L.ldpc_rate_recover(r, rv, 4, bg, Z, 3))


@pytest.mark.parametrize("schedule", ["layered", "flooding"])
def test_ldpc_decoder_gradients(schedule):
    bg, Z = 2, 2
    g = NL._graph(bg, Z)
    d = L.ldpc_encode(RNG.integers(0, 2, (2, g.K)), bg, Z)
    y = torch.tensor((1 - 2.0 * d) * 0.8 + RNG.standard_normal(d.shape) * 0.8, requires_grad=True)
    f = lambda x: E.ldpc_decode(x, bg, Z, max_iter=3, early_stop=False, schedule=schedule).llr
    assert torch.autograd.gradcheck(f, (y,), eps=1e-6, atol=1e-5)
    dec = E.LDPCDecoder(bg, Z, max_iter=3, algorithm="nms", schedule=schedule, early_stop=False, trainable=True)
    dec(y.detach()).llr.pow(2).sum().backward()
    assert torch.isfinite(dec.alpha.grad) and dec.alpha.grad != 0


def test_sch_chain_equals_numpy():
    for Qm, R, G in ((2, 0.3, 800), (4, 0.6, 17000)):
        A = L.transport_block_size(Qm, R, n_re=G // Qm)
        tb = RNG.integers(0, 2, (2, A))
        for rv in (0, 3):
            cw = L.sch_encode(tb, R, G, Qm, rv=rv)
            assert (E.sch_encode(tb, R, G, Qm, rv=rv).numpy() == cw).all()
            llr = (1 - 2.0 * cw) * 1.4 + RNG.standard_normal(cw.shape)
            a, b = L.sch_decode(llr, A, R, Qm, rv=rv), E.sch_decode(llr, A, R, Qm, rv=rv)
            assert (b.tb_ok.numpy() == a.tb_ok).all() and (b.bits.numpy() == a.bits).all()
            assert np.allclose(b.buffer.numpy(), a.buffer) and (b.iterations.numpy() == a.iterations).all()


def test_polar_equals_numpy():
    for K, Em, npc, il in ((40, 100, 0, True), (60, 400, 3, False), (30, 40, 3, False)):
        code = L.polar.polar_code(K, Em, i_il=il, n_pc=npc, n_pc_wm=1 if npc else 0)
        c = RNG.integers(0, 2, (12, K))
        d = L.polar.polar_encode(c, code)
        assert (E.polar_encode(c, code).numpy() == d).all()
        f = L.polar.polar_rate_match(d, code)
        llr = (1 - 2.0 * f) * 1.5 + RNG.standard_normal(f.shape) * 1.2
        ld = L.polar.polar_rate_recover(llr, code)
        assert np.allclose(E.polar_rate_recover(llr, code).numpy(), ld)
        for Ls, exact in ((1, False), (8, False), (4, True)):
            a, ma = L.polar.polar_decode(ld, code, Ls, exact)
            b, mb = E.polar_decode(ld, code, Ls, exact)
            fin = np.isfinite(ma)
            assert (fin == np.isfinite(mb.numpy())).all()
            assert np.allclose(mb.numpy()[fin], ma[fin], atol=1e-6) and (b.numpy()[fin] == a[fin]).all()


def test_run_coded_equals_numpy():
    from propagon.cdl import TDL
    c = L.Carrier(n_rb=8, scs_khz=30)

    def drop(r):
        return TDL.from_3gpp("C", 300e-9).channel(n_rx=2, max_doppler=50, times=channel_times(c, 1), rng=r)

    kw = dict(snr_db=[2, 5, 8], n_blocks=6, channel_factory=drop, rng=11)
    a = L.run_coded(c, 13, "qam64", **kw)
    b = E.run_coded(c, 13, "qam64", **kw)
    assert np.array_equal(a.bler, b.bler) and np.allclose(a.raw_ber, b.raw_ber) and np.allclose(a.iterations, b.iterations)
    assert b.tbs == a.tbs and b.G == a.G


def test_tdl_channel_statistics():
    from propagon.cdl import TDL, exponential_correlation
    c = L.Carrier(n_rb=24, scs_khz=30)
    f = E.TDLChannel("C", 300e-9, 200, n_rx=2, n_tx=2)
    g = torch.Generator().manual_seed(0)
    H = f.frequency_response(c, 3000, generator=g)
    assert H.shape == (3000, 14, c.n_sc, 2, 2)
    assert abs((H.abs() ** 2).mean().item() - 1) < 0.02
    d, p, _ = TDL.from_3gpp("C", 300e-9).taps()
    fr = c.subcarrier_frequencies()
    want = np.sum(p / p.sum() * np.exp(-2j * np.pi * (fr[10] - fr[0]) * (d - d.min())))
    got = (H[:, 0, 10] * H[:, 0, 0].conj()).mean().item()
    assert abs(got - np.conj(want)) < 0.03 or abs(got - want) < 0.03
    co = f.coefficients([0.0, 1e-3], 20000, generator=g)
    r = ((co[:, 1] * co[:, 0].conj()).sum(-1).mean() / (co[:, 0].abs() ** 2).sum(-1).mean()).real.item()
    j0 = np.mean(np.cos(2 * np.pi * 200e-3 * np.cos(np.linspace(0, np.pi, 20001))))
    assert abs(r - j0) < 0.02
    fc = E.TDLChannel("A", 100e-9, 0, n_rx=2, rx_corr=exponential_correlation(2, 0.8))
    co = fc.coefficients([0.0], 20000, generator=g)[:, 0, :, 0]
    rho = ((co[:, 0] * co[:, 1].conj()).sum(-1).mean() / (co[:, 0].abs() ** 2).sum(-1).mean()).real.item()
    assert abs(rho - 0.8) < 0.03


def test_ls_estimator():
    c = L.Carrier(n_rb=12, scs_khz=30)
    pp = E.PilotPattern.block(c.n_sc, 14, 2, 2, (2, 11), rng=0)
    H = E.TDLChannel("B", 100e-9, 100, n_rx=2, n_tx=2).frequency_response(c, 40, generator=torch.Generator().manual_seed(1))
    y = E.apply_channel_freq(pp.grid()[None].expand(40, -1, -1, -1), H, n0=torch.tensor(0.01))
    nm = {}
    for f in ("linear", "lmmse"):
        He = E.LSEstimator(pp, f, delay_spread=100e-9, scs=30e3, n0=0.01)(y)
        nm[f] = 10 * np.log10(((He - H).abs() ** 2).mean().item())
    assert nm["lmmse"] < nm["linear"] < -15
    flat = torch.ones((1, 14, c.n_sc, 1, 1), dtype=torch.complex128) * (0.3 - 0.4j)
    p1 = E.PilotPattern.block(c.n_sc, 14, 1, 2, (2, 11), rng=1)
    y1 = E.apply_channel_freq(p1.grid()[None], flat)
    assert torch.allclose(E.LSEstimator(p1)(y1), flat)


def test_device_run_and_training_step():
    c = L.Carrier(n_rb=4, scs_khz=30)
    fad = E.TDLChannel("A", 30e-9, 10, n_rx=2)
    r = E.run_coded(c, 4, "qam64", [-10, 20], n_blocks=8, fading=fad, rng=1, schedule="flooding")
    assert r.bler[0] > r.bler[1] and r.bler[1] == 0
    model = E.CodedLink(c, 4, fading=fad, max_iter=4)
    out = model(4, torch.tensor([2.0, 4.0]), generator=torch.Generator().manual_seed(0))
    out["loss"].backward()
    assert torch.isfinite(model.alpha.grad) and torch.isfinite(model.llr_scale.grad)
    assert out["llr"].shape[:2] == (2, 4)


def test_single_precision_and_numpy_block():
    x = torch.tensor(cn(64), dtype=torch.complex64)
    llr = E.demodulate(x, "16qam", 0.1)
    assert llr.dtype == torch.float32
    dec = E.ldpc_decode(torch.randn(2, 50 * 8, dtype=torch.float32), 2, 8)
    assert dec.llr.dtype == torch.float32
    tbs = E.numpy_block(L.transport_block_size)
    assert tbs(4, 0.5, 10) == L.transport_block_size(4, 0.5, 10)
    est = E.numpy_block(L.equalize)
    xh, v = est(torch.tensor(cn(1, 12, 14)), torch.tensor(cn(14, 12, 1, 1)), 0.1)
    assert isinstance(xh, torch.Tensor) and xh.shape == (1, 12, 14)
