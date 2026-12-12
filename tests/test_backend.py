"""Compute backends: NumPy reference, PyTorch (CPU here, CUDA/MPS on GPUs), chunking."""
import numpy as np
import pytest

import propagon as pg
from propagon import backend as B


def _channel(seed=3, n_snap=6):
    sim = pg.Simulation("UMa", 3.5e9, seed=seed)
    bs = pg.Transmitter([0, 0, 25], array=pg.AntennaArray(2, 2, "X", "3gpp"))
    ue = pg.Receiver(pg.Track.linear([60, 40, 1.5], heading=0.0, distance=n_snap * 0.1 - 0.1,
                                     speed=3, spacing=0.1),
                     array=pg.AntennaArray(1, 2, "X", "omni"))
    return sim.run(bs, ue)


def _reference_fr(ch, bw, n):
    tau = ch.delays - ch.delays.min(axis=-1, keepdims=True)
    f = (np.arange(n) - n / 2) * bw / n
    ph = np.exp(-2j * np.pi * f[None, :, None] * tau[:, None, :])
    return np.einsum("tusp,tfp->tfus", ch.coeff, ph)


def test_numpy_matches_reference_and_chunking():
    ch = _channel()
    ref = _reference_fr(ch, 100e6, 128)
    assert np.allclose(ch.frequency_response(100e6, 128), ref, atol=0, rtol=1e-12)
    with pg.use_backend("numpy", max_elements=500):          # forces T and F chunking
        assert np.allclose(ch.frequency_response(100e6, 128), ref, rtol=1e-12)
    assert pg.get_backend().name == "numpy" and pg.get_backend().max_elements == 2**26


def test_single_precision_error_small():
    ch = _channel()
    ref = ch.frequency_response(100e6, 256)
    with pg.use_backend("numpy", precision="single"):
        h = ch.frequency_response(100e6, 256)
    assert h.dtype == np.complex64
    assert np.max(np.abs(h - ref)) / np.max(np.abs(ref)) < 1e-6


def test_impulse_response_unchanged():
    ch = _channel()
    tau = ch.delays[0] - ch.delays[0].min()
    s = np.sinc(np.arange(32)[None, :] - tau[:, None] * 200e6)
    ref = np.einsum("usp,pk->usk", ch.coeff[0], s)
    assert np.allclose(ch.impulse_response(200e6, 32), ref, rtol=1e-12)


def test_batch_frequency_response():
    sim = pg.Simulation("UMi", 28e9, seed=1)
    bs = pg.Transmitter([0, 0, 10])
    chans = [sim.run(bs, pg.Receiver(pg.Track.static([30 + 20 * i, 10, 1.5]))) for i in range(4)]
    H = pg.batch_frequency_response(chans, 400e6, 64)
    assert H.shape == (4, 64, 1, 1)
    for i, c in enumerate(chans):
        assert np.allclose(H[i], c.frequency_response(400e6, 64)[0], rtol=1e-12)


def test_errors():
    with pytest.raises(ValueError):
        pg.set_backend("tpu")
    with pytest.raises(ValueError):
        pg.set_backend("numpy", precision="half")
    assert "numpy" in pg.available_backends()


try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="PyTorch not installed")


@needs_torch
def test_torch_matches_numpy():
    ch = _channel()
    ref = ch.frequency_response(100e6, 128)
    with pg.use_backend("torch", device="cpu"):
        h = ch.frequency_response(100e6, 128)
        ht = ch.frequency_response(100e6, 128, as_numpy=False)
        hi = ch.impulse_response(100e6, 16)
    assert isinstance(ht, torch.Tensor) and ht.dtype == torch.complex128
    assert np.allclose(h, ref, rtol=1e-10)
    assert np.allclose(hi, ch.impulse_response(100e6, 16), rtol=1e-10)
    with pg.use_backend("torch", device="cpu", precision="single", max_elements=1000):
        h32 = ch.frequency_response(100e6, 128)
    assert np.max(np.abs(h32 - ref)) / np.max(np.abs(ref)) < 1e-6


@needs_torch
def test_torch_isac_range_doppler():
    sim = pg.ISACSimulation("UMa", 6e9, seed=1, release=18)
    trp = pg.SensingNode([0, 0, 25])
    tgt = pg.SensingTarget([40, 30, 1.5], "vehicle", velocity=[5, 0, 0])
    ch = sim.run(trp, targets=[tgt], times=np.arange(32) * 1e-4, background=False)
    r0 = ch.range_doppler(200e6, 128)
    with pg.use_backend("torch", device="cpu"):
        r1 = ch.range_doppler(200e6, 128)
    assert np.allclose(r0[2], r1[2], atol=1e-6)


@needs_torch
def test_backend_object():
    be = B.Backend("torch", "cpu", "double")
    x = be.asphase([1.0, 2.0])
    assert be.to_numpy(be.exp_j(x)).dtype == np.complex128
