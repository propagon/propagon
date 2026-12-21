"""Pulse shaping, windows, resampling and spectra on tensors (Link 3.4).

The PyTorch versions of :mod:`propagon.link.pulse`, equal to NumPy in double precision and
differentiable: :func:`convolve`, :func:`upsample`, :func:`downsample`, :func:`empirical_psd`,
:func:`empirical_aclr`, and :class:`Filter`, a module whose taps (and window) can be trained,
for instance to learn a pulse under an ACLR constraint (:meth:`Filter.aclr` is differentiable).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import pulse as _np
from ._core import DEFAULT_DTYPE, complex_of

__all__ = ["Filter", "convolve", "downsample", "empirical_aclr", "empirical_psd", "upsample"]


def _t(x):
    if isinstance(x, torch.Tensor):
        return x
    x = np.asarray(x)
    return torch.as_tensor(x, dtype=complex_of(DEFAULT_DTYPE) if np.iscomplexobj(x) else DEFAULT_DTYPE)


def convolve(x, h, padding: str = "full", axis: int = -1) -> torch.Tensor:
    """Convolution along ``axis`` with the kernel ``h`` (``"full"``, ``"same"`` or ``"valid"``)."""
    x, h = _t(x), _t(h)
    x = x.movedim(axis, -1)
    N, K = x.shape[-1], h.shape[-1]
    if K > N:
        raise ValueError("the kernel must not be longer than the input")
    n = N + K - 1
    nfft = 1 << (n - 1).bit_length()
    if x.is_complex() or h.is_complex():
        y = torch.fft.ifft(torch.fft.fft(x, nfft) * torch.fft.fft(h, nfft), nfft)[..., :n]
    else:
        y = torch.fft.irfft(torch.fft.rfft(x, nfft) * torch.fft.rfft(h, nfft), nfft)[..., :n]
    if padding == "same":
        a = (K - 1) // 2 if K % 2 else K // 2 - 1
        y = y[..., a:a + N]
    elif padding == "valid":
        y = y[..., K - 1:N]
    elif padding != "full":
        raise ValueError("padding must be 'full', 'same' or 'valid'")
    return y.movedim(-1, axis)


def upsample(x, sps: int, axis: int = -1) -> torch.Tensor:
    """Insert ``sps - 1`` zeros after every sample along ``axis``."""
    x = _t(x).movedim(axis, -1)
    y = torch.nn.functional.pad(x.unsqueeze(-1), (0, sps - 1)).flatten(-2)
    return y.movedim(-1, axis)


def downsample(x, sps: int, offset: int = 0, n_symbols: int | None = None, axis: int = -1) -> torch.Tensor:
    x = _t(x).movedim(axis, -1)[..., offset::sps]
    if n_symbols is not None:
        x = x[..., :n_symbols]
    return x.movedim(-1, axis)


def empirical_psd(x, oversampling: float = 1.0):
    """``(f, psd)`` as :func:`propagon.link.pulse.empirical_psd`."""
    x = _t(x)
    p = torch.abs(torch.fft.fft(x, norm="ortho")) ** 2
    if p.dim() > 1:
        p = p.reshape(-1, p.shape[-1]).mean(0)
    p = torch.fft.fftshift(p)
    f = torch.linspace(-0.5 * oversampling, 0.5 * oversampling, p.shape[-1], dtype=p.dtype, device=p.device)
    return f, p


def empirical_aclr(x, oversampling: float = 1.0, f_min: float = -0.5, f_max: float = 0.5) -> torch.Tensor:
    """Out-of-band over in-band power (bins on an edge count in neither); differentiable."""
    f, p = empirical_psd(x, oversampling)
    inb, out = (f > f_min) & (f < f_max), (f < f_min) | (f > f_max)
    return p[out].sum() / p[inb].sum()


class Filter(torch.nn.Module):
    """Pulse-shaping filter with optional trainable taps and window.

    ``Filter.rrc(span, sps, beta, trainable=True)`` starts from a root raised cosine and lets
    the optimiser change every tap; ``trainable_window=True`` learns a window instead (taps
    fixed). Call ``f(x, padding, conjugate)`` as the NumPy :class:`~propagon.link.pulse.Filter`.
    """

    def __init__(self, taps, sps: int, window=None, normalize: bool = True, trainable: bool = False,
                 trainable_window: bool = False):
        super().__init__()
        h = _t(taps)
        self.sps = int(sps)
        self.normalize = normalize
        self.taps = torch.nn.Parameter(h.clone(), requires_grad=trainable)
        w = None if window is None else torch.as_tensor(_np.window(window, h.shape[-1]), dtype=DEFAULT_DTYPE)
        if trainable_window:
            w = torch.ones(h.shape[-1], dtype=DEFAULT_DTYPE) if w is None else w
        self.window = None if w is None else torch.nn.Parameter(w, requires_grad=trainable_window)

    @classmethod
    def rc(cls, span, sps, beta, window=None, normalize=True, **kw):
        return cls(_np.Filter.rc(span, sps, beta).taps, sps, window, normalize, **kw)

    @classmethod
    def rrc(cls, span, sps, beta, window=None, normalize=True, **kw):
        return cls(_np.Filter.rrc(span, sps, beta).taps, sps, window, normalize, **kw)

    @classmethod
    def sinc(cls, span, sps, window=None, normalize=True, **kw):
        return cls(_np.Filter.sinc(span, sps).taps, sps, window, normalize, **kw)

    @property
    def length(self) -> int:
        return self.taps.shape[-1]

    @property
    def coefficients(self) -> torch.Tensor:
        h = self.taps
        if self.window is not None:
            h = h * self.window
        if self.normalize:
            h = h / torch.sqrt(torch.sum(torch.abs(h) ** 2))
        return h

    def forward(self, x, padding: str = "full", conjugate: bool = False, axis: int = -1) -> torch.Tensor:
        h = self.coefficients
        if conjugate and h.is_complex():
            h = h.conj()
        return convolve(x, h, padding, axis)

    def aclr(self, f_min: float = -0.5, f_max: float = 0.5) -> torch.Tensor:
        h = self.coefficients
        n = max(1024, h.shape[-1])
        c = torch.cat([h, torch.zeros(n - h.shape[-1], dtype=h.dtype, device=h.device)]).to(complex_of(h.real.dtype))
        return empirical_aclr(c, self.sps, f_min, f_max)

    def isi(self) -> torch.Tensor:
        """Residual ISI power of the filter with its matched filter (differentiable)."""
        h = self.coefficients
        g = convolve(h, torch.flip(h.conj() if h.is_complex() else h, (-1,)), "full")
        c = g.shape[-1] // 2
        k = torch.arange(c % self.sps, g.shape[-1], self.sps)
        side = k[k != c]
        return torch.sum(torch.abs(g[side]) ** 2) / torch.abs(g[c]) ** 2
