"""Channels on tensors: AWGN, the channel per resource element or per sample, and TDL fading
generated on the device.

:func:`frequency_channel` and :func:`time_taps` turn any Propagon channel (3GPP drops, CDL/TDL,
ray-traced paths) into tensors with the NumPy code of :mod:`propagon.link.channel`;
:class:`TDLChannel` draws TR 38.901 TDL fading for a whole batch directly on the device
(sum of sinusoids per tap and antenna pair), for training loops that need new channels every
step without a trip through the CPU.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .. import channel as _np_ch
from ..numerology import Carrier
from ._core import ctensor, real_of, rtensor, tensor


def snr_to_n0(snr_db) -> torch.Tensor:
    """Noise variance per resource element for unit-energy symbols at ``snr_db`` (Es/N0)."""
    s = rtensor(snr_db)
    return 10.0 ** (-s / 10)


def ebno_to_snr(ebno_db, bits_per_symbol: int, code_rate: float = 1.0) -> torch.Tensor:
    return rtensor(ebno_db) + 10 * math.log10(bits_per_symbol * code_rate)


def complex_normal(shape, dtype=torch.complex128, device=None, generator=None) -> torch.Tensor:
    """Circularly symmetric complex Gaussian samples of unit variance."""
    rdt = real_of(dtype)
    w = torch.randn(tuple(shape) + (2,), dtype=rdt, device=device, generator=generator)
    return torch.view_as_complex(w * math.sqrt(0.5)).to(dtype)


def awgn(x, snr_db=None, n0=None, generator=None, noise=None) -> torch.Tensor:
    """``x`` plus complex white Gaussian noise of variance ``n0`` (or ``10^(-snr_db/10)``).

    ``n0`` may be a tensor that broadcasts against ``x`` (one value per batch entry, e.g. a
    sweep of SNRs on the leading axis). ``noise`` gives the unit-variance draw to use (common
    random numbers across SNRs).
    """
    x = ctensor(x)
    if n0 is None:
        n0 = snr_to_n0(snr_db)
    n0 = rtensor(n0, like=x)
    if noise is None:
        noise = complex_normal(x.shape, x.dtype, x.device, generator)
    return x + torch.sqrt(n0) * ctensor(noise, like=x)


def apply_channel_freq(grid, H, n0=0.0, generator=None) -> torch.Tensor:
    """Received grid ``(..., n_rx, n_sc, n_symbols)`` = H x (+ noise of variance ``n0``).

    ``grid`` is ``(..., n_tx, n_sc, n_symbols)`` and ``H`` ``(..., n_symbols, n_sc, n_rx, n_tx)``
    (as from :func:`frequency_channel`); leading axes broadcast.
    """
    g = ctensor(grid)
    Ht = ctensor(H, like=g)
    y = torch.einsum("...skru,...uks->...rks", Ht, g)
    if isinstance(n0, torch.Tensor) or n0:
        y = awgn(y, n0=n0, generator=generator)
    return y


def frequency_channel(channel, carrier: Carrier, n_slots: int = 1, start_time: float = 0.0, device=None,
                      dtype=None) -> torch.Tensor:
    """:func:`propagon.link.channel.frequency_channel` as a tensor ``(n_symbols, n_sc, n_rx, n_tx)``."""
    H = _np_ch.frequency_channel(channel, carrier, n_slots, start_time)
    return tensor(H, dtype=dtype, device=device)


def time_taps(channel, sample_rate: float, guard: int = 16, device=None):
    """:func:`propagon.link.channel.time_taps` as a tensor ``(T, n_rx, n_tx, n_taps)`` and the guard."""
    h, g = _np_ch.time_taps(channel, sample_rate, guard)
    return tensor(h, device=device), g


def apply_channel_time(x, taps, guard: int = 0, positions=None, n0=0.0, generator=None) -> torch.Tensor:
    """Pass signals ``(..., n_tx, n_samples)`` through taps ``(..., T, n_rx, n_tx, L)``.

    With one snapshot (T = 1) the channel is static (a batched convolution); otherwise
    ``positions`` (n_samples,) gives each sample's fractional snapshot index and the taps are
    interpolated linearly, as in :func:`propagon.link.channel.apply_channel_time`. The output
    ``(..., n_rx, n_samples)`` is aligned so that tap ``guard`` is delay zero.
    """
    x = ctensor(x)
    h = ctensor(taps, like=x)
    N = x.shape[-1]
    L = h.shape[-1]
    xp = torch.nn.functional.pad(x, (L, guard))
    m = torch.arange(N, device=x.device)
    idx = m[:, None] + guard - torch.arange(L, device=x.device)[None, :] + L      # (N, L)
    seg = xp[..., idx]                                                           # (..., U, N, L)
    if h.shape[-4] == 1:
        return _noise(torch.einsum("...rul,...unl->...rn", h[..., 0, :, :, :], seg), n0, generator)
    T = h.shape[-4]
    p = torch.zeros(N, dtype=real_of(x.dtype), device=x.device) if positions is None else rtensor(positions, like=x)
    i0 = torch.clamp(torch.floor(p).long(), 0, T - 1)
    i1 = torch.clamp(i0 + 1, max=T - 1)
    fr = (p - i0.to(p.dtype)).to(x.dtype)
    h0 = h.index_select(-4, i0)
    h1 = h.index_select(-4, i1)
    hs = h0 + fr[:, None, None, None] * (h1 - h0)                                # (..., N, R, U, L)
    return _noise(torch.einsum("...nrul,...unl->...rn", hs, seg), n0, generator)


def _noise(y, n0, generator):
    if isinstance(n0, torch.Tensor) or n0:
        return awgn(y, n0=n0, generator=generator)
    return y


class TDLChannel(torch.nn.Module):
    """TR 38.901 TDL fading drawn on the device for a whole batch.

    ``model`` is ``"A"``..``"E"`` (or a :class:`propagon.cdl.TDL`), ``delay_spread`` in s (default as
    :meth:`propagon.cdl.TDL.from_3gpp`: 100 ns, the LTE profiles keep their own) and
    ``max_doppler`` in Hz. The model is that of :meth:`propagon.cdl.TDL.channel`: each tap of
    each antenna pair fades by a sum of ``n_sinusoids`` sinusoids with random angles and phases
    (Jakes spectrum), the specular part of a Ricean tap rotates at 0.7 f_D with one phase on all
    antenna pairs, and optional ``rx_corr`` / ``tx_corr`` matrices correlate the antennas
    (Kronecker, Sec. 7.7.5.2). Total power is 1 per antenna pair.
    """

    def __init__(self, model="A", delay_spread: float | None = None, max_doppler: float = 0.0, n_rx: int = 1,
                 n_tx: int = 1, n_sinusoids: int = 32, k_factor_db: float | None = None, rx_corr=None,
                 tx_corr=None):
        super().__init__()
        from ...cdl import TDL, _sqrtm
        tdl = model if isinstance(model, TDL) else TDL.from_3gpp(model, delay_spread, k_factor_db)
        d, p, k = tdl.taps()
        self.name = tdl.name
        kk = np.asarray(k, float)
        kf = np.where(np.isinf(kk), 1e300, kk)
        self.register_buffer("delays", torch.as_tensor(np.asarray(d, float) - float(np.min(d))))
        self.register_buffer("powers", torch.as_tensor(np.asarray(p, float)))
        self.register_buffer("f_diff", torch.as_tensor(np.where(np.isinf(kk), 0.0, 1.0 / (1.0 + kf))))
        self.register_buffer("f_spec", torch.as_tensor(np.where(np.isinf(kk), 1.0, kf / (1.0 + kf))))
        self.max_doppler = float(max_doppler)
        self.n_rx, self.n_tx, self.M = int(n_rx), int(n_tx), int(n_sinusoids)
        eye = lambda n: np.eye(n)
        self.register_buffer("rx_sqrt", torch.as_tensor(_sqrtm(eye(n_rx) if rx_corr is None else np.asarray(rx_corr))
                                                        .astype(complex)))
        self.register_buffer("tx_sqrt", torch.as_tensor(_sqrtm(eye(n_tx) if tx_corr is None else np.asarray(tx_corr))
                                                        .astype(complex)))
        self.correlated = rx_corr is not None or tx_corr is not None

    def coefficients(self, times, batch: int = 1, generator=None, dtype=torch.complex128) -> torch.Tensor:
        """Tap coefficients ``(batch, len(times), n_rx, n_tx, n_taps)`` at ``times`` (s)."""
        dev = self.delays.device
        rdt = real_of(dtype)
        t = rtensor(times).to(dev, rdt).reshape(-1)
        P = self.delays.numel()
        shape = (batch, self.n_rx, self.n_tx, P)

        def u(*s):
            return (2 * torch.rand(*s, dtype=rdt, device=dev, generator=generator) - 1) * math.pi

        ang, ph = u(*shape, self.M), u(*shape, self.M)
        w = 2 * math.pi * self.max_doppler * torch.cos(ang)                          # (b, r, u, P, M)
        arg = w[..., None, :] * t[:, None] + ph[..., None, :]                         # (b, r, u, P, T, M)
        g = torch.polar(torch.ones_like(arg), arg).sum(-1) / math.sqrt(self.M)          # (b, r, u, P, T)
        g = g.to(dtype)
        if self.correlated:
            g = torch.einsum("ab,zbcpt,dc->zadpt", self.rx_sqrt.to(dtype), g, self.tx_sqrt.to(dtype))
        phs = u(batch, P)
        arg0 = 2 * math.pi * 0.7 * self.max_doppler * t[None, None, :] + phs[..., None]   # (b, P, T)
        spec = torch.polar(torch.ones_like(arg0), arg0).to(dtype)[:, None, None]
        h = torch.sqrt(self.powers.to(rdt))[:, None] * (torch.sqrt(self.f_diff.to(rdt))[:, None] * g +
                                                        torch.sqrt(self.f_spec.to(rdt))[:, None] * spec)
        return h.permute(0, 4, 1, 2, 3)                                               # (b, T, r, u, P)

    def frequency_response(self, carrier: Carrier, batch: int = 1, n_slots: int = 1, start_time: float = 0.0,
                           generator=None, dtype=torch.complex128) -> torch.Tensor:
        """Channel per resource element ``(batch, n_symbols, n_sc, n_rx, n_tx)`` (symbol centres)."""
        t = start_time + carrier.symbol_times(n_slots, where="centre")
        c = self.coefficients(t, batch, generator, dtype)
        f = torch.as_tensor(carrier.subcarrier_frequencies(), dtype=real_of(dtype), device=c.device)
        E = torch.polar(torch.ones((), dtype=f.dtype, device=c.device).expand(f.numel(), self.delays.numel()),
                        -2 * math.pi * f[:, None] * self.delays.to(f.dtype)[None, :]).to(dtype)
        return torch.einsum("fp,btrup->btfru", E, c)

    def forward(self, carrier: Carrier, batch: int = 1, n_slots: int = 1, generator=None):
        return self.frequency_response(carrier, batch, n_slots, generator=generator)


def rayleigh(shape, dtype=torch.complex128, device=None, generator=None) -> torch.Tensor:
    """I.i.d. Rayleigh block fading of unit power (e.g. ``(batch, n_rx, n_tx)``)."""
    return complex_normal(shape, dtype, device, generator)
