"""OFDM modulation and demodulation on tensors (TS 38.211 Clause 5.3.1).

Same signal as :mod:`propagon.link.ofdm` (unitary FFTs, the NR cyclic prefixes of each symbol,
optional WOLA windowing, an FFT window anywhere inside the CP), batched over leading axes and
differentiable. The per-symbol loops of the NumPy version become one gather (or scatter-add
with windowing) over precomputed sample indices.
"""
from __future__ import annotations

import numpy as np
import torch

from ..numerology import Carrier
from ..ofdm import _ramp
from ._core import ctensor


def resource_grid(carrier: Carrier, n_slots: int = 1, n_ports: int = 1, batch=(), dtype=torch.complex128,
                  device=None) -> torch.Tensor:
    """Empty grid ``(*batch, n_ports, n_sc, n_symbols)``."""
    batch = (batch,) if isinstance(batch, int) else tuple(batch)
    return torch.zeros(batch + (n_ports, carrier.n_sc, carrier.symbols_per_slot * n_slots), dtype=dtype,
                       device=device)


_PLANS: dict = {}


def _ckey(c: Carrier):
    return (c.n_rb, float(c.scs_khz), c.cp, c.nfft, c.n_start)


def _cached(name, carrier, *args):
    key = (name, _ckey(carrier)) + args
    if key not in _PLANS:
        if len(_PLANS) > 256:
            _PLANS.clear()
        _PLANS[key] = globals()[name](carrier, *args)
    return _PLANS[key]


def _tx_plan(carrier: Carrier, n_slots: int, first_slot: int, window: int):
    N = carrier.nfft
    cps = carrier.cp_lengths(n_slots, first_slot)
    total = int(np.sum(cps + N))
    pos = np.concatenate([[0], np.cumsum(cps + N)[:-1]])
    out_i, sym_i, smp_i, w = [], [], [], []
    up = _ramp(window) if window else None
    for s, cp in enumerate(cps.tolist()):
        n = np.arange(-cp, N + window)                     # sample of the periodic symbol
        L = n.size
        ww = np.ones(L)
        if window:
            ww[:window] *= up
            ww[-window:] *= up[::-1]
        o = pos[s] + np.arange(L)
        keep = o < total
        out_i.append(o[keep]); sym_i.append(np.full(keep.sum(), s)); smp_i.append((n % N)[keep]); w.append(ww[keep])
    return (np.concatenate(out_i), np.concatenate(sym_i), np.concatenate(smp_i), np.concatenate(w), total,
            carrier.fft_bins())


def ofdm_modulate(grid, carrier: Carrier, window: int = 0, first_slot: int = 0) -> torch.Tensor:
    """Time signal ``(..., n_ports, n_samples)`` of a grid ``(..., n_ports, n_sc, n_symbols)``.

    A 2-D grid ``(n_sc, n_symbols)`` gives a 1-D signal, as in the NumPy version.
    """
    g = ctensor(grid)
    K, S = g.shape[-2:]
    L = carrier.symbols_per_slot
    if K != carrier.n_sc or S % L:
        raise ValueError(f"grid must be (..., {carrier.n_sc}, k*{L}), got {tuple(g.shape)}")
    cps = carrier.cp_lengths(S // L, first_slot)
    if window < 0 or window > cps.min():
        raise ValueError(f"window must be 0..{cps.min()} samples (the shortest CP)")
    out_i, sym_i, smp_i, w, total, bins = _cached("_tx_plan", carrier, S // L, int(first_slot), int(window))
    N = carrier.nfft
    X = torch.zeros(g.shape[:-2] + (N, S), dtype=g.dtype, device=g.device)
    X[..., torch.as_tensor(bins, device=g.device), :] = g
    x = torch.fft.ifft(X, dim=-2) * np.sqrt(N)                         # (..., N, S)
    vals = x[..., torch.as_tensor(smp_i, device=g.device), torch.as_tensor(sym_i, device=g.device)]
    if not window:
        return vals                     # without windowing the samples come out in signal order
    vals = vals * torch.as_tensor(w, dtype=vals.real.dtype, device=g.device)
    out = torch.zeros(g.shape[:-2] + (total,), dtype=g.dtype, device=g.device)
    return out.index_add(-1, torch.as_tensor(out_i, device=g.device), vals)


def _rx_plan(carrier: Carrier, n_slots: int, first_slot: int, cp_fraction: float, timing_offset: int):
    N = carrier.nfft
    cps = carrier.cp_lengths(n_slots, first_slot)
    starts = carrier.symbol_starts(n_slots, first_slot)
    adv = np.array([round(cp_fraction * float(c)) for c in cps])
    a = starts + adv + timing_offset
    idx = a[:, None] + np.arange(N)[None, :]                           # (S, N)
    shift = cps - adv - timing_offset
    ramp = np.exp(2j * np.pi * np.arange(N)[None, :] * shift[:, None] / N)   # (S, N)
    bins = carrier.fft_bins()
    return idx, ramp[:, bins], bins


def ofdm_demodulate(x, carrier: Carrier, n_slots: int | None = None, cp_fraction: float = 0.75,
                    timing_offset: int = 0, first_slot: int = 0) -> torch.Tensor:
    """Grid ``(..., n_rx, n_sc, n_symbols)`` from a time signal ``(..., n_rx, n_samples)``."""
    y = ctensor(x)
    T = y.shape[-1]
    if n_slots is None:
        n_slots = 1
        while carrier.slot_samples(n_slots + 1, first_slot) <= T:
            n_slots += 1
    idx, ramp, bins = _cached("_rx_plan", carrier, int(n_slots), int(first_slot), float(cp_fraction),
                                int(timing_offset))
    pad = max(0, int(idx.max()) + 1 - T)
    if pad:
        y = torch.nn.functional.pad(y, (0, pad))
    seg = y[..., torch.as_tensor(idx, device=y.device)]                # (..., S, N)
    F = torch.fft.fft(seg, dim=-1) / np.sqrt(carrier.nfft)
    out = F[..., torch.as_tensor(bins, device=y.device)] * torch.as_tensor(ramp, dtype=y.dtype, device=y.device)
    return out.transpose(-1, -2)                                       # (..., n_sc, S)


class OFDMModulator(torch.nn.Module):
    """Block form of :func:`ofdm_modulate`."""

    def __init__(self, carrier: Carrier, window: int = 0):
        super().__init__()
        self.carrier, self.window = carrier, int(window)

    def forward(self, grid, first_slot: int = 0):
        return ofdm_modulate(grid, self.carrier, self.window, first_slot)


class OFDMDemodulator(torch.nn.Module):
    """Block form of :func:`ofdm_demodulate`."""

    def __init__(self, carrier: Carrier, cp_fraction: float = 0.75):
        super().__init__()
        self.carrier, self.cp_fraction = carrier, float(cp_fraction)

    def forward(self, x, n_slots=None, timing_offset: int = 0, first_slot: int = 0):
        return ofdm_demodulate(x, self.carrier, n_slots, self.cp_fraction, timing_offset, first_slot)
