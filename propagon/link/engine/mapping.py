"""Modulation mapper and soft demapper on tensors (TS 38.211 Clause 5.1).

Same schemes, bit order and LLR sign as :mod:`propagon.link.modulation`
(``LLR = ln P(b=0|y) / P(b=1|y)``), batched over any leading axes and differentiable with
respect to the received symbols and the noise variance.
"""
from __future__ import annotations

from functools import lru_cache

import math

import numpy as np
import torch

from .. import modulation as _np_mod
from ._core import complex_of, ctensor, real_of, rtensor, tensor


@lru_cache(maxsize=64)
def _np_axis(scheme: str):
    lv, lab = _np_mod.axis_levels(scheme)
    return np.asarray(lv, float), np.asarray(lab, bool)


def _axis(scheme, like):
    lv, lab = _np_axis(scheme)
    rdt = real_of(like.dtype)
    levels = torch.as_tensor(lv, dtype=rdt, device=like.device)
    # mask (m, 2, L): bit j equal to 0 / 1 at level l
    m = torch.as_tensor(np.stack([~lab.T, lab.T], axis=1), device=like.device)
    return levels, m


def constellation(scheme: str, dtype=torch.complex128, device=None):
    """All points in bit-label order and their labels, as tensors: ``(points (M,), labels (M, q))``."""
    pts, lab = _np_mod.constellation(scheme)
    return (torch.as_tensor(np.asarray(pts), device=device).to(dtype),
            torch.as_tensor(np.asarray(lab, np.int64), device=device))


def modulate(bits, scheme: str, dtype=None) -> torch.Tensor:
    """Bits ``(..., n q)`` (0/1) to symbols ``(..., n)``; any leading batch shape.

    pi/2-BPSK rotates symbol i of the last axis by ``j^(i mod 2)``.
    """
    sch = _np_mod.scheme_name(scheme)
    q = _np_mod.BITS[sch]
    b = tensor(bits)
    if b.shape[-1] % q:
        raise ValueError(f"{b.shape[-1]} bits is not a multiple of {q} ({sch})")
    cdt = dtype or complex_of(b.dtype if b.is_floating_point() else torch.float64)
    pts, _ = constellation("bpsk" if sch == "pi/2-bpsk" else sch, cdt, b.device)
    B = b.reshape(b.shape[:-1] + (-1, q)).to(torch.int64)
    w = 1 << torch.arange(q - 1, -1, -1, device=b.device)
    d = pts[(B * w).sum(-1)]
    if sch == "pi/2-bpsk":
        rot = torch.tensor([1, 1j], dtype=cdt, device=b.device)
        d = d * rot[torch.arange(d.shape[-1], device=b.device) % 2]
    return d


def _axis_llr(y, levels, mask, n0, maxlog):
    """LLRs (..., n, m) of the bits of one axis; y and n0 real (..., n)."""
    d = -(y[..., None] - levels) ** 2 / n0[..., None]                   # (..., n, L)
    neg = torch.tensor(-float("inf"), dtype=d.dtype, device=d.device)
    D = torch.where(mask, d[..., None, None, :], neg)                    # (..., n, m, 2, L)
    r = D.amax(-1) if maxlog else torch.logsumexp(D, -1)
    return r[..., 0] - r[..., 1]


def demodulate(symbols, scheme: str, noise_var=1e-2, method: str = "exact",
               start_index: int = 0) -> torch.Tensor:
    """Soft demapper: LLRs ``(..., n q)`` of symbols ``(..., n)`` (exact or max-log).

    ``noise_var`` is the complex noise variance per symbol, broadcastable to ``symbols``.
    """
    sch = _np_mod.scheme_name(scheme)
    if method not in ("exact", "maxlog"):
        raise ValueError("method must be 'exact' or 'maxlog'")
    y = ctensor(symbols)
    n0 = rtensor(noise_var, like=y)
    n0 = torch.clamp(torch.broadcast_to(n0, y.shape), min=1e-30)
    if sch in ("bpsk", "pi/2-bpsk"):
        if sch == "pi/2-bpsk":
            i = torch.arange(y.shape[-1], device=y.device) + int(start_index)
            y = y * torch.where(i % 2 == 1, torch.tensor(-1j, dtype=y.dtype, device=y.device),
                                torch.tensor(1, dtype=y.dtype, device=y.device))
        return 4 * (y.real + y.imag) / math.sqrt(2) / n0
    levels, mask = _axis(sch, y)
    ml = method == "maxlog"
    li = _axis_llr(y.real, levels, mask, n0, ml)
    lq = _axis_llr(y.imag, levels, mask, n0, ml)
    out = torch.stack([li, lq], dim=-1)                                   # (..., n, m, 2)
    return out.reshape(y.shape[:-1] + (-1,))


def hard_decision(symbols, scheme: str, start_index: int = 0) -> torch.Tensor:
    """Nearest-point bit decisions (int8)."""
    return (demodulate(symbols, scheme, 1.0, "maxlog", start_index) < 0).to(torch.int8)


def random_bits(shape, generator=None, device=None) -> torch.Tensor:
    """Uniform random bits (float, 0/1) of ``shape`` drawn on ``device``."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return torch.randint(0, 2, shape, generator=generator, device=device).to(torch.float64)


class Mapper(torch.nn.Module):
    """Block form of :func:`modulate`."""

    def __init__(self, scheme: str):
        super().__init__()
        self.scheme = _np_mod.scheme_name(scheme)
        self.bits_per_symbol = _np_mod.BITS[self.scheme]

    def forward(self, bits):
        return modulate(bits, self.scheme)


class Demapper(torch.nn.Module):
    """Block form of :func:`demodulate`; ``llr_scale`` (optional, trainable) multiplies the LLRs."""

    def __init__(self, scheme: str, method: str = "exact", trainable_scale: bool = False):
        super().__init__()
        self.scheme = _np_mod.scheme_name(scheme)
        self.method = method
        self.llr_scale = torch.nn.Parameter(torch.ones((), dtype=torch.float64), requires_grad=trainable_scale)

    def forward(self, y, noise_var):
        return self.llr_scale * demodulate(y, self.scheme, noise_var, self.method)
