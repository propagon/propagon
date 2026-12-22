"""Discrete binary channels on tensors (Link 3.4).

:func:`bmc`, :func:`bsc`, :func:`z_channel` and :func:`bec` as :mod:`propagon.link.discrete`,
with gradients: a flip is drawn with a relaxed Bernoulli (Gumbel-softmax, ``temperature``)
whose hard value passes straight through, so that the loss of a decoder after the channel can
be differentiated with respect to the input bits and to the flip probabilities (for example to
learn which bit positions to protect). LLRs are ln P(x=0 | y) / P(x=1 | y).
"""
from __future__ import annotations

import torch

from ._core import DEFAULT_DTYPE

__all__ = ["bec", "bmc", "bsc", "z_channel"]

LLR_MAX = 100.0


def _f(v, like):
    return torch.as_tensor(v, dtype=like.dtype if like.is_floating_point() else DEFAULT_DTYPE, device=like.device)


def _flips(p, shape, temperature, generator, device):
    u = torch.rand(shape, dtype=p.dtype, device=device, generator=generator).clamp(1e-12, 1 - 1e-12)
    eps = 1e-12
    logit = torch.log(p + eps) - torch.log1p(-p + eps) + torch.log(u) - torch.log1p(-u)
    soft = torch.sigmoid(logit / temperature)
    hard = (logit > 0).to(p.dtype)
    return hard + (soft - soft.detach())     # exactly the hard value forward, the soft gradient backward


def bmc(x, p0, p1, generator=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX,
        temperature: float = 0.1) -> torch.Tensor:
    """Binary memoryless channel (a 0 flips with ``p0``, a 1 with ``p1``), differentiable."""
    x = torch.as_tensor(x)
    xf = x.to(DEFAULT_DTYPE) if not x.is_floating_point() else x
    b = (xf + 1) / 2 if bipolar else xf                                   # bits in {0, 1}
    p0, p1 = _f(p0, xf).clamp(0, 1), _f(p1, xf).clamp(0, 1)
    p = p0 + (p1 - p0) * b                                                # flip probability per bit
    e = _flips(torch.broadcast_to(p, b.shape), b.shape, temperature, generator, x.device)
    y = b + e - 2 * b * e                                                 # XOR, differentiable
    if llr:
        eps = torch.finfo(xf.dtype).eps
        q0, q1 = p0.clamp(eps, 1 - eps), p1.clamp(eps, 1 - eps)
        l0 = torch.log1p(-q0) - torch.log(q1)
        l1 = torch.log(q0) - torch.log1p(-q1)
        return (l0 + (l1 - l0) * y).clamp(-llr_max, llr_max)
    return 2 * y - 1 if bipolar else y


def bsc(x, p, generator=None, **kw) -> torch.Tensor:
    return bmc(x, p, p, generator, **kw)


def z_channel(x, p, generator=None, **kw) -> torch.Tensor:
    return bmc(x, 0.0, p, generator, **kw)


def bec(x, p, generator=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX,
        temperature: float = 0.1) -> torch.Tensor:
    """Binary erasure channel: output ``x`` or ``-1`` (``0`` bipolar) for an erasure; LLRs
    ``+-llr_max`` or 0. The erasure mask is straight-through (gradient w.r.t. ``p``)."""
    x = torch.as_tensor(x)
    xf = x.to(DEFAULT_DTYPE) if not x.is_floating_point() else x
    p = _f(p, xf).clamp(0, 1)
    er = _flips(torch.broadcast_to(p, xf.shape), xf.shape, temperature, generator, x.device)
    if llr:
        s = -xf if bipolar else 1 - 2 * xf                                # +1 for bit 0
        return (1 - er) * s * llr_max
    return xf * (1 - er) + (0.0 if bipolar else -1.0) * er
