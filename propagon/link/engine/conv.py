"""Convolutional and turbo codes on tensors: Viterbi, BCJR and iterative turbo decoding.

The trellis comes from :func:`propagon.link.conv.conv_code`; decoding runs batched on the
device of the LLRs.  BCJR (log-MAP or max-log-MAP) and turbo decoding are differentiable
with respect to the input LLRs (and to a trainable extrinsic scale in :class:`TurboDecoder`).
Encoders run the NumPy encoders (encoding needs no gradient).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import conv as _np_conv
from .. import turbo as _np_turbo
from ..conv import ConvCode, conv_code, lte_conv_code
from ..turbo import TurboCode, turbo_code
from ._core import rtensor

__all__ = [
    "BCJRDecoder",
    "ConvCode",
    "TurboCode",
    "TurboDecoder",
    "bcjr_decode",
    "conv_code",
    "conv_encode",
    "lte_conv_code",
    "turbo_code",
    "turbo_decode",
    "turbo_encode",
    "viterbi_decode",
]


def _bits_out(fn, bits, *args, **kw):
    dev = bits.device if isinstance(bits, torch.Tensor) else None
    b = bits.detach().cpu().numpy() if isinstance(bits, torch.Tensor) else np.asarray(bits)
    return torch.as_tensor(fn(b, *args, **kw), device=dev)


def conv_encode(bits, code: ConvCode, termination: str = "none") -> torch.Tensor:
    """Tensor form of :func:`propagon.link.conv.conv_encode`."""
    return _bits_out(_np_conv.conv_encode, bits, code, termination)


def turbo_encode(bits, code: TurboCode) -> torch.Tensor:
    """Tensor form of :func:`propagon.link.turbo.turbo_encode`."""
    return _bits_out(_np_turbo.turbo_encode, bits, code)


class _Trellis:
    def __init__(self, code, device):
        self.ns = torch.as_tensor(code.next_state, device=device)
        self.ps = torch.as_tensor(code.prev_state, device=device)
        self.pu = torch.as_tensor(code.prev_input, device=device)
        self.flush = torch.as_tensor(code.flush.astype(np.int64), device=device)
        self.sgn = torch.as_tensor(_np_conv._signs(code), device=device)


def _steps(llr, code):
    L = rtensor(llr)
    lead, N = L.shape[:-1], L.shape[-1]
    if N % code.n:
        raise ValueError(f"codeword length {N} is not a multiple of n = {code.n}")
    return lead, L.reshape(-1, N // code.n, code.n)


def viterbi_decode(llr, code: ConvCode, termination: str = "none", soft: bool = True) -> torch.Tensor:
    """Tensor form of :func:`propagon.link.conv.viterbi_decode` (no gradient)."""
    _np_conv._check_term(termination, code)
    with torch.no_grad():
        lead, L = _steps(llr, code)
        if not soft:
            L = torch.sign(L)
        T = L.shape[1]
        k = T - (code.K - 1) if termination == "zero" else T
        if termination == "tail-biting":
            u = _viterbi(torch.cat([L, L, L], 1), code, None)[:, T:2 * T]
        else:
            u = _viterbi(L, code, 0 if termination == "zero" else None, True)
        return u[:, :k].reshape(lead + (k,))


def _viterbi(L, code, end_state, start_zero=False):
    tr = _trellis(code, L.device)
    B, T, _ = L.shape
    S = code.n_states
    sgn = tr.sgn.to(L.dtype)
    metric = torch.zeros(B, S, dtype=L.dtype, device=L.device)
    if start_zero:
        metric[:, 1:] = -torch.inf
    dec = torch.zeros(T, B, S, dtype=torch.long, device=L.device)
    for t in range(T):
        bm = (0.5 * L[:, t] @ sgn).reshape(B, S, 2)
        cand = metric[:, tr.ps] + bm[:, tr.ps, tr.pu]
        metric, d = cand.max(dim=-1)
        metric = metric - metric.max(dim=1, keepdim=True).values
        dec[t] = d
    st = torch.full((B,), end_state, device=L.device) if end_state is not None else metric.argmax(dim=1)
    u = torch.zeros(B, T, dtype=torch.int8, device=L.device)
    rows = torch.arange(B, device=L.device)
    for t in range(T - 1, -1, -1):
        d = dec[t, rows, st]
        u[:, t] = tr.pu[st, d].to(torch.int8)
        st = tr.ps[st, d]
    return u


#: Metric of impossible trellis states (finite so that gradients stay defined).
NEG = -1e10


def _lse(a, b, exact):
    return torch.logaddexp(a, b) if exact else torch.maximum(a, b)


def _norm(a):
    return torch.clamp(a - a.max(dim=1, keepdim=True).values.detach(), min=NEG)


_TRELLIS = {}


def _trellis(code, device):
    key = (id(code), str(device))
    if key not in _TRELLIS or _TRELLIS[key][0] is not code:
        _TRELLIS[key] = (code, _Trellis(code, device))
    return _TRELLIS[key][1]


def _bcjr(L, La, code, termination, algorithm):
    """A-posteriori LLRs of every trellis step: L (B, T, n), La (B, T)."""
    exact = {"map": True, "log": True, "maxlog": False}[algorithm]
    tr = _trellis(code, L.device)
    B, T, _ = L.shape
    S = code.n_states
    k = T - (code.K - 1) if termination == "zero" else T
    sgn = tr.sgn.to(L.dtype)
    pm = torch.tensor([1.0, -1.0], dtype=L.dtype, device=L.device)
    gam = (0.5 * L @ sgn).reshape(B, T, S, 2) + 0.5 * La[:, :, None, None] * pm
    if termination == "zero" and T > k:
        allow = torch.zeros(S, 2, dtype=torch.bool, device=L.device)
        allow[torch.arange(S, device=L.device), tr.flush] = True
        tail = torch.where(allow, gam[:, k:], torch.full_like(gam[:, k:], NEG))
        gam = torch.cat([gam[:, :k], tail], dim=1)
    ps, pu, ns = tr.ps, tr.pu, tr.ns
    # branch metrics arranged by destination state (forward) and by origin state (backward)
    gf0 = gam[:, :, ps[:, 0], pu[:, 0]].unbind(1)
    gf1 = gam[:, :, ps[:, 1], pu[:, 1]].unbind(1)
    gb0, gb1 = gam[..., 0].unbind(1), gam[..., 1].unbind(1)
    p0, p1, n0, n1 = ps[:, 0], ps[:, 1], ns[:, 0], ns[:, 1]

    def fwd(a, t):
        return _norm(_lse(a[:, p0] + gf0[t], a[:, p1] + gf1[t], exact))

    def bwd(b, t):
        return _norm(_lse(gb0[t] + b[:, n0], gb1[t] + b[:, n1], exact))

    if termination == "tail-biting":
        a = torch.zeros(B, S, dtype=L.dtype, device=L.device)
        for t in range(T):
            a = fwd(a, t)
    else:
        a = torch.full((B, S), NEG, dtype=L.dtype, device=L.device)
        a[:, 0] = 0.0
    alphas = [a]
    for t in range(T - 1):
        a = fwd(a, t)
        alphas.append(a)
    if termination == "zero":
        b = torch.full((B, S), NEG, dtype=L.dtype, device=L.device)
        b[:, 0] = 0.0
    else:
        b = torch.zeros(B, S, dtype=L.dtype, device=L.device)
    if termination == "tail-biting":
        for t in range(T - 1, -1, -1):
            b = bwd(b, t)
    betas = [b]                                        # beta_{t+1} for t = T-1 ... 0
    for t in range(T - 1, 0, -1):
        b = bwd(b, t)
        betas.append(b)
    A = torch.stack(alphas, 1)                         # (B, T, S) alpha_t
    Bn = torch.stack(betas[::-1], 1)                   # (B, T, S) beta_{t+1}
    m0 = A + gam[..., 0] + Bn[:, :, n0]
    m1 = A + gam[..., 1] + Bn[:, :, n1]
    if exact:
        return torch.logsumexp(m0, dim=2) - torch.logsumexp(m1, dim=2)
    return m0.max(dim=2).values - m1.max(dim=2).values


def bcjr_decode(llr, code: ConvCode, termination: str = "none", prior=None, algorithm: str = "map",
                hard_out: bool = False) -> torch.Tensor:
    """Tensor form of :func:`propagon.link.conv.bcjr_decode` (differentiable)."""
    _np_conv._check_term(termination, code)
    lead, L = _steps(llr, code)
    B, T, _ = L.shape
    k = T - (code.K - 1) if termination == "zero" else T
    La = torch.zeros(B, T, dtype=L.dtype, device=L.device)
    if prior is not None:
        La = torch.cat([rtensor(prior, like=L).reshape(B, k), La[:, k:]], dim=1)
    app = _bcjr(L, La, code, termination, algorithm)[:, :k]
    out = (app < 0).to(torch.int8) if hard_out else app
    return out.reshape(lead + (k,))


class BCJRDecoder(torch.nn.Module):
    """Block form of :func:`bcjr_decode`."""

    def __init__(self, code: ConvCode, termination: str = "none", algorithm: str = "map", hard_out: bool = False):
        super().__init__()
        self.code, self.termination, self.algorithm, self.hard_out = code, termination, algorithm, hard_out

    def forward(self, llr, prior=None):
        return bcjr_decode(llr, self.code, self.termination, prior, self.algorithm, self.hard_out)


def _split(L, code):
    B, k, m = L.shape[0], code.k, code.m
    nb = (2 if code.rate_half else 3) * k
    body = L[:, :nb].reshape(B, k, -1)
    sys = body[:, :, 0]
    z = torch.zeros(B, m, dtype=L.dtype, device=L.device)
    if code.rate_half:
        p1 = torch.zeros(B, k, dtype=L.dtype, device=L.device)
        p2 = torch.zeros(B, k, dtype=L.dtype, device=L.device)
        p1[:, 0::2] = body[:, 0::2, 1]
        p2[:, 1::2] = body[:, 1::2, 1]
    else:
        p1, p2 = body[:, :, 1], body[:, :, 2]
    tails = {"x": [z[:, 0]] * m, "z": [z[:, 0]] * m, "x'": [z[:, 0]] * m, "z'": [z[:, 0]] * m}
    for pos, (a, j) in enumerate(_np_turbo._tail_layout(code)):
        tails[a] = tails[a][:j] + [L[:, nb + pos]] + tails[a][j + 1:]
    st = lambda a: torch.stack(tails[a], dim=1)
    return sys, torch.cat([p1, st("z")], 1), torch.cat([p2, st("z'")], 1), st("x"), st("x'")


def turbo_decode(llr, code: TurboCode, num_iter: int = 6, algorithm: str = "map", hard_out: bool = True,
                 ext_scale=1.0, crc=None, return_iterations: bool = False):
    """Tensor form of :func:`propagon.link.turbo.turbo_decode`; ``ext_scale`` may be a tensor
    (a trainable parameter).  CRC early stopping is applied only without gradients."""
    from .crc import crc_check
    L = rtensor(llr)
    lead = L.shape[:-1]
    if L.shape[-1] != code.n:
        raise ValueError(f"expected n = {code.n} LLRs, got {L.shape[-1]}")
    L = L.reshape(-1, code.n)
    B, k, m = L.shape[0], code.k, code.m
    perm = torch.as_tensor(code.interleaver.perm, device=L.device)
    inv = torch.as_tensor(code.interleaver.inverse, device=L.device)
    sys, p1, p2, xt, xt2 = _split(L, code)
    sys2 = sys[:, perm]
    Lc1 = torch.stack([torch.cat([sys, xt], 1), p1], -1)
    Lc2 = torch.stack([torch.cat([sys2, xt2], 1), p2], -1)
    zt = torch.zeros(B, m, dtype=L.dtype, device=L.device)
    ext2 = torch.zeros(B, k, dtype=L.dtype, device=L.device)
    app = sys
    grad = torch.is_grad_enabled() and (L.requires_grad or (isinstance(ext_scale, torch.Tensor) and ext_scale.requires_grad))
    active = torch.ones(B, dtype=torch.bool, device=L.device)
    iters = torch.zeros(B, dtype=torch.long, device=L.device)
    for _ in range(int(num_iter)):
        if crc is not None and not grad:
            idx = torch.nonzero(active).flatten()
            if idx.numel() == 0:
                break
        else:
            idx = torch.arange(B, device=L.device)
        La1 = torch.cat([ext2[idx], zt[idx]], 1)
        a1 = _bcjr(Lc1[idx], La1, code.rsc, "zero", algorithm)[:, :k]
        e1 = ext_scale * (a1 - ext2[idx] - sys[idx])
        e1i = e1[:, perm]
        a2 = _bcjr(Lc2[idx], torch.cat([e1i, zt[idx]], 1), code.rsc, "zero", algorithm)[:, :k]
        e2 = ext_scale * (a2 - e1i - sys2[idx])
        if idx.numel() == B:
            ext2 = e2[:, inv]
            app = a2[:, inv]
        else:
            ext2 = ext2.index_copy(0, idx, e2[:, inv])
            app = app.index_copy(0, idx, a2[:, inv])
        iters[idx] += 1
        if crc is not None and not grad:
            ok = crc_check((app[idx] < 0).to(torch.int8), crc).to(torch.bool)
            active[idx[ok]] = False
    out = (app < 0).to(torch.int8) if hard_out else app
    out = out.reshape(lead + (k,))
    return (out, iters.reshape(lead)) if return_iterations else out


class TurboDecoder(torch.nn.Module):
    """Block form of :func:`turbo_decode`; with ``trainable=True`` the extrinsic scale is learnt."""

    def __init__(self, code: TurboCode, num_iter: int = 6, algorithm: str = "map", hard_out: bool = False,
                 ext_scale: float = 1.0, trainable: bool = False):
        super().__init__()
        self.code, self.num_iter, self.algorithm, self.hard_out = code, int(num_iter), algorithm, hard_out
        self.ext_scale = torch.nn.Parameter(torch.tensor(float(ext_scale), dtype=torch.float64),
                                            requires_grad=trainable)

    def forward(self, llr):
        return turbo_decode(llr, self.code, self.num_iter, self.algorithm, self.hard_out, self.ext_scale)
