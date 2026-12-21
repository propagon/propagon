"""Belief propagation on tensors: any parity-check matrix, weighted (trainable) BP, polar BP.

* :func:`bp_decode` / :class:`BPDecoder` - flooding BP on the Tanner graph of any ``H`` with
  the check-node rules of :func:`propagon.link.bp.bp_decode`.  :class:`BPDecoder` with
  ``trainable=True`` learns one weight per edge (or per edge and iteration) on the
  variable-to-check messages: weighted BP (Nachmani et al. 2016), trained with
  :func:`bp_multiloss` (BCE after every iteration).
* :func:`polar_bp_decode` / :class:`PolarBPDecoder` - BP on the polar factor graph.

All decoders are differentiable with respect to their input LLRs; early stopping is used only
when no gradient is needed.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from .. import bp as _np_bp
from .. import polar as _np_polar
from ._core import rtensor

__all__ = ["BPDecoder", "BPResult", "PolarBPDecoder", "bp_decode", "bp_multiloss", "polar_bp_decode"]

LLR_MAX = _np_bp.LLR_MAX


class BPResult(NamedTuple):
    bits: torch.Tensor        # (..., n)
    llr: torch.Tensor         # (..., n) a-posteriori LLRs
    iterations: torch.Tensor  # (...)
    converged: torch.Tensor   # (...)
    history: list             # a-posteriori LLRs (B, n) after every iteration (keep_history)


def _exclusive_prod(t):
    """Product of all other entries on the last axis (differentiable, no division)."""
    ones = torch.ones_like(t[..., :1])
    pre = torch.cumprod(torch.cat([ones, t[..., :-1]], -1), -1)
    suf = torch.flip(torch.cumprod(torch.cat([ones, torch.flip(t[..., 1:], [-1])], -1), -1), [-1])
    return pre * suf


def _phi(x):
    x = torch.clamp(x, 1e-12, LLR_MAX)
    return -torch.log(torch.tanh(0.5 * x))


def check_update(Q, valid, rule="bp", alpha=0.75, beta=0.5):
    """Extrinsic check-to-variable messages from padded messages Q (B, M, dc); ``valid`` marks real edges."""
    a = torch.where(valid, Q.abs(), torch.full_like(Q, torch.inf))
    neg = (Q < 0) & valid
    par = (neg.sum(-1, keepdim=True) % 2).bool()
    sgn = torch.where(neg ^ par, -1.0, 1.0).to(Q.dtype)
    if rule == "bp":
        t = torch.where(valid, torch.tanh(0.5 * torch.clamp(a, max=LLR_MAX)), torch.ones_like(Q))
        prod = _exclusive_prod(t)
        mag = 2.0 * torch.atanh(torch.clamp(prod, max=1.0 - 1e-16))
    elif rule == "bp-phi":
        p = torch.where(valid, _phi(a), torch.zeros_like(Q))
        mag = _phi(torch.clamp(p.sum(-1, keepdim=True) - p, min=1e-12))
    elif rule in ("ms", "nms", "oms"):
        top2 = torch.topk(a, 2, dim=-1, largest=False).values if a.shape[-1] > 1 else torch.cat([a, a], -1)
        m1, m2 = top2[..., :1], top2[..., 1:2]
        first = (a == m1) & (torch.cumsum((a == m1).to(torch.int8), -1) == 1)
        mag = torch.where(first, m2, m1)
        if rule == "nms":
            mag = mag * alpha
        elif rule == "oms":
            mag = torch.clamp(mag - beta, min=0.0)
    else:
        raise ValueError(f"rule must be one of {_np_bp.CN_RULES}")
    return torch.clamp(sgn * mag, -LLR_MAX, LLR_MAX)


class _Graph:
    def __init__(self, H, device):
        g = _np_bp._graph(H)
        self.np = g
        self.E = g.n_edges
        self.cols = torch.as_tensor(g.cols, device=device)
        self.check_edges = torch.as_tensor(g.check_edges, device=device)
        self.valid = self.check_edges < self.E
        self.var_edges = torch.as_tensor(g.var_edges, device=device)
        self.Ht = torch.as_tensor(g.H.T.astype(np.float32), device=device)


_GRAPHS = {}


def _graph(H, device):
    key = (id(H), str(device))
    if key not in _GRAPHS or _GRAPHS[key][0] is not H:
        _GRAPHS[key] = (H, _Graph(H, device))
    return _GRAPHS[key][1]


def bp_decode(llr, H, max_iter: int = 20, rule: str = "bp", alpha=0.75, beta=0.5, weights=None,
              early_stop: bool = True, keep_history: bool = False) -> BPResult:
    """Tensor form of :func:`propagon.link.bp.bp_decode`; ``weights`` (E,) or (max_iter, E) may be
    trainable tensors.  ``keep_history`` keeps the a-posteriori LLRs of every iteration."""
    L = rtensor(llr)
    lead, n = L.shape[:-1], L.shape[-1]
    g = _graph(H, L.device)
    L = torch.clamp(L.reshape(-1, n), -LLR_MAX, LLR_MAX)
    B, E = L.shape[0], g.E
    grad = torch.is_grad_enabled() and (L.requires_grad or (isinstance(weights, torch.Tensor) and weights.requires_grad)
                                        or any(isinstance(v, torch.Tensor) and v.requires_grad for v in (alpha, beta)))
    w = None if weights is None else rtensor(weights, like=L)
    c2v = torch.zeros(B, E, dtype=L.dtype, device=L.device)
    total = L
    done = torch.zeros(B, dtype=torch.bool, device=L.device)
    iters = torch.zeros(B, dtype=torch.long, device=L.device)
    pad = torch.zeros(B, 1, dtype=L.dtype, device=L.device)
    hist = []
    for it in range(int(max_iter)):
        v2c = total[:, g.cols] - c2v
        if w is not None:
            v2c = v2c * (w[it] if w.dim() == 2 else w)
        v2c = torch.clamp(v2c, -LLR_MAX, LLR_MAX)
        Q = torch.cat([v2c, pad], 1)[:, g.check_edges]
        new = check_update(Q, g.valid, rule, alpha, beta)[:, g.valid]
        act = (~done)[:, None]
        c2v = torch.where(act, new, c2v)
        C = torch.cat([c2v, pad], 1)[:, g.var_edges].sum(-1)
        total = torch.where(act, L + C, total)
        iters = iters + (~done).long()
        if keep_history:
            hist.append(total)
        if early_stop and not grad:
            hard = (total < 0).to(torch.float32)
            done = done | ~((hard @ g.Ht) % 2).bool().any(1)
            if bool(done.all()):
                break
    hard = (total < 0).to(torch.float32)
    ok = ~((hard @ g.Ht) % 2).bool().any(1)
    return BPResult((total < 0).to(torch.int8).reshape(lead + (n,)), total.reshape(lead + (n,)),
                    iters.reshape(lead), ok.reshape(lead), hist)


def bp_multiloss(history, bits) -> torch.Tensor:
    """Mean binary cross-entropy of the a-posteriori LLRs after every iteration (multi-loss
    training of weighted BP); ``bits`` are the transmitted code bits."""
    b = rtensor(bits, like=history[0])
    return sum(torch.nn.functional.binary_cross_entropy_with_logits(-h, b) for h in history) / len(history)


class BPDecoder(torch.nn.Module):
    """Block form of :func:`bp_decode`; ``trainable=True`` learns edge weights (weighted BP).

    ``per_iteration=True`` gives every iteration its own weights.  The trained weights run in
    the NumPy decoder as ``bp_decode(..., weights=dec.weights.detach().numpy())``.
    """

    def __init__(self, H, max_iter: int = 20, rule: str = "bp", trainable: bool = False,
                 per_iteration: bool = False, early_stop: bool = True):
        super().__init__()
        self.H = (np.asarray(H) % 2).astype(np.int8)
        self.max_iter, self.rule, self.early_stop = int(max_iter), rule, bool(early_stop)
        E = int(self.H.sum())
        shape = (self.max_iter, E) if per_iteration else (E,)
        self.weights = torch.nn.Parameter(torch.ones(shape, dtype=torch.float64), requires_grad=trainable)

    def forward(self, llr, keep_history: bool = False) -> BPResult:
        w = self.weights if self.weights.requires_grad or not torch.all(self.weights == 1) else None
        return bp_decode(llr, self.H, self.max_iter, self.rule, weights=w, early_stop=self.early_stop,
                         keep_history=keep_history)


# --------------------------------------------------------------------------------- polar BP
def _bp_f(a, b, exact):
    if exact:
        t = torch.tanh(0.5 * a) * torch.tanh(0.5 * b)
        return 2.0 * torch.atanh(torch.clamp(t, -1 + 1e-15, 1 - 1e-15))
    return torch.sign(a) * torch.sign(b) * torch.minimum(a.abs(), b.abs())


def _transform_t(u):
    x = u.clone()
    B, N = x.shape
    h = 1
    while h < N:
        v = x.reshape(B, N // (2 * h), 2, h)
        x = torch.stack([v[:, :, 0] ^ v[:, :, 1], v[:, :, 1]], 2).reshape(B, N)
        h *= 2
    return x


def polar_bp_decode(llr, code, n_iter: int = 20, rule: str = "bp", early_stop: bool = True,
                    hard_out: bool = True, return_iterations: bool = False):
    """Tensor form of :func:`propagon.link.polar.polar_bp_decode` (differentiable without
    ``hard_out``)."""
    exact = {"bp": True, "ms": False}[rule]
    is_code = isinstance(code, _np_polar.PolarCode)
    frozen = code.frozen if is_code else np.asarray(code, bool)
    N = frozen.size
    n = N.bit_length() - 1
    y = rtensor(llr)
    lead = y.shape[:-1]
    big = _np_polar.LLR_FROZEN
    y = torch.clamp(y.reshape(-1, N), -big, big)
    B = y.shape[0]
    grad = torch.is_grad_enabled() and y.requires_grad
    Lm = [torch.zeros_like(y) for _ in range(n)] + [y]
    fz = torch.as_tensor(frozen, device=y.device)
    Rm = [torch.where(fz, big, 0.0).to(y.dtype).expand(B, N)] + [torch.zeros_like(y) for _ in range(n)]
    active = torch.ones(B, dtype=torch.bool, device=y.device)
    iters = torch.zeros(B, dtype=torch.long, device=y.device)
    sh = lambda t, h: t.reshape(B, N // (2 * h), 2, h)
    for _ in range(int(n_iter)):
        if early_stop and not grad and not bool(active.any()):
            break
        act = active[:, None]
        for j in range(n - 1, -1, -1):
            h = 1 << j
            Lr, Rl = sh(Lm[j + 1], h), sh(Rm[j], h)
            o0 = _bp_f(Lr[:, :, 0], Lr[:, :, 1] + Rl[:, :, 1], exact)
            o1 = _bp_f(Lr[:, :, 0], Rl[:, :, 0], exact) + Lr[:, :, 1]
            new = torch.clamp(torch.stack([o0, o1], 2).reshape(B, N), -big, big)
            Lm[j] = torch.where(act, new, Lm[j])
        for j in range(n):
            h = 1 << j
            Lr, Rl = sh(Lm[j + 1], h), sh(Rm[j], h)
            o0 = _bp_f(Rl[:, :, 0], Lr[:, :, 1] + Rl[:, :, 1], exact)
            o1 = _bp_f(Rl[:, :, 0], Lr[:, :, 0], exact) + Rl[:, :, 1]
            new = torch.clamp(torch.stack([o0, o1], 2).reshape(B, N), -big, big)
            Rm[j + 1] = torch.where(act, new, Rm[j + 1])
        iters = iters + active.long()
        if early_stop and not grad:
            uh = ((Lm[0] + Rm[0]) < 0).to(torch.int8)
            xh = ((Lm[n] + Rm[n]) < 0).to(torch.int8)
            active = active & ~(_transform_t(uh) == xh).all(1)
    app = Lm[0] + Rm[0]
    if is_code:
        cp = app[:, torch.as_tensor(code.data, device=y.device)]
        out = torch.empty_like(cp)
        out[:, torch.as_tensor(code.interleaver, device=y.device)] = cp
    else:
        out = app[:, ~fz]
    res = (out < 0).to(torch.int8) if hard_out else out
    res = res.reshape(lead + (res.shape[-1],))
    return (res, iters.reshape(lead)) if return_iterations else res


class PolarBPDecoder(torch.nn.Module):
    """Block form of :func:`polar_bp_decode`."""

    def __init__(self, code, n_iter: int = 20, rule: str = "bp", hard_out: bool = False):
        super().__init__()
        self.code, self.n_iter, self.rule, self.hard_out = code, int(n_iter), rule, hard_out

    def forward(self, llr):
        return polar_bp_decode(llr, self.code, self.n_iter, self.rule, hard_out=self.hard_out)
