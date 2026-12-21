"""Iterative MIMO receivers on tensors (Link 3.3): EP, MMSE-PIC, ML with priors and IDD.

The same algorithms and conventions as :mod:`propagon.link.iterative` (LLRs ``ln P0/P1``,
shapes ``(n, n_streams, q)``), batched over any leading axes and differentiable.  The IDD
receiver (:class:`IDDReceiver`) can learn, per IDD iteration, a scale of the decoder's
feedback LLRs and of the forwarded decoder state, in the spirit of deep-unfolded IDD
(Wiesmayr, Dick, Hoydis and Studer, Asilomar 2022).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .. import iterative as _np
from ..ldpc import _graph
from ._core import ctensor, rtensor
from .ldpc import LLR_KNOWN, _check_update


def _pts(scheme, like):
    pts, lab = _np.points(scheme)
    rdt = like.real.dtype if like.is_complex() else like.dtype
    cdt = torch.complex128 if rdt == torch.float64 else torch.complex64
    return (torch.as_tensor(pts, device=like.device).to(cdt),
            torch.as_tensor(lab, device=like.device).to(rdt))


def symbol_logits(prior, scheme: str) -> torch.Tensor:
    """Bit priors ``(..., q)`` to symbol logits ``(..., M)``."""
    L = rtensor(prior)
    _, lab = _pts(scheme, L)
    lp0 = -torch.nn.functional.softplus(-L)
    lp1 = -torch.nn.functional.softplus(L)
    return lp0 @ (1 - lab).T + lp1 @ lab.T


def soft_symbols(logits, scheme: str):
    """Mean and variance of the symbol under ``logits (..., M)``."""
    lg = rtensor(logits)
    pts, _ = _pts(scheme, lg)
    p = torch.softmax(lg, dim=-1)
    m = p.to(pts.dtype) @ pts
    v = p @ (pts.abs() ** 2).to(p.dtype) - m.abs() ** 2
    return m, torch.clamp(v, min=0.0)


def logits_to_llr(logits, scheme: str, method: str = "maxlog") -> torch.Tensor:
    """Symbol logits ``(..., M)`` to bit LLRs ``(..., q)``."""
    lg = rtensor(logits)
    _, lab = _pts(scheme, lg)
    one = lab.bool().T                                                         # (q, M)
    big = torch.finfo(lg.dtype).max
    x = lg.unsqueeze(-2)                                                       # (..., 1, M)
    l1 = torch.where(one, x, torch.full_like(x, -big))
    l0 = torch.where(~one, x, torch.full_like(x, -big))
    if method == "maxlog":
        return l0.amax(-1) - l1.amax(-1)
    if method in ("exact", "app"):
        return torch.logsumexp(l0, -1) - torch.logsumexp(l1, -1)
    raise ValueError("method must be 'maxlog' or 'exact'")


def _prep(y, H, n0):
    y = ctensor(y)
    H = ctensor(H, like=y)
    if y.dim() == 1:
        y = y[:, None]
    if H.dim() == y.dim():
        H = H[..., None]
    n0 = torch.clamp(rtensor(n0, like=y.real), min=1e-30)
    n0 = torch.broadcast_to(n0, y.shape[:-1])
    return y, H, n0


def ml_detect(y, H, n0, scheme: str, prior=None, method: str = "maxlog", max_hypotheses: int = 1 << 16):
    """ML LLRs with bit priors (extrinsic); see :func:`propagon.link.iterative.ml_detect`."""
    y, H, n0 = _prep(y, H, n0)
    U = H.shape[-1]
    pts, lab = _pts(scheme, y)
    M, q = lab.shape
    if M ** U > max_hypotheses:
        raise ValueError(f"ML over {M ** U} hypotheses: raise max_hypotheses")
    idx = torch.as_tensor(np.array(list(itertools.product(range(M), repeat=U))), device=y.device)
    X = pts[idx]                                                               # (nh, U)
    e = y.unsqueeze(-1) - H @ X.T                                              # (..., R, nh)
    s = -(e.real ** 2 + e.imag ** 2).sum(-2) / n0.unsqueeze(-1)                # (..., nh)
    if prior is not None:
        La = rtensor(prior, like=s)
        lg = symbol_logits(La, scheme)                                         # (..., U, M)
        s = s + sum(lg[..., u, :][..., idx[:, u]] for u in range(U))
    s = s.reshape(s.shape[:-1] + (M,) * U)
    lead = s.dim() - U
    out = []
    for u in range(U):
        t = torch.movedim(s, lead + u, -1).reshape(s.shape[:lead] + (-1, M))
        mu = t.amax(-2) if method == "maxlog" else torch.logsumexp(t, -2)
        out.append(logits_to_llr(mu, scheme, "maxlog" if method == "maxlog" else "exact"))
    L = torch.stack(out, -2)
    return L if prior is None else L - La


def ep_detect(y, H, n0, scheme: str, n_iter: int = 10, beta: float = 0.9, method: str = "maxlog",
              return_symbols: bool = False, prior_var: float | None = None, eps: float = 1e-12):
    """Expectation propagation; see :func:`propagon.link.iterative.ep_detect`."""
    y, H, n0 = _prep(y, H, n0)
    U = H.shape[-1]
    pts_np, _, ui, uq = _np._pam(scheme)
    pts, _ = _pts(scheme, y)
    rdt = y.real.dtype
    Hr = torch.cat([torch.cat([H.real, -H.imag], -1), torch.cat([H.imag, H.real], -1)], -2)
    yr = torch.cat([y.real, y.imag], -1)
    s2 = (n0 / 2.0).unsqueeze(-1)
    A = Hr.mT @ Hr / s2.unsqueeze(-1)
    b = (Hr.mT @ yr.unsqueeze(-1)).squeeze(-1) / s2
    lev = torch.as_tensor(np.stack([ui] * U + [uq] * U), device=y.device).to(rdt)   # (2U, P)
    es = ([np.mean(ui ** 2)] * U + [np.mean(uq ** 2)] * U) if prior_var is None else [float(prior_var)] * (2 * U)
    lam = torch.broadcast_to(1.0 / torch.as_tensor(es, device=y.device).to(rdt), b.shape)
    gam = torch.zeros_like(b)
    for it in range(max(1, int(n_iter))):
        S = torch.linalg.inv(A + torch.diag_embed(lam))
        mu = (S @ (b + gam).unsqueeze(-1)).squeeze(-1)
        d = torch.clamp(torch.diagonal(S, dim1=-2, dim2=-1), min=eps)
        h2 = torch.clamp(1.0 / (1.0 / d - lam), min=eps)
        t = h2 * (mu / d - gam)
        if it == int(n_iter) - 1:
            break
        e = -(lev - t.unsqueeze(-1)) ** 2 / (2 * h2.unsqueeze(-1))
        p = torch.softmax(e, -1)
        m = (p * lev).sum(-1)
        v = torch.clamp((p * lev ** 2).sum(-1) - m ** 2, min=eps)
        lam_n = 1.0 / v - 1.0 / h2
        gam_n = m / v - t / h2
        ok = lam_n >= 0
        lam = torch.where(ok, (1 - beta) * lam_n + beta * lam, lam)
        gam = torch.where(ok, (1 - beta) * gam_n + beta * gam, gam)
    ti, tq = t[..., :U].unsqueeze(-1), t[..., U:].unsqueeze(-1)
    hi, hq = h2[..., :U].unsqueeze(-1), h2[..., U:].unsqueeze(-1)
    lg = -(pts.real - ti) ** 2 / (2 * hi) - (pts.imag - tq) ** 2 / (2 * hq)
    if return_symbols:
        return lg
    return logits_to_llr(lg, scheme, method)


def mmse_pic_detect(y, H, n0, scheme: str, prior=None, n_iter: int = 1, method: str = "maxlog",
                    return_symbols: bool = False):
    """SISO MMSE-PIC (extrinsic LLRs); see :func:`propagon.link.iterative.mmse_pic_detect`."""
    y, H, n0 = _prep(y, H, n0)
    R, U = H.shape[-2:]
    pts, lab = _pts(scheme, y)
    q = lab.shape[1]
    La = torch.zeros(y.shape[:-1] + (U, q), dtype=y.real.dtype, device=y.device) if prior is None \
        else rtensor(prior, like=y.real)
    eyeR = torch.eye(R, dtype=y.dtype, device=y.device)
    for it in range(max(1, int(n_iter))):
        lgp = symbol_logits(La, scheme)
        xm, ev = soft_symbols(lgp, scheme)
        C = (H * ev.unsqueeze(-2).to(H.dtype)) @ H.mH + n0[..., None, None].to(H.dtype) * eyeR
        CiH = torch.linalg.solve(C, H)
        a = (H.conj() * CiH).sum(-2).real
        g = 1.0 + (1.0 - ev) * a
        mu = torch.clamp(a / g, 1e-12, 1.0 - 1e-12)
        r = y - (H @ xm.unsqueeze(-1)).squeeze(-1)
        z = (CiH.conj() * r.unsqueeze(-1)).sum(-2) / g + mu * xm
        xh = z / mu
        var = (1.0 - mu) / mu
        lg = -(xh.unsqueeze(-1) - pts).abs() ** 2 / var.unsqueeze(-1)
        Le = logits_to_llr(lg + lgp, scheme, method) - La
        if it < int(n_iter) - 1:
            La = Le + La
    if return_symbols:
        return xh, var
    return Le


# --- IDD ------------------------------------------------------------------------------------
class _SISOGraph:
    def __init__(self, bg, Z, device):
        g = _graph(bg, Z)
        self.g = g
        self.var_idx = torch.as_tensor(g.var_idx, device=device)
        self.flat = self.var_idx.reshape(-1)
        self.ptr = [int(p) for p in g.row_ptr]


def _cu(Q, algorithm, alpha, beta):
    """Check update with the NumPy decoder's saturation (``|tanh| <= 1 - 1e-16``) for exact
    agreement with :meth:`propagon.link.iterative.LDPCBlock.decode`."""
    if algorithm != "bp":
        return _check_update(Q, algorithm, alpha, beta)
    t = torch.tanh(0.5 * Q)
    if torch.is_grad_enabled() and t.requires_grad:
        one = torch.ones_like(t[:1])
        pre = torch.cumprod(torch.cat([one, t[:-1]], 0), 0)
        suf = torch.flip(torch.cumprod(torch.cat([one, torch.flip(t, (0,))[:-1]], 0), 0), (0,))
        p = pre * suf
    else:
        t = torch.where(t == 0, torch.full_like(t, 1e-300 if t.dtype == torch.float64 else 1e-38), t)
        p = torch.prod(t, dim=0, keepdim=True) / t
    lim = 1.0 - (1e-16 if p.dtype == torch.float64 else 1e-7)
    p = torch.clamp(p, -lim, lim)
    return torch.log((1.0 + p) / (1.0 - p))


def _rm_index(code, device):
    """Positions of ``d`` read by rate matching (with bit interleaving): (e,)."""
    from ..ldpc import _ncb, _selection
    idx, _ = _selection(code.e, 0, code.bg, code.Z, code.n_filler, _ncb(code.bg, code.Z, None))
    return torch.as_tensor(idx.reshape(code.qm, code.e // code.qm).T.reshape(-1).copy(), device=device)


def ldpc_siso(llr, code, n_iter: int = 12, state=None, algorithm: str = "bp", alpha=0.75, beta=0.5):
    """Soft-in soft-out decoding of rate-matched LLRs ``(..., e)`` of an
    :class:`propagon.link.iterative.LDPCBlock`; returns ``(llr_out (..., e), info (..., k),
    state)`` like :meth:`LDPCBlock.decode`."""
    f = rtensor(llr)
    lead = f.shape[:-1]
    f = f.reshape(-1, code.e)
    n = f.shape[0]
    sg = _SISOGraph(code.bg, code.Z, f.device)
    g, Z = sg.g, code.Z
    rm = _rm_index(code, f.device)
    f = torch.clamp(f, -_np.LLR_CLIP, _np.LLR_CLIP)
    y = torch.zeros((n, g.N), dtype=f.dtype, device=f.device).index_add(1, rm, f)
    if code.n_filler:
        K = code.K
        y = y.clone()
        y[:, K - code.n_filler - 2 * Z:K - 2 * Z] = LLR_KNOWN
    L = torch.cat([torch.zeros((2 * Z, n), dtype=f.dtype, device=f.device), y.T], 0)
    E = sg.ptr[-1]
    R = torch.zeros((E, Z, n), dtype=f.dtype, device=f.device) if state is None else state.reshape(E, Z, n)
    L = L.index_add(0, sg.flat, R.reshape(-1, n))
    Rs = [R[sg.ptr[i]:sg.ptr[i + 1]] for i in range(g.rows)]
    for _ in range(int(n_iter)):
        for i in range(g.rows):
            idx = sg.var_idx[sg.ptr[i]:sg.ptr[i + 1]]
            Q = L[idx] - Rs[i]
            Rn = _cu(Q, algorithm, alpha, beta)
            L = L.index_put((idx,), Q + Rn)
            Rs[i] = Rn
    L = torch.clamp(L, -1e4, 1e4)
    d = L[2 * Z:].T
    out = d[:, rm]
    return out.reshape(lead + (code.e,)), L[:code.k].T.reshape(lead + (code.k,)), torch.cat(Rs, 0)


def idd_receive(y, H, n0, scheme: str, code, n_idd: int = 3, n_bp: int = 12, feedback: str = "aposteriori",
                reset: bool = False, algorithm: str = "bp", first: str = "lmmse", method: str = "maxlog",
                prior_scale=None, state_scale=None):
    """IDD on tensors; see :func:`propagon.link.iterative.idd_receive`.

    ``prior_scale`` / ``state_scale``: optional per-iteration multipliers (length
    ``n_idd - 1``) of the feedback LLRs and of the forwarded decoder state (trainable).
    """
    y = ctensor(y)
    H = ctensor(H, like=y)
    B, n_re, R = y.shape
    U = H.shape[-1]
    q = _np.bits_per_symbol(scheme)
    n0b = torch.broadcast_to(rtensor(n0, like=y.real), (B,))
    n0re = n0b.repeat_interleave(n_re)
    yf, Hf = y.reshape(B * n_re, R), H.reshape(B * n_re, R, U)

    def to_cw(L):
        return L.reshape(B, n_re, U, q).permute(0, 2, 1, 3).reshape(B, U, code.e)

    def to_re(L):
        return L.reshape(B, U, n_re, q).permute(0, 2, 1, 3).reshape(B * n_re, U, q)

    Ldet = ep_detect(yf, Hf, n0re, scheme, method=method) if first == "ep" else \
        mmse_pic_detect(yf, Hf, n0re, scheme, None, method=method)
    state = None
    for it in range(int(n_idd)):
        Lch = to_cw(Ldet)
        if state is not None and state_scale is not None:
            state = state * state_scale[it - 1]
        Lpost, info, state = ldpc_siso(Lch.reshape(B * U, code.e), code, n_bp, None if reset else state, algorithm)
        if it == int(n_idd) - 1:
            break
        Lpost = Lpost.reshape(B, U, code.e)
        prior = Lpost if feedback == "aposteriori" else Lpost - Lch
        prior = torch.clamp(prior, -_np.LLR_CLIP, _np.LLR_CLIP)
        if prior_scale is not None:
            prior = prior * prior_scale[it]
        Ldet = mmse_pic_detect(yf, Hf, n0re, scheme, to_re(prior), method=method)
    info = info.reshape(B, U, code.k)
    return (info < 0).to(torch.int8), info


class EPDetector(torch.nn.Module):
    def __init__(self, scheme: str, n_iter: int = 10, beta: float = 0.9, method: str = "maxlog"):
        super().__init__()
        self.scheme, self.n_iter, self.beta, self.method = scheme, n_iter, beta, method

    def forward(self, y, H, n0):
        return ep_detect(y, H, n0, self.scheme, self.n_iter, self.beta, self.method)


class MMSEPICDetector(torch.nn.Module):
    def __init__(self, scheme: str, n_iter: int = 1, method: str = "maxlog"):
        super().__init__()
        self.scheme, self.n_iter, self.method = scheme, n_iter, method

    def forward(self, y, H, n0, prior=None):
        return mmse_pic_detect(y, H, n0, self.scheme, prior, self.n_iter, self.method)


class IDDReceiver(torch.nn.Module):
    """IDD with an optional trainable feedback scale and decoder-state scale per iteration."""

    def __init__(self, scheme: str, code, n_idd: int = 3, n_bp: int = 12, feedback: str = "aposteriori",
                 algorithm: str = "bp", trainable: bool = False):
        super().__init__()
        self.scheme, self.code, self.n_idd, self.n_bp = scheme, code, n_idd, n_bp
        self.feedback, self.algorithm = feedback, algorithm
        k = max(1, n_idd - 1)
        p = torch.ones(k, dtype=torch.float64)
        if trainable:
            self.prior_scale = torch.nn.Parameter(p.clone())
            self.state_scale = torch.nn.Parameter(p.clone())
        else:
            self.register_buffer("prior_scale", p.clone())
            self.register_buffer("state_scale", p.clone())

    def forward(self, y, H, n0):
        return idd_receive(y, H, n0, self.scheme, self.code, self.n_idd, self.n_bp, self.feedback,
                           algorithm=self.algorithm, prior_scale=self.prior_scale, state_scale=self.state_scale)
